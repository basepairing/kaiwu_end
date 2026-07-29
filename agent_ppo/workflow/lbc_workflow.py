#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
LBC 蒸馏训练 workflow。

lbc_loco:
    教师 = teacher_encoder(height_scan) + teacher_actor  (FROZEN)
    学生 = VisionEncoder (CNN + LSTM + head)             (TRAIN)
    loss = MSE(student_latent, teacher_latent)

驱动 env 的 actor:
    act_teacher (纯教师全链 — encoder/actor 都吃 scan)
"""

from __future__ import annotations

import math
import os
import time
from collections import deque
from typing import Dict, Tuple

import torch

from agent_ppo.conf.conf import Config


def _clamp_probability(value, default: float) -> float:
    return max(0.0, min(1.0, float(value if value is not None else default)))


class _LBCSensorAugmenter:
    """Stateful, progressively enabled real-sensor corruption for Track LBC."""

    def __init__(self, conf: dict, stage, num_envs: int, device):
        conf = conf or {}
        self.enabled = bool(conf.get("enabled", False))
        self.clean_iterations = max(0, int(conf.get("clean_iterations", 0)))
        self.ramp_iterations = max(1, int(conf.get("ramp_iterations", 1)))
        fixed_strength = conf.get("fixed_strength")
        self.fixed_strength = (
            None
            if fixed_strength is None
            else max(0.0, min(float(fixed_strength), 1.0))
        )
        self.strength = (
            self.fixed_strength
            if self.enabled and self.fixed_strength is not None
            else 0.0
        )
        self.num_envs = int(num_envs)
        self.device = torch.device(device)

        self.proprio_dim = int(getattr(stage, "proprio_dim", 45))
        self.scan_dim = int(getattr(stage, "scan_dim", 256))
        self.goal_dim = int(getattr(stage, "num_goal_obs", 0))
        self.depth_height = int(getattr(stage, "depth_height", 180))
        self.depth_width = int(getattr(stage, "depth_width", 320))
        self.depth_channels = int(getattr(stage, "depth_channels", 1))
        self.depth_dim = self.depth_height * self.depth_width * self.depth_channels

        depth = conf.get("depth", {})
        self.depth_pixel_dropout = _clamp_probability(
            depth.get("pixel_dropout_prob"), 0.02
        )
        self.depth_noise_scale = max(
            0.0, float(depth.get("gaussian_noise_scale", 0.01))
        )
        self.depth_block_prob = _clamp_probability(
            depth.get("block_occlusion_prob"), 0.05
        )
        self.depth_block_height = tuple(depth.get("block_height", [12, 48]))
        self.depth_block_width = tuple(depth.get("block_width", [20, 96]))
        self.depth_stale_prob = _clamp_probability(
            depth.get("stale_burst_start_prob"), 0.008
        )
        self.depth_stale_steps = tuple(depth.get("stale_burst_steps", [2, 8]))
        self.depth_zero_prob = _clamp_probability(
            depth.get("zero_burst_start_prob"), 0.001
        )
        self.depth_zero_steps = tuple(depth.get("zero_burst_steps", [2, 6]))

        uwb = conf.get("uwb", {})
        self.uwb_bearing_noise_std = max(
            0.0, float(uwb.get("bearing_noise_std_rad", 0.035))
        )
        self.uwb_distance_noise_std = max(
            0.0, float(uwb.get("distance_noise_std_m", 0.08))
        )
        self.uwb_stale_prob = _clamp_probability(
            uwb.get("stale_burst_start_prob"), 0.006
        )
        self.uwb_stale_steps = tuple(uwb.get("stale_burst_steps", [2, 10]))
        self.uwb_jump_prob = _clamp_probability(
            uwb.get("jump_burst_start_prob"), 0.002
        )
        self.uwb_jump_steps = tuple(uwb.get("jump_burst_steps", [3, 15]))
        self.uwb_jump_bearing = abs(float(uwb.get("jump_bearing_max_rad", 0.8)))
        self.uwb_jump_distance = abs(float(uwb.get("jump_distance_max_m", 0.8)))
        self.uwb_dropout_prob = _clamp_probability(
            uwb.get("dropout_burst_start_prob"), 0.001
        )
        self.uwb_dropout_steps = tuple(uwb.get("dropout_burst_steps", [2, 8]))
        self.uwb_update_steps = tuple(uwb.get("update_interval_steps", [8, 12]))

        # Reproduce the command actually injected into proprio[6:9] by the
        # deployment UWB controller.  It is introduced with the same curriculum
        # as sensor corruption so a fresh student first learns the teacher's
        # nominal gait, then learns turn-only/stale-command recovery states.
        command = conf.get("uwb_command", {})
        self.command_enabled = bool(command.get("enabled", False))
        self.command_control_dt = max(1.0e-4, float(command.get("control_dt", 0.02)))
        self.command_max_vx = max(0.0, float(command.get("max_vx", 0.55)))
        self.command_max_vy = max(0.0, float(command.get("max_vy", 0.0)))
        self.command_max_wz = max(0.0, float(command.get("max_wz", 0.40)))
        self.command_yaw_kp = max(0.0, float(command.get("yaw_kp", 0.80)))
        self.command_stop_distance = max(
            0.0, float(command.get("stop_distance", 0.35))
        )
        self.command_stop_exit_distance = max(
            self.command_stop_distance + 0.05,
            float(command.get("stop_exit_distance", 0.50)),
        )
        self.command_slow_distance = max(
            self.command_stop_distance + 0.05,
            float(command.get("slow_distance", 1.05)),
        )
        self.command_turn_angle = max(
            0.1,
            float(command.get("turn_in_place_angle_rad", math.pi / 3.0)),
        )
        slew = command.get("cmd_slew_rate", [0.30, 0.30, 1.00])
        if not isinstance(slew, (list, tuple)) or len(slew) != 3:
            raise ValueError("uwb_command.cmd_slew_rate must contain vx/vy/wz")
        self.command_slew_rate = torch.tensor(
            [max(0.0, float(value)) for value in slew],
            dtype=torch.float32,
            device=self.device,
        )

        self._initialized = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._previous_depth = torch.zeros(
            self.num_envs, self.depth_dim, device=self.device
        )
        self._previous_goal = torch.zeros(
            self.num_envs, max(1, self.goal_dim), device=self.device
        )
        self._depth_stale_remaining = self._long_state()
        self._depth_zero_remaining = self._long_state()
        self._goal_stale_remaining = self._long_state()
        self._goal_jump_remaining = self._long_state()
        self._goal_dropout_remaining = self._long_state()
        self._goal_update_remaining = self._long_state()
        self._goal_jump_bearing = self._float_state()
        self._goal_jump_distance = self._float_state()
        self._goal_hold = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._previous_command = torch.zeros(
            self.num_envs, 3, dtype=torch.float32, device=self.device
        )

    def _long_state(self):
        return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _float_state(self):
        return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    def set_iteration(self, iteration: int) -> None:
        if not self.enabled:
            self.strength = 0.0
        elif self.fixed_strength is not None:
            self.strength = self.fixed_strength
        elif iteration <= self.clean_iterations:
            self.strength = 0.0
        else:
            self.strength = min(
                1.0,
                (int(iteration) - self.clean_iterations) / self.ramp_iterations,
            )

    def _sample_steps(self, bounds: Tuple[int, int], count: int) -> torch.Tensor:
        low, high = max(1, int(bounds[0])), max(1, int(bounds[1]))
        high = max(low, high)
        return torch.randint(low, high + 1, (count,), device=self.device)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            mask = dones.to(self.device, dtype=torch.bool).view(-1)
            if mask.numel() != self.num_envs:
                raise ValueError(
                    f"augmentation reset mask has {mask.numel()} envs, "
                    f"expected {self.num_envs}"
                )
        if not mask.any():
            return
        self._initialized[mask] = False
        for state in (
            self._depth_stale_remaining,
            self._depth_zero_remaining,
            self._goal_stale_remaining,
            self._goal_jump_remaining,
            self._goal_dropout_remaining,
            self._goal_update_remaining,
        ):
            state[mask] = 0
        self._goal_jump_bearing[mask] = 0.0
        self._goal_jump_distance[mask] = 0.0
        self._goal_hold[mask] = False
        self._previous_command[mask] = 0.0

    def _start_bursts(
        self, remaining: torch.Tensor, probability: float, steps: Tuple[int, int]
    ) -> torch.Tensor:
        probability *= self.strength
        start = (remaining <= 0) & (
            torch.rand(self.num_envs, device=self.device) < probability
        )
        count = int(start.sum().item())
        if count:
            remaining[start] = self._sample_steps(steps, count)
        active = remaining > 0
        remaining[active] -= 1
        return active

    def _augment_depth(self, depth: torch.Tensor):
        depth = depth.clone()
        fresh_envs = ~self._initialized
        if fresh_envs.any():
            self._previous_depth[fresh_envs] = depth[fresh_envs]
        if self.strength <= 0.0:
            self._previous_depth.copy_(depth)
            return depth, {
                "depth_stale_ratio": 0.0,
                "depth_zero_ratio": 0.0,
                "depth_block_ratio": 0.0,
                "depth_invalid_ratio": (depth <= 0.0).float().mean().item(),
            }

        if self.depth_pixel_dropout > 0.0:
            keep = torch.rand_like(depth) >= self.depth_pixel_dropout * self.strength
            depth.mul_(keep)
        if self.depth_noise_scale > 0.0:
            depth.add_(
                torch.randn_like(depth)
                * self.depth_noise_scale
                * self.strength
                * depth
            )

        block = (
            torch.rand(self.num_envs, device=self.device)
            < self.depth_block_prob * self.strength
        )
        image = depth.view(
            self.num_envs,
            self.depth_height,
            self.depth_width,
            self.depth_channels,
        )
        for env_id in block.nonzero(as_tuple=False).flatten().tolist():
            bh = min(
                int(self._sample_steps(self.depth_block_height, 1).item()),
                self.depth_height,
            )
            bw = min(
                int(self._sample_steps(self.depth_block_width, 1).item()),
                self.depth_width,
            )
            y0 = int(
                torch.randint(
                    0, self.depth_height - bh + 1, (1,), device=self.device
                ).item()
            )
            x0 = int(
                torch.randint(
                    0, self.depth_width - bw + 1, (1,), device=self.device
                ).item()
            )
            image[env_id, y0 : y0 + bh, x0 : x0 + bw, :] = 0.0
        depth = image.reshape(self.num_envs, self.depth_dim)

        stale = self._start_bursts(
            self._depth_stale_remaining,
            self.depth_stale_prob,
            self.depth_stale_steps,
        )
        zero = self._start_bursts(
            self._depth_zero_remaining,
            self.depth_zero_prob,
            self.depth_zero_steps,
        )
        if stale.any():
            depth[stale] = self._previous_depth[stale]
        if zero.any():
            depth[zero] = 0.0
        depth.clamp_(0.0, 1.0)
        accepted = ~stale
        self._previous_depth[accepted] = depth[accepted]
        return depth, {
            "depth_stale_ratio": stale.float().mean().item(),
            "depth_zero_ratio": zero.float().mean().item(),
            "depth_block_ratio": block.float().mean().item(),
            "depth_invalid_ratio": (depth <= 0.0).float().mean().item(),
        }

    def _augment_goal(self, goal: torch.Tensor):
        goal = goal.clone()
        fresh_envs = ~self._initialized
        if fresh_envs.any():
            self._previous_goal[fresh_envs, : self.goal_dim] = goal[fresh_envs]
        if self.strength <= 0.0:
            self._previous_goal[:, : self.goal_dim] = goal
            return goal, torch.ones(
                self.num_envs, dtype=torch.bool, device=self.device
            ), {
                "uwb_stale_ratio": 0.0,
                "uwb_jump_ratio": 0.0,
                "uwb_dropout_ratio": 0.0,
                "uwb_hold_ratio": 0.0,
            }

        xy_m = goal[:, :2] * 10.0
        bearing = torch.atan2(xy_m[:, 1], xy_m[:, 0])
        distance = torch.clamp(goal[:, 2] * 20.0, min=0.0, max=20.0)
        bearing.add_(
            torch.randn_like(bearing) * self.uwb_bearing_noise_std * self.strength
        )
        distance.add_(
            torch.randn_like(distance) * self.uwb_distance_noise_std * self.strength
        )

        jump = self._start_bursts(
            self._goal_jump_remaining, self.uwb_jump_prob, self.uwb_jump_steps
        )
        need_jump = jump & (self._goal_jump_bearing == 0.0) & (
            self._goal_jump_distance == 0.0
        )
        if need_jump.any():
            count = int(need_jump.sum().item())
            self._goal_jump_bearing[need_jump] = (
                (torch.rand(count, device=self.device) * 2.0 - 1.0)
                * self.uwb_jump_bearing
                * self.strength
            )
            self._goal_jump_distance[need_jump] = (
                (torch.rand(count, device=self.device) * 2.0 - 1.0)
                * self.uwb_jump_distance
                * self.strength
            )
        bearing.add_(self._goal_jump_bearing * jump.float())
        distance.add_(self._goal_jump_distance * jump.float())
        self._goal_jump_bearing[~jump] = 0.0
        self._goal_jump_distance[~jump] = 0.0

        distance.clamp_(0.0, 20.0)
        goal[:, 0] = torch.clamp(distance * torch.cos(bearing) / 10.0, -1.0, 1.0)
        goal[:, 1] = torch.clamp(distance * torch.sin(bearing) / 10.0, -1.0, 1.0)
        goal[:, 2] = distance / 20.0

        hold = self._goal_update_remaining > 0
        if hold.any():
            goal[hold] = self._previous_goal[hold, : self.goal_dim]
            self._goal_update_remaining[hold] -= 1
        refresh = ~hold
        if refresh.any():
            count = int(refresh.sum().item())
            sampled = self._sample_steps(self.uwb_update_steps, count)
            effective = 1 + torch.round(
                (sampled.float() - 1.0) * self.strength
            ).long()
            self._goal_update_remaining[refresh] = effective - 1

        stale = self._start_bursts(
            self._goal_stale_remaining, self.uwb_stale_prob, self.uwb_stale_steps
        )
        if stale.any():
            goal[stale] = self._previous_goal[stale, : self.goal_dim]
        dropout = self._start_bursts(
            self._goal_dropout_remaining,
            self.uwb_dropout_prob,
            self.uwb_dropout_steps,
        )
        if dropout.any():
            goal[dropout] = 0.0
        accepted = ~(stale | dropout)
        self._previous_goal[accepted, : self.goal_dim] = goal[accepted]
        return goal, ~dropout, {
            "uwb_stale_ratio": stale.float().mean().item(),
            "uwb_jump_ratio": jump.float().mean().item(),
            "uwb_dropout_ratio": dropout.float().mean().item(),
            "uwb_hold_ratio": hold.float().mean().item(),
        }

    def _uwb_command(self, goal: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Translate the held/noisy goal to the real controller's velocity command."""
        xy_m = goal[:, :2] * 10.0
        bearing = torch.atan2(xy_m[:, 1], xy_m[:, 0])
        distance = torch.clamp(goal[:, 2] * 20.0, min=0.0)
        self._goal_hold = torch.where(
            distance <= self.command_stop_distance,
            torch.ones_like(self._goal_hold),
            torch.where(
                distance >= self.command_stop_exit_distance,
                torch.zeros_like(self._goal_hold),
                self._goal_hold,
            ),
        )
        distance_scale = torch.clamp(
            (distance - self.command_stop_distance)
            / (self.command_slow_distance - self.command_stop_distance),
            0.0,
            1.0,
        )
        heading_scale = torch.clamp(torch.cos(bearing), min=0.0)
        can_advance = (~self._goal_hold) & (
            bearing.abs() < self.command_turn_angle
        )
        vx = self.command_max_vx * distance_scale * heading_scale
        vx = torch.where(can_advance & valid, vx, torch.zeros_like(vx))
        vy = torch.clamp(
            self.command_max_vy * torch.sin(bearing),
            -self.command_max_vy,
            self.command_max_vy,
        )
        vy = torch.where(valid & (~self._goal_hold), vy, torch.zeros_like(vy))
        wz = torch.clamp(
            self.command_yaw_kp * bearing,
            -self.command_max_wz,
            self.command_max_wz,
        )
        wz = torch.where(valid & (~self._goal_hold), wz, torch.zeros_like(wz))
        return torch.stack((vx, vy, wz), dim=1)

    def _apply_command_curriculum(
        self, original: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        """Blend toward UWB commands and apply the deployment 50 Hz slew limit."""
        fresh = ~self._initialized
        if fresh.any():
            self._previous_command[fresh] = original[fresh]
        if self.strength <= 0.0:
            self._previous_command.copy_(original)
            return original
        blended = original + self.strength * (target - original)
        max_delta = self.command_slew_rate * self.command_control_dt
        delta = torch.clamp(
            blended - self._previous_command,
            min=-max_delta,
            max=max_delta,
        )
        command = self._previous_command + delta
        self._previous_command.copy_(command)
        return command

    def apply(self, obs: torch.Tensor):
        if not self.enabled:
            return obs, {"augmentation_strength": 0.0}
        if obs.ndim != 2 or obs.shape[0] != self.num_envs:
            raise ValueError(
                f"LBC augmentation expected [{self.num_envs}, D], got {tuple(obs.shape)}"
            )
        expected = self.proprio_dim + self.scan_dim + self.goal_dim + self.depth_dim
        if obs.shape[1] != expected:
            raise ValueError(
                f"LBC augmentation expected obs dim {expected}, got {obs.shape[1]}"
            )

        out = obs.clone()
        goal_start = self.proprio_dim + self.scan_dim
        depth_start = goal_start + self.goal_dim
        depth, metrics = self._augment_depth(out[:, depth_start:])
        out[:, depth_start:] = depth
        if self.goal_dim == 3:
            goal, goal_valid, goal_metrics = self._augment_goal(
                out[:, goal_start:depth_start]
            )
            out[:, goal_start:depth_start] = goal
            metrics.update(goal_metrics)
            if self.command_enabled:
                original_command = out[:, 6:9].clone()
                target_command = self._uwb_command(goal, goal_valid)
                command = self._apply_command_curriculum(
                    original_command, target_command
                )
                out[:, 6:9] = command
                metrics["uwb_cmd_blend"] = self.strength
                metrics["uwb_cmd_vx"] = command[:, 0].mean().item()
                metrics["uwb_cmd_abs_wz"] = command[:, 2].abs().mean().item()
                metrics["uwb_cmd_turn_only_ratio"] = (
                    (command[:, 0].abs() < 0.02)
                    & (command[:, 2].abs() > 0.10)
                ).float().mean().item()
        metrics["augmentation_strength"] = self.strength
        self._initialized.fill_(True)
        return out, metrics


def _teacher_observation(clean_obs, student_obs, proprio_dim: int, scan_dim: int):
    """Share student-visible state/goal while keeping only teacher scan privileged."""
    teacher_obs = student_obs.clone()
    scan_start = int(proprio_dim)
    scan_end = scan_start + int(scan_dim)
    teacher_obs[:, scan_start:scan_end] = clean_obs[:, scan_start:scan_end]
    return teacher_obs


class _PersistentDriveScheduler:
    """Keep per-env teacher/student drive choices stable for short blocks."""

    def __init__(self, num_envs, device, min_block_steps=25, max_block_steps=150):
        self.num_envs = int(num_envs)
        self.device = device
        self.min_block_steps = max(1, int(min_block_steps))
        self.max_block_steps = max(self.min_block_steps, int(max_block_steps))
        self.remaining = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.use_student = torch.zeros(self.num_envs, dtype=torch.bool, device=device)

    def sample(self, student_ratio: float) -> torch.Tensor:
        refresh = self.remaining <= 0
        if refresh.any():
            ratio = min(1.0, max(0.0, float(student_ratio)))
            count = int(refresh.sum().item())
            self.use_student[refresh] = torch.rand(count, device=self.device) < ratio
            self.remaining[refresh] = torch.randint(
                self.min_block_steps,
                self.max_block_steps + 1,
                (count,),
                device=self.device,
            )
        self.remaining = torch.clamp(self.remaining - 1, min=0)
        return self.use_student.unsqueeze(1)

    def reset(self, dones: torch.Tensor) -> None:
        done_mask = dones.to(self.device, dtype=torch.bool).view(-1)
        if done_mask.shape[0] == self.num_envs:
            self.remaining[done_mask] = 0
            self.use_student[done_mask] = False


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    """LBC 主训练 workflow。"""
    agent = agents[0]
    env = envs[0]

    assert getattr(agent, "is_lbc", False), (
        "lbc_workflow.workflow called but agent.is_lbc is False; "
        "check Config.CURRENT and agent.__init__."
    )

    stage = agent.stage
    algorithm = agent.algorithm  # AlgorithmLBC

    # 读取配置（TOML 段名按 stage.name）
    usr_conf, usr_conf_file, is_eval, _stage = Config.load_conf(logger)
    section = stage.name  # "lbc_loco"
    lbc_conf = usr_conf.get(section, {}) if isinstance(usr_conf, dict) else {}
    augmenter = _LBCSensorAugmenter(
        usr_conf.get("lbc_real_sensor_augmentation", {}),
        stage,
        agent.num_envs,
        agent.device,
    )

    configured_max_iterations = lbc_conf.get("max_iterations")
    max_iterations = (
        None
        if configured_max_iterations is None or int(configured_max_iterations) <= 0
        else int(configured_max_iterations)
    )
    lr_schedule_iterations = max(
        1, int(lbc_conf.get("lr_schedule_iterations", stage.max_iterations))
    )
    max_iterations_label = (
        str(max_iterations) if max_iterations is not None else "platform-controlled"
    )
    log_interval = int(lbc_conf.get("log_interval", stage.log_interval))
    save_interval = int(lbc_conf.get("save_interval", stage.model_save_interval))
    save_time_interval_seconds = float(
        lbc_conf.get("save_time_interval_seconds", 1800)
    )
    num_steps_per_env = int(lbc_conf.get("num_steps_per_env", stage.num_steps_per_env))

    student_drive = bool(lbc_conf.get("student_drive", False))
    dagger_training = bool(lbc_conf.get("dagger_training", False))
    sequence_training = bool(lbc_conf.get("sequence_training", False))
    sequence_replay_envs = max(
        1, min(agent.num_envs, int(lbc_conf.get("sequence_replay_envs", 4)))
    )
    tbptt_steps = max(2, int(lbc_conf.get("tbptt_steps", 8)))
    sequence_epochs = max(1, int(lbc_conf.get("sequence_epochs", 1)))
    dagger_warmup_iterations = max(0, int(lbc_conf.get("dagger_warmup_iterations", 0)))
    dagger_start_ratio = float(lbc_conf.get("dagger_start_ratio", 0.0))
    dagger_end_ratio = float(lbc_conf.get("dagger_end_ratio", 1.0))
    dagger_ramp_iterations = max(1, int(lbc_conf.get("dagger_ramp_iterations", 1)))
    dagger_min_block_steps = max(1, int(lbc_conf.get("dagger_min_block_steps", 25)))
    dagger_max_block_steps = max(
        dagger_min_block_steps, int(lbc_conf.get("dagger_max_block_steps", 150))
    )
    if student_drive and not getattr(algorithm, "student_checkpoint_loaded", False):
        raise RuntimeError(
            "[LBC] student_drive=true requires a complete Track-LBC student "
            "checkpoint, not only the Track PPO teacher."
        )

    # LR override：toml 优先于 conf.py 的 stage.lr。
    override_lr = lbc_conf.get("learning_rate")
    if override_lr is not None:
        override_lr = float(override_lr)
        for pg in algorithm.optimizer.param_groups:
            pg["lr"] = override_lr
        if hasattr(algorithm, "learning_rate"):
            algorithm.learning_rate = override_lr
        logger.info(
            f"[LBC] toml override learning_rate: stage.lr={stage.lr} -> {override_lr}"
        )
    lr_min = float(lbc_conf.get("lr_min", getattr(stage, "lr_min", 1e-5)))
    action_consistency_weight = max(
        0.0, float(lbc_conf.get("action_consistency_weight", 0.0))
    )
    latent_cosine_weight = max(0.0, float(lbc_conf.get("latent_cosine_weight", 0.0)))
    temporal_consistency_weight = max(
        0.0, float(lbc_conf.get("temporal_consistency_weight", 0.0))
    )
    action_bound_weight = max(0.0, float(lbc_conf.get("action_bound_weight", 0.0)))
    action_slew_weight = max(0.0, float(lbc_conf.get("action_slew_weight", 0.0)))
    action_soft_limit = float(lbc_conf.get("action_soft_limit", 2.5))
    hard_sample_weight = max(0.0, float(lbc_conf.get("hard_sample_weight", 0.0)))
    latent_temperature = max(0.25, float(lbc_conf.get("latent_temperature", 1.5)))
    action_temperature = max(0.25, float(lbc_conf.get("action_temperature", 1.25)))
    algorithm.configure_distillation_losses(
        action_weight=action_consistency_weight,
        cosine_weight=latent_cosine_weight,
        temporal_weight=temporal_consistency_weight,
        action_bound_weight=action_bound_weight,
        action_slew_weight=action_slew_weight,
        action_soft_limit=action_soft_limit,
        hard_sample_weight=hard_sample_weight,
        latent_temperature=latent_temperature,
        action_temperature=action_temperature,
    )
    algorithm.configure_student_input_dropout(
        command_probability=float(lbc_conf.get("command_dropout_prob", 0.0)),
        last_action_probability=float(
            lbc_conf.get("last_action_dropout_prob", 0.0)
        ),
    )

    lr_scheduler = None
    training_enabled = sequence_training or (not student_drive) or dagger_training
    if training_enabled:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            algorithm.optimizer,
            T_max=lr_schedule_iterations,
            eta_min=lr_min,
        )

    logger.info(
        f"[LBC-Loco] Start: "
        f"max_iterations={max_iterations_label}, log_interval={log_interval}, "
        f"save_interval={save_interval}, "
        f"save_time_interval_seconds={save_time_interval_seconds}, "
        f"num_steps_per_env={num_steps_per_env}, "
        f"student_drive={student_drive}, "
        f"dagger_training={dagger_training}, "
        f"sequence_training={sequence_training}, "
        f"sequence_replay_envs={sequence_replay_envs}, "
        f"tbptt_steps={tbptt_steps}, sequence_epochs={sequence_epochs}, "
        f"dagger_warmup={dagger_warmup_iterations}, "
        f"dagger_ratio={dagger_start_ratio:.2f}->{dagger_end_ratio:.2f}/"
        f"{dagger_ramp_iterations}, "
        f"hard_sample={hard_sample_weight:.2f}, "
        f"temp_latent={latent_temperature:.2f}, temp_action={action_temperature:.2f}, "
        f"sensor_aug={augmenter.enabled}, "
        f"init_lr={algorithm.optimizer.param_groups[0]['lr']:.2e}, "
        f"lr_scheduler={f'cosine(eta_min={lr_min:.0e})' if lr_scheduler else 'none'}"
    )

    # env reset
    data = env.reset(usr_conf)
    if data is None:
        raise RuntimeError("[LBC] env.reset returned None, check env configuration.")
    obs, _critic_obs = data
    obs = torch.as_tensor(obs).to(agent.device)

    # 初始化 LSTM 隐状态
    if hasattr(algorithm.vision_encoder, "reset_hidden_state"):
        algorithm.vision_encoder.reset_hidden_state(batch_size=agent.num_envs, device=agent.device)

    if training_enabled:
        algorithm.train_mode()
    else:
        algorithm.eval_mode()
    drive_scheduler = _PersistentDriveScheduler(
        agent.num_envs,
        agent.device,
        min_block_steps=dagger_min_block_steps,
        max_block_steps=dagger_max_block_steps,
    )

    # 指标 windows
    metric_windows = {
        "grad_norm": deque(maxlen=log_interval),
        "loss": deque(maxlen=log_interval),
        "mse_loss": deque(maxlen=log_interval),
        "cosine_loss": deque(maxlen=log_interval),
        "action_consistency_loss": deque(maxlen=log_interval),
        "temporal_consistency_loss": deque(maxlen=log_interval),
        "action_bound_loss": deque(maxlen=log_interval),
        "action_slew_loss": deque(maxlen=log_interval),
        "l2_distance": deque(maxlen=log_interval),
        "cos_sim": deque(maxlen=log_interval),
        "student_std": deque(maxlen=log_interval),
        "teacher_std": deque(maxlen=log_interval),
        "student_drive_ratio": deque(maxlen=log_interval),
        "teacher_action_abs": deque(maxlen=log_interval),
        "stair_weight_mean": deque(maxlen=log_interval),
        "stair_edge_strength": deque(maxlen=log_interval),
        "student_action_abs": deque(maxlen=log_interval),
        "augmentation_strength": deque(maxlen=log_interval),
        "hard_weight_mean": deque(maxlen=log_interval),
        "uwb_cmd_blend": deque(maxlen=log_interval),
        "uwb_cmd_vx": deque(maxlen=log_interval),
        "uwb_cmd_abs_wz": deque(maxlen=log_interval),
        "uwb_cmd_turn_only_ratio": deque(maxlen=log_interval),
    }

    loop_start = time.time()
    last_save_iter = 0
    iteration_offset = (
        int(getattr(algorithm, "current_iteration", -1)) + 1
        if getattr(algorithm, "student_checkpoint_loaded", False)
        else 0
    )
    next_save_time = (
        loop_start + save_time_interval_seconds
        if save_time_interval_seconds > 0
        else None
    )

    # Main loop
    iteration = 0
    while max_iterations is None or iteration < max_iterations:
        global_iteration = iteration_offset + iteration
        algorithm.current_iteration = global_iteration
        augmenter.set_iteration(global_iteration)
        algorithm.set_student_input_dropout_scale(augmenter.strength)
        ep_start = time.time()
        if dagger_training:
            if global_iteration < dagger_warmup_iterations:
                student_drive_ratio = 0.0
            else:
                progress = min(
                    1.0,
                    (global_iteration - dagger_warmup_iterations)
                    / dagger_ramp_iterations,
                )
                student_drive_ratio = dagger_start_ratio + (
                    dagger_end_ratio - dagger_start_ratio
                ) * progress
        else:
            student_drive_ratio = float(student_drive)

        sequence_collector = None
        if sequence_training:
            sequence_collector = {
                "env_ids": torch.randperm(
                    agent.num_envs, device=agent.device
                )[:sequence_replay_envs],
                "student_obs": [],
                "teacher_obs": [],
                "dones": [],
            }

        for _step in range(num_steps_per_env):
            obs, step_metrics = _lbc_step(
                env,
                agent,
                algorithm,
                obs,
                student_drive=student_drive,
                dagger_training=dagger_training,
                student_drive_ratio=student_drive_ratio,
                drive_scheduler=drive_scheduler,
                augmenter=augmenter,
                sequence_collector=sequence_collector,
            )
            for key, value in step_metrics.items():
                if key not in metric_windows:
                    metric_windows[key] = deque(maxlen=log_interval)
                metric_windows[key].append(value)

        if sequence_collector is not None:
            replay_obs = torch.stack(sequence_collector["student_obs"], dim=1)
            replay_teacher_obs = torch.stack(
                sequence_collector["teacher_obs"], dim=1
            )
            replay_dones = torch.stack(sequence_collector["dones"], dim=1).bool()
            for _epoch in range(sequence_epochs):
                replay_hidden = None
                for start in range(0, num_steps_per_env, tbptt_steps):
                    end = min(start + tbptt_steps, num_steps_per_env)
                    chunk_obs = replay_obs[:, start:end].to(
                        device=agent.device, dtype=torch.float32
                    )
                    chunk_teacher_obs = replay_teacher_obs[:, start:end].to(
                        device=agent.device, dtype=torch.float32
                    )
                    chunk_dones = replay_dones[:, start:end].to(agent.device)
                    sequence_metrics, replay_hidden = algorithm.update_sequence(
                        chunk_obs,
                        chunk_dones,
                        hidden_state=replay_hidden,
                        teacher_obs_sequence=chunk_teacher_obs,
                    )
                    if replay_hidden is not None:
                        keep = (~chunk_dones[:, -1]).to(
                            replay_hidden[0].dtype
                        ).view(1, -1, 1)
                        replay_hidden = tuple(state * keep for state in replay_hidden)
                    for key, value in sequence_metrics.items():
                        if key not in metric_windows:
                            metric_windows[key] = deque(maxlen=log_interval)
                        metric_windows[key].append(value)
            # The replay optimizer changed the recurrent encoder.  Do not carry
            # a live hidden state produced by the previous parameter values.
            algorithm.reset_student_rollout_state(agent.num_envs)
            agent.learn(list_sample_data=None)

        # LR scheduler 步进
        if lr_scheduler is not None and iteration < lr_schedule_iterations:
            lr_scheduler.step()

        # 日志
        if (iteration + 1) % log_interval == 0 or iteration == 0:

            def _avg(buf):
                return sum(buf) / max(1, len(buf))

            cur_lr = algorithm.optimizer.param_groups[0]["lr"]
            dt = time.time() - ep_start

            mean_mse = _avg(metric_windows["mse_loss"])
            mean_action = _avg(metric_windows["action_consistency_loss"])
            mean_l2 = _avg(metric_windows["l2_distance"])
            mean_cos = _avg(metric_windows["cos_sim"])
            mean_s_std = _avg(metric_windows["student_std"])
            mean_t_std = _avg(metric_windows["teacher_std"])
            mean_grad = _avg(metric_windows["grad_norm"])
            mean_drive = _avg(metric_windows["student_drive_ratio"])
            mean_stair_weight = _avg(metric_windows["stair_weight_mean"])
            mean_stair_edge = _avg(metric_windows["stair_edge_strength"])
            mean_aug = _avg(metric_windows["augmentation_strength"])
            mean_hard = _avg(metric_windows["hard_weight_mean"])
            mean_uwb_blend = _avg(metric_windows["uwb_cmd_blend"])
            mean_uwb_vx = _avg(metric_windows["uwb_cmd_vx"])
            mean_uwb_wz = _avg(metric_windows["uwb_cmd_abs_wz"])
            mean_uwb_turn = _avg(metric_windows["uwb_cmd_turn_only_ratio"])
            # angle_deg: 学生/教师 latent 的夹角（度）。两侧均 L2-normed，
            # 故 mse ≡ 2(1-cos)，真正可读指标是角度，越小越贴合。
            angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
            logger.info(
                f"[LBC-Loco] local_iter={iteration+1}/{max_iterations_label}  "
                f"global_iter={global_iteration+1}  "
                f"angle={angle_deg:.2f}deg  cos={mean_cos:.4f}  "
                f"mse={mean_mse:.5f}  action={mean_action:.5f}  l2={mean_l2:.4f}  "
                f"s_lat_bstd={mean_s_std:.4f}  t_lat_bstd={mean_t_std:.4f}  "
                f"student_drive={mean_drive:.3f}  "
                f"aug={mean_aug:.2f} hard_w={mean_hard:.2f}  "
                f"uwb_blend={mean_uwb_blend:.2f} vx={mean_uwb_vx:.3f} "
                f"|wz|={mean_uwb_wz:.3f} turn_only={mean_uwb_turn:.2%}  "
                f"stair_w={mean_stair_weight:.2f} edge={mean_stair_edge:.4f}  "
                f"grad={mean_grad:.3f}  lr={cur_lr:.2e}  "
                f"total_steps={algorithm.total_steps}  iter_time={dt:.2f}s"
            )
            if monitor is not None:
                try:
                    monitor.put_data(
                        {
                            os.getpid(): {
                                "iteration": global_iteration + 1,
                                "angle_deg": angle_deg,
                                "cos_sim": mean_cos,
                                "mse_loss": mean_mse,
                                "action_consistency_loss": mean_action,
                                "l2_distance": mean_l2,
                                "student_std": mean_s_std,
                                "teacher_std": mean_t_std,
                                "grad_norm": mean_grad,
                                "student_drive_ratio": mean_drive,
                                "augmentation_strength": mean_aug,
                                "hard_weight_mean": mean_hard,
                                "uwb_cmd_blend": mean_uwb_blend,
                                "uwb_cmd_vx": mean_uwb_vx,
                                "uwb_cmd_abs_wz": mean_uwb_wz,
                                "uwb_cmd_turn_only_ratio": mean_uwb_turn,
                                "total_steps": algorithm.total_steps,
                            }
                        }
                    )
                except Exception as e:
                    logger.warning(f"[LBC-Loco] monitor.put_data failed: {e}")

        # 保存（仅训练模式；student_drive=true 是纯评估，参数未更新，避免覆盖 preload 的 ckpt）
        if training_enabled:
            if (
                save_interval > 0
                and (iteration + 1) % save_interval == 0
                and iteration + 1 != last_save_iter
            ):
                agent.learn(list_sample_data=None)
                agent.save_model(id=str(global_iteration + 1))
                last_save_iter = iteration + 1
            if next_save_time is not None and time.time() >= next_save_time:
                if last_save_iter != iteration + 1:
                    agent.save_model(id=str(global_iteration + 1))
                    last_save_iter = iteration + 1
                while time.time() >= next_save_time:
                    next_save_time += save_time_interval_seconds
        iteration += 1

    # 最终保存（仅训练模式）
    if training_enabled:
        agent.save_model(id=str(algorithm.current_iteration + 1))
    total_time = time.time() - loop_start
    logger.info(
        f"[LBC-Loco] "
        f"{'DAgger training' if dagger_training else ('Training' if training_enabled else 'Student-drive eval')} "
        f"finished in {total_time:.1f}s, total steps={algorithm.total_steps}"
    )

    env.close()


def _lbc_step(
    env,
    agent,
    algorithm,
    obs,
    student_drive=False,
    dagger_training=False,
    student_drive_ratio=1.0,
    drive_scheduler=None,
    augmenter=None,
    sequence_collector=None,
):
    """LBC 单步。按 student_drive 分发教师/学生驱动 env，update 返回 metrics。"""
    device = agent.device
    if augmenter is not None:
        obs_for_model, aug_metrics = augmenter.apply(obs)
    else:
        obs_for_model, aug_metrics = obs, {}
    teacher_obs = _teacher_observation(
        obs,
        obs_for_model,
        algorithm.proprio_dim,
        algorithm.scan_dim,
    )

    # 1. 选择驱动源
    if dagger_training:
        teacher_actions, student_actions, step_metrics = algorithm.update_dagger_step(
            obs_for_model,
            teacher_obs=teacher_obs,
        )
        use_student = (
            drive_scheduler.sample(student_drive_ratio)
            if drive_scheduler is not None
            else torch.rand(student_actions.shape[0], 1, device=device)
            < student_drive_ratio
        )
        actions = torch.where(use_student, student_actions, teacher_actions)
        step_metrics["student_drive_ratio"] = use_student.float().mean().item()
        step_metrics["student_action_abs"] = student_actions.abs().mean().item()
        step_metrics["teacher_action_abs"] = teacher_actions.abs().mean().item()
        agent.learn(list_sample_data=None)
    elif student_drive:
        actions, step_metrics = algorithm.evaluate_student_step(obs_for_model)
        step_metrics["student_drive_ratio"] = 1.0
        step_metrics["student_action_abs"] = actions.abs().mean().item()
    else:
        actions = algorithm.act_teacher(obs)
        step_metrics = algorithm.update(obs_for_model, teacher_obs=teacher_obs)
        step_metrics["student_drive_ratio"] = 0.0
        step_metrics["teacher_action_abs"] = actions.abs().mean().item()
        agent.learn(list_sample_data=None)
    actions_clipped = torch.clip(actions, -6.0, 6.0).to(device)

    step_metrics.update(aug_metrics)

    # 3. env.step
    step_data = env.step(actions_clipped)
    if step_data is None:
        raise RuntimeError("[LBC] env.step returned None")

    frame_no, next_obs, rewards, terminated, truncated, (infos, privileged_obs) = step_data
    next_obs = torch.as_tensor(next_obs).to(device)

    # 4. LSTM 隐状态管理
    dones = torch.logical_or(
        torch.as_tensor(terminated).to(device),
        torch.as_tensor(truncated).to(device),
    ).view(-1)
    if sequence_collector is not None:
        env_ids = sequence_collector["env_ids"]
        sequence_collector["student_obs"].append(
            obs_for_model.index_select(0, env_ids)
            .detach()
            .to(device="cpu", dtype=torch.float16)
        )
        sequence_collector["teacher_obs"].append(
            teacher_obs.index_select(0, env_ids)
            .detach()
            .to(device="cpu", dtype=torch.float16)
        )
        sequence_collector["dones"].append(
            dones.index_select(0, env_ids).detach().to("cpu")
        )
    if dones.any():
        algorithm.reset_student_hidden_states(dones)
        if drive_scheduler is not None:
            drive_scheduler.reset(dones)
        if augmenter is not None:
            augmenter.reset(dones)

    return next_obs, step_metrics
