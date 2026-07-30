#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright 漏 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import os
import math
import time
from typing import Dict, Optional, Tuple
from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import RolloutStorage
from agent_ppo.feature.velocity_curriculum import (
    VelocityCurriculum,
    sample_rollout_velocity_stats,
)
from tools.train_env_conf_validate import check_usr_conf
from tools.utils import load_reward_keys_from_monitor_config
import torch
from collections import deque, defaultdict


class TrackSim2RealAugmenter:
    """Progressively expose a policy to realistic sensing/control errors.

    This class does not keep a reference to EnvWrapper.  The caller supplies
    dimensions explicitly, which also makes it usable with the platform's thin
    wrappers that do not expose ``num_envs``.
    """

    PROPRIO_DIM = 45
    SCAN_START = 45
    SCAN_END = 301
    GOAL_START = 301
    GOAL_END = 304

    def __init__(self, num_envs: int, num_actions: int, device, config: dict | None = None, logger=None):
        self.num_envs = int(num_envs)
        self.num_actions = int(num_actions)
        self.device = torch.device(device)
        self.config = dict(config or {})
        self.logger = logger
        self.enabled = bool(self.config.get("enabled", True))
        fixed_strength = self.config.get("fixed_strength")
        self.fixed_strength = (
            None
            if fixed_strength is None
            else max(0.0, min(float(fixed_strength), 1.5))
        )
        self.clean_updates = max(0, int(self.config.get("clean_updates", 25)))
        self.ramp_updates = max(1, int(self.config.get("ramp_updates", 400)))
        self.max_strength = max(0.0, min(float(self.config.get("max_strength", 1.0)), 1.5))
        self.plateau_strength = max(
            0.0,
            min(float(self.config.get("plateau_strength", self.max_strength)), self.max_strength),
        )
        self.plateau_updates = max(0, int(self.config.get("plateau_updates", 0)))
        self.tail_ramp_updates = max(1, int(self.config.get("tail_ramp_updates", self.ramp_updates)))
        # strength 是所有噪声的总课程倍率。每个 update 调 set_update() 计算，
        # 后面所有 randn/rand 采样都会乘这个倍率，形成从干净到强噪声的训练课程。
        self.strength = (
            self.fixed_strength
            if self.enabled and self.fixed_strength is not None
            else 0.0
        )
        self.update = 0

        # Every persistent tensor is created outside the rollout inference-mode.
        self.goal_yaw_bias = torch.zeros(self.num_envs, device=self.device)
        self.goal_scale = torch.ones(self.num_envs, device=self.device)
        self.proprio_bias = torch.zeros(self.num_envs, self.PROPRIO_DIM, device=self.device)
        self.action_gain = torch.ones(self.num_envs, self.num_actions, device=self.device)
        self.action_bias = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        # Real-robot diagnostics show different command-to-joint delays for the
        # three Go2 joint groups (hip/thigh/calf).  Keep a per-joint delay and a
        # deep enough history for the measured 40--80 ms range at 50 Hz.
        self.action_delay_max_steps = max(
            1, int(self.config.get("action_delay_history_steps", 4))
        )
        self.action_delay = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.long, device=self.device
        )
        self.response_alpha = torch.zeros(
            self.num_envs, self.num_actions, device=self.device
        )
        self.action_history = torch.zeros(
            self.action_delay_max_steps + 1,
            self.num_envs,
            self.num_actions,
            device=self.device,
        )
        self.previous_executed_action = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self.last_goal = torch.zeros(self.num_envs, 3, device=self.device)
        self.last_scan = torch.zeros(self.num_envs, self.SCAN_END - self.SCAN_START, device=self.device)
        # Hardware height-scan faults are spatial as well as temporal.
        self.scan_noise_std = max(0.0, float(self.config.get("height_scan_noise_std", 0.012)))
        self.scan_dropout_probability = min(max(float(self.config.get("height_scan_dropout_probability", 0.0)), 0.0), 0.95)
        self.scan_block_probability = min(max(float(self.config.get("height_scan_block_probability", 0.0)), 0.0), 1.0)
        self.scan_block_height = self._scan_extent(self.config.get("height_scan_block_height", [2, 5]))
        self.scan_block_width = self._scan_extent(self.config.get("height_scan_block_width", [2, 7]))
        self.scan_edge_crop_probability = min(max(float(self.config.get("height_scan_edge_crop_probability", 0.0)), 0.0), 1.0)
        self.scan_edge_crop_max_cells = max(1, min(int(self.config.get("height_scan_edge_crop_max_cells", 3)), 8))
        self.goal_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.scan_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_stale_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.goal_dropout_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.proprio_delay_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.previous_proprio = torch.zeros(self.num_envs, self.PROPRIO_DIM, device=self.device)
        self.proprio_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.reset_all()

    def set_update(self, update: int) -> None:
        self.update = max(0, int(update))
        if not self.enabled:
            self.strength = 0.0
        elif self.fixed_strength is not None:
            self.strength = self.fixed_strength
        elif self.update < self.clean_updates:
            self.strength = 0.0
        elif self.update < self.clean_updates + self.ramp_updates:
            progress = (self.update - self.clean_updates + 1) / float(self.ramp_updates)
            # 第一段课程算法：半余弦 ramp。
            # progress 从 0 到 1，strength = plateau * 0.5 * (1 - cos(pi * progress))。
            # 好处是开始和结束斜率都接近 0，不会突然把 PPO 的观测分布打断。
            progress = max(0.0, min(progress, 1.0))
            self.strength = self.plateau_strength * 0.5 * (1.0 - math.cos(math.pi * progress))
        elif self.update < self.clean_updates + self.ramp_updates + self.plateau_updates:
            # 中间平台期：固定 strength，不继续增加噪声。
            # 这段是给策略消化扰动的，避免每个 update 都在追一个变化的分布。
            self.strength = self.plateau_strength
        else:
            tail_update = (
                self.update - self.clean_updates - self.ramp_updates - self.plateau_updates + 1
            )
            progress = max(0.0, min(tail_update / float(self.tail_ramp_updates), 1.0))
            # 尾段再次用半余弦从 plateau_strength 升到 max_strength。
            smooth = 0.5 * (1.0 - math.cos(math.pi * progress))
            self.strength = self.plateau_strength + (
                self.max_strength - self.plateau_strength
            ) * smooth

    def _uniform(self, shape, low: float, high: float, dtype=torch.float32):
        value = torch.rand(shape, device=self.device, dtype=dtype)
        return value * (high - low) + low

    def reset_all(self) -> None:
        self.reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def reset(self, dones: torch.Tensor) -> None:
        """Resample episode-constant calibration errors for finished envs."""
        with torch.inference_mode(False), torch.no_grad():
            mask = dones.reshape(-1).to(device=self.device, dtype=torch.bool)
            if mask.numel() != self.num_envs or not bool(mask.any()):
                return
            ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            count = int(ids.numel())
            s = max(self.strength, 0.05 if self.update == 0 else 0.0)
            actuator_scale = max(
                0.0,
                min(float(self.config.get("actuator_strength_scale", 0.55)), 1.0),
            )
            curriculum_ratio = min(s / max(self.max_strength, 1.0e-6), 1.0)
            # Actuator latency is much more destructive to a learned gait than
            # comparable sensor noise.  Introduce it later in the curriculum
            # while still reaching the configured endpoint for sim-to-real.
            actuator_ramp_power = max(
                1.0, float(self.config.get("actuator_ramp_power", 2.0))
            )
            actuator_s = (curriculum_ratio**actuator_ramp_power) * actuator_scale

            # UWB episode 级标定误差：每个 env reset 时采一次，整回合保持。
            # yaw_bias ~ Uniform(-bearing_bias*s, +bearing_bias*s)，distance scale ~ Uniform(1-e, 1+e)。
            # 这模拟“真机安装/坐标系/比例尺长期偏”，不是每帧白噪声。
            yaw_max = float(self.config.get("uwb_bearing_bias_rad", 0.05)) * s
            scale_max = float(self.config.get("uwb_distance_scale_error", 0.04)) * s
            self.goal_yaw_bias[ids] = self._uniform((count,), -yaw_max, yaw_max)
            self.goal_scale[ids] = self._uniform((count,), 1.0 - scale_max, 1.0 + scale_max)

            # 本体感觉 episode 级 bias：reset 时采一次，整回合保持。
            # 用 randn 正态分布给不同观测段不同尺度，模拟 IMU/关节零点偏移。
            self.proprio_bias[ids] = 0.0
            self.proprio_bias[ids, 0:3] = torch.randn(count, 3, device=self.device) * (0.015 * s)
            self.proprio_bias[ids, 3:6] = torch.randn(count, 3, device=self.device) * (0.005 * s)
            self.proprio_bias[ids, 9:21] = torch.randn(count, 12, device=self.device) * (0.004 * s)
            self.proprio_bias[ids, 21:33] = torch.randn(count, 12, device=self.device) * (0.035 * s)

            # 执行器 episode 级随机化：gain/bias/delay/response_alpha 都在 reset 时采样。
            # gain/bias 模拟电机响应和零点差异；delay 模拟总线/控制周期滞后；
            # response_alpha 是一阶低通比例，用来模拟命令不是瞬时到达目标动作。
            global_gain = self._uniform(
                (count, 1), 1.0 - 0.04 * actuator_s, 1.0 + 0.04 * actuator_s
            )
            group_gain_error = self._joint_group_values(
                self.config.get("action_gain_error_by_group", [0.06, 0.08, 0.12]),
                fallback=0.08,
            )
            joint_gain = 1.0 + self._uniform(
                (count, self.num_actions), -1.0, 1.0
            ) * group_gain_error.unsqueeze(0) * actuator_s
            self.action_gain[ids] = global_gain * joint_gain
            group_bias = self._joint_group_values(
                self.config.get("action_bias_abs_by_group", [0.015, 0.020, 0.030]),
                fallback=0.02,
            )
            self.action_bias[ids] = self._uniform(
                (count, self.num_actions), -1.0, 1.0
            ) * group_bias.unsqueeze(0) * actuator_s
            delay_probability = min(float(self.config.get("action_delay_probability", 0.35)) * actuator_s, 0.90)
            group_max_delay = self._joint_group_values(
                self.config.get("action_delay_max_steps_by_group", [3, 2, 4]),
                fallback=float(self.action_delay_max_steps),
            ).round().long().clamp_(0, self.action_delay_max_steps)
            # delay 采样算法：先为每个关节采 [1, group_max_delay] 的整数帧延迟，
            # 再用 Bernoulli(use_delay) 决定这个关节/腿是否真的启用延迟。
            sampled_delay = 1 + torch.floor(
                torch.rand(count, self.num_actions, device=self.device)
                * group_max_delay.clamp(min=1).unsqueeze(0).float()
            ).long()
            if self.num_actions == 12:
                # One actuator bus/leg tends to lag together; share the gate
                # within each leg while retaining hip/thigh/calf delay lengths.
                use_delay = (
                    torch.rand(count, 4, 1, device=self.device) < delay_probability
                ).expand(-1, -1, 3).reshape(count, 12)
            else:
                use_delay = torch.rand(count, self.num_actions, device=self.device) < delay_probability
            self.action_delay[ids] = torch.where(
                use_delay, sampled_delay, torch.zeros_like(sampled_delay)
            )
            group_response = self._joint_group_values(
                self.config.get("response_alpha_max_by_group", [0.14, 0.12, 0.22]),
                fallback=float(self.config.get("response_alpha_max", 0.12)),
            )
            self.response_alpha[ids] = self._uniform(
                (count, self.num_actions), 0.0, 1.0
            ) * group_response.unsqueeze(0) * actuator_s
            # 本体感觉延迟是 env 粒度 Bernoulli mask。命中后 apply_observation 用上一帧 proprio。
            proprio_delay_probability = min(float(self.config.get("proprio_delay_probability", 0.10)) * s, 0.30)
            self.proprio_delay_mask[ids] = torch.rand(count, device=self.device) < proprio_delay_probability

            self.action_history[:, ids] = 0.0
            self.previous_executed_action[ids] = 0.0
            self.goal_valid[ids] = False
            self.scan_valid[ids] = False
            self.proprio_valid[ids] = False
            self.goal_stale_left[ids] = 0
            self.goal_dropout_left[ids] = 0

    @staticmethod
    def _scan_extent(value) -> tuple[int, int]:
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            value = [2, 5]
        low = max(1, min(int(value[0]), 16))
        high = max(low, min(int(value[1]), 16))
        return low, high

    def _augment_height_scan(self, scan: torch.Tensor, strength: float) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Corrupt 16×16 scans with noisy, stale, and missing regions."""
        scan = scan.detach().clone()
        # 1) 高斯白噪声：每个 scan ray 独立加 N(0, sigma^2)，sigma = config * strength。
        noise = self.scan_noise_std * strength
        if noise > 0.0:
            scan.add_(torch.randn_like(scan) * noise)
        # 2) 帧级 stale：每个 env 用 Bernoulli(p) 判断是否整帧复用上一帧 scan。
        stale_probability = min(float(self.config.get("height_scan_stale_probability", 0.015)) * strength, 0.35)
        stale = (torch.rand(self.num_envs, device=self.device) < stale_probability) & self.scan_valid
        scan = torch.where(stale.unsqueeze(1), self.last_scan, scan)

        grid = scan.view(self.num_envs, 16, 16)
        # 3) 点级 dropout：16x16 每个格子独立 Bernoulli(p)，命中后置 0。
        dropout = torch.rand_like(grid) < (self.scan_dropout_probability * strength)
        if dropout.any():
            grid = grid.masked_fill(dropout, 0.0)

        # 4) 块状遮挡：每个 env 先 Bernoulli 决定是否遮挡，再随机矩形高宽和左上角。
        block = torch.rand(self.num_envs, device=self.device) < (self.scan_block_probability * strength)
        rows = torch.arange(16, device=self.device).view(1, 16, 1)
        cols = torch.arange(16, device=self.device).view(1, 1, 16)
        block_h = torch.randint(self.scan_block_height[0], self.scan_block_height[1] + 1, (self.num_envs,), device=self.device)
        block_w = torch.randint(self.scan_block_width[0], self.scan_block_width[1] + 1, (self.num_envs,), device=self.device)
        y0 = torch.floor(torch.rand(self.num_envs, device=self.device) * (17 - block_h).float()).long()
        x0 = torch.floor(torch.rand(self.num_envs, device=self.device) * (17 - block_w).float()).long()
        block_mask = (block.view(-1, 1, 1) & (rows >= y0.view(-1, 1, 1)) & (rows < (y0 + block_h).view(-1, 1, 1)) & (cols >= x0.view(-1, 1, 1)) & (cols < (x0 + block_w).view(-1, 1, 1)))
        if block_mask.any():
            grid = grid.masked_fill(block_mask, 0.0)

        # 5) 边缘裁剪：随机选择 top/bottom/left/right，一整条边裁掉若干格。
        edge_crop = torch.rand(self.num_envs, device=self.device) < (self.scan_edge_crop_probability * strength)
        crop_size = torch.randint(1, self.scan_edge_crop_max_cells + 1, (self.num_envs,), device=self.device)
        edge = torch.randint(0, 4, (self.num_envs,), device=self.device)
        top = (edge == 0).view(-1, 1, 1) & (rows < crop_size.view(-1, 1, 1))
        bottom = (edge == 1).view(-1, 1, 1) & (rows >= (16 - crop_size).view(-1, 1, 1))
        left = (edge == 2).view(-1, 1, 1) & (cols < crop_size.view(-1, 1, 1))
        right = (edge == 3).view(-1, 1, 1) & (cols >= (16 - crop_size).view(-1, 1, 1))
        edge_mask = edge_crop.view(-1, 1, 1) & (top | bottom | left | right)
        if edge_mask.any():
            grid = grid.masked_fill(edge_mask, 0.0)

        scan = grid.reshape(self.num_envs, -1)
        self.last_scan.copy_(scan)
        self.scan_valid.fill_(True)
        return scan, {
            "sim2real_scan_stale_ratio": stale.float().mean(),
            "sim2real_scan_dropout_ratio": dropout.float().mean(),
            "sim2real_scan_block_ratio": block.float().mean(),
            "sim2real_scan_edge_crop_ratio": edge_crop.float().mean(),
        }

    def apply_observation(self, observation: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.enabled or self.strength <= 0.0:
            zero = observation.new_tensor(0.0)
            return observation, {
                "sim2real_strength": zero,
                "sim2real_uwb_stale_ratio": zero,
                "sim2real_uwb_dropout_ratio": zero,
                "sim2real_proprio_delay_ratio": zero,
            }
        if observation.ndim != 2 or observation.shape[0] != self.num_envs:
            raise ValueError(f"Unexpected TrackNav observation shape: {tuple(observation.shape)}")
        if observation.shape[1] < self.SCAN_END:
            raise ValueError(
                f"Track Sim2Real requires at least {self.SCAN_END} raw observations, "
                f"got {observation.shape[1]}."
            )

        with torch.inference_mode(False), torch.no_grad():
            obs = observation.detach().clone()
            s = float(self.strength)

            # 本体感觉处理顺序：先按 mask 选择“当前帧/上一帧”，再加 episode bias 和每帧 randn。
            proprio = obs[:, : self.PROPRIO_DIM]
            delayed = self.proprio_delay_mask & self.proprio_valid
            proprio = torch.where(delayed.unsqueeze(1), self.previous_proprio, proprio)
            self.previous_proprio.copy_(obs[:, : self.PROPRIO_DIM])
            self.proprio_valid.fill_(True)
            proprio = proprio + self.proprio_bias
            proprio[:, 0:3] += torch.randn_like(proprio[:, 0:3]) * (0.03 * s)
            proprio[:, 3:6] += torch.randn_like(proprio[:, 3:6]) * (0.01 * s)
            proprio[:, 9:21] += torch.randn_like(proprio[:, 9:21]) * (0.008 * s)
            proprio[:, 21:33] += torch.randn_like(proprio[:, 21:33]) * (0.08 * s)
            obs[:, : self.PROPRIO_DIM] = proprio

            scan, scan_metrics = self._augment_height_scan(
                obs[:, self.SCAN_START : self.SCAN_END], s
            )
            obs[:, self.SCAN_START : self.SCAN_END] = scan

            if obs.shape[1] < self.GOAL_END:
                metrics = {
                    "sim2real_strength": obs.new_tensor(s),
                    "sim2real_uwb_stale_ratio": obs.new_tensor(0.0),
                    "sim2real_uwb_dropout_ratio": obs.new_tensor(0.0),
                    "sim2real_proprio_delay_ratio": delayed.float().mean(),
                }
                metrics.update(scan_metrics)
                return obs, metrics
            # UWB goal 处理顺序：episode yaw/scale 标定误差 -> 每帧高斯噪声 -> stale/dropout 保持旧值。
            goal = obs[:, self.GOAL_START : self.GOAL_END]
            xy = goal[:, :2]
            angle = self.goal_yaw_bias + torch.randn(self.num_envs, device=self.device) * (0.02 * s)
            c, sn = torch.cos(angle), torch.sin(angle)
            rotated = torch.stack((c * xy[:, 0] - sn * xy[:, 1], sn * xy[:, 0] + c * xy[:, 1]), dim=1)
            goal = goal.clone()
            goal[:, :2] = rotated * self.goal_scale.unsqueeze(1)
            goal[:, :2] += torch.randn_like(goal[:, :2]) * (0.05 * s)
            goal[:, 2:3] += torch.randn_like(goal[:, 2:3]) * (0.025 * s)

            # stale/dropout 都是“事件触发 + 持续多帧”：先 Bernoulli 决定是否开始，
            # 再 randint 采持续帧数，倒计时期间一直输出 last_goal。
            start_stale = torch.rand(self.num_envs, device=self.device) < min(
                float(self.config.get("uwb_stale_probability", 0.003)) * s, 0.03
            )
            stale_duration = torch.randint(2, 7, (self.num_envs,), device=self.device)
            self.goal_stale_left.copy_(torch.where(start_stale, stale_duration, self.goal_stale_left))
            stale = (self.goal_stale_left > 0) & self.goal_valid
            self.goal_stale_left.copy_(torch.clamp(self.goal_stale_left - 1, min=0))

            start_dropout = torch.rand(self.num_envs, device=self.device) < min(
                float(self.config.get("uwb_dropout_probability", 0.0005)) * s, 0.01
            )
            dropout_duration = torch.randint(1, 4, (self.num_envs,), device=self.device)
            self.goal_dropout_left.copy_(torch.where(start_dropout, dropout_duration, self.goal_dropout_left))
            dropout = (self.goal_dropout_left > 0) & self.goal_valid
            self.goal_dropout_left.copy_(torch.clamp(self.goal_dropout_left - 1, min=0))

            hold_goal = stale | dropout
            output_goal = torch.where(hold_goal.unsqueeze(1), self.last_goal, goal)
            update_goal = ~hold_goal
            self.last_goal.copy_(torch.where(update_goal.unsqueeze(1), goal, self.last_goal))
            self.goal_valid.fill_(True)
            obs[:, self.GOAL_START : self.GOAL_END] = output_goal

            metrics = {
                "sim2real_strength": obs.new_tensor(s),
                "sim2real_uwb_stale_ratio": stale.float().mean(),
                "sim2real_uwb_dropout_ratio": dropout.float().mean(),
                "sim2real_proprio_delay_ratio": delayed.float().mean(),
            }
            metrics.update(scan_metrics)
            return obs, metrics

    def _joint_group_values(self, values, fallback: float) -> torch.Tensor:
        """Expand hip/thigh/calf settings to the policy action dimension."""
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            values = [fallback, fallback, fallback]
        groups = torch.tensor(values, device=self.device, dtype=torch.float32)
        if self.num_actions == 12:
            # Isaac/Go2 policy order is per-leg: hip, thigh, calf.  This is also
            # consistent with reward joint indices hip=[0,3,6,9].
            return groups.repeat(4)
        # Keep the augmenter usable for non-Go2 action spaces.
        boundaries = torch.div(
            torch.arange(self.num_actions, device=self.device) * 3,
            max(self.num_actions, 1),
            rounding_mode="floor",
        ).clamp_(max=2)
        return groups[boundaries]

    def apply_action(self, action: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.enabled or self.strength <= 0.0:
            zero = action.new_tensor(0.0)
            return action, {
                "sim2real_action_delay_ratio": zero,
                "sim2real_action_delay_mean_frames": zero,
                "sim2real_action_delay_nonzero_ratio": zero,
                "sim2real_action_gain_error": zero,
            }
        with torch.inference_mode(False), torch.no_grad():
            # 执行动作算法：先做 target = action * gain + bias，模拟电机标定误差。
            target = action.detach().clone() * self.action_gain + self.action_bias
            # action_history 是环形/移位历史。第 0 层最新，第 k 层表示 k 帧前命令。
            self.action_history[1:].copy_(self.action_history[:-1].clone())
            self.action_history[0].copy_(target)
            env_ids = torch.arange(self.num_envs, device=self.device).unsqueeze(1)
            action_ids = torch.arange(self.num_actions, device=self.device).unsqueeze(0)
            # 用 action_delay 作为索引取 k 帧前命令，得到 delayed_target。
            delayed_target = self.action_history[
                self.action_delay, env_ids, action_ids
            ]
            # 一阶响应滞后：executed = (1-alpha)*delayed + alpha*previous_executed。
            executed = (1.0 - self.response_alpha) * delayed_target + self.response_alpha * self.previous_executed_action
            self.previous_executed_action.copy_(executed)
            metrics = {
                # Preserve the historic ratio name for dashboard compatibility.
                "sim2real_action_delay_ratio": (self.action_delay > 0).float().mean(),
                "sim2real_action_delay_mean_frames": self.action_delay.float().mean(),
                "sim2real_action_delay_nonzero_ratio": (self.action_delay > 0).float().mean(),
                "sim2real_action_gain_error": torch.abs(self.action_gain - 1.0).mean(),
                "sim2real_action_response_lag": self.response_alpha.mean(),
                "sim2real_actuator_strength": action.new_tensor(
                    min(float(self.strength) / max(float(self.max_strength), 1.0e-6), 1.0)
                    * max(0.0, min(float(self.config.get("actuator_strength_scale", 0.55)), 1.0))
                ),
            }
            return executed, metrics







class _LegacyInlineVelocityCurriculum:
    """Performance-based velocity curriculum, mirroring terrain curriculum logic.

    Promotes to next velocity stage when mean reward_track_lin_vel_xy >
    promote_threshold for promote_count consecutive episode-batch checks.
    Demotes to previous stage when it falls below demote_threshold for
    demote_count consecutive checks. Neither counter changes when the metric
    stays in the neutral zone [demote_threshold, promote_threshold).

    Completely independent of terrain.curriculum 鈥?terrain difficulty is managed
    separately (num_rows=10, difficulty_range=[0,1.0]). Stage changes call
    env.reset(usr_conf) to apply new velocity ranges.
    Policy weights are NOT affected 鈥?only env command-sampling changes.

    Configuration is loaded from usr_conf["velocity_curriculum"] (TOML section
    [velocity_curriculum]), so all thresholds and stage definitions live in the
    TOML file rather than being hard-coded here.

    鎬ц兘椹卞姩鐨勯€熷害璇剧▼锛屽鐢ㄥ湴褰㈣绋嬮€昏緫锛堣〃鐜板ソ鍒欏崌绾э紝宸垯闄嶇骇锛夈€?    涓?terrain.curriculum 瀹屽叏鐙珛鈥斺€斿湴褰㈤毦搴︾敱 TOML [terrain] 鑺傜嫭绔嬬鐞?    锛?0 妗ｏ紝瑕嗙洊瀹屾暣 [0,1] 闅惧害甯︼級銆?    鎵€鏈夐槇鍊煎拰闃舵瀹氫箟鍧囦粠 TOML [velocity_curriculum] 鑺傝鍙栥€?    """

    # Default stages used only when usr_conf has no [velocity_curriculum] section.
    _DEFAULT_STAGES = [
        {"lin_vel_x": [0.0,  0.5], "lin_vel_y": [-0.3,  0.3], "ang_vel_yaw": [-1.0,  1.0]},
        {"lin_vel_x": [0.0,  1.0], "lin_vel_y": [-0.5,  0.5], "ang_vel_yaw": [-1.5,  1.5]},
        {"lin_vel_x": [0.0,  1.5], "lin_vel_y": [-0.8,  0.8], "ang_vel_yaw": [-1.5,  1.5]},
        {"lin_vel_x": [-0.5, 2.0], "lin_vel_y": [-1.0,  1.0], "ang_vel_yaw": [-1.5,  1.5]},
    ]

    # ep_info key used as performance signal.  Different framework versions may
    # expose reward terms with slightly different names, so lookup is tolerant.
    _TRACKING_KEY = "reward_track_lin_vel_xy"
    _TRACKING_KEY_CANDIDATES = (
        "reward_track_lin_vel_xy",
        "track_lin_vel_xy",
        "Episode_Reward/reward_track_lin_vel_xy",
        "Episode_Reward/track_lin_vel_xy",
    )

    def __init__(self, logger, usr_conf: dict):
        """Build curriculum from usr_conf["velocity_curriculum"] (TOML section).

        Falls back to _DEFAULT_STAGES / hard-coded thresholds if the section is absent.
        浠?TOML 鐨?[velocity_curriculum] 鑺傚姞杞介厤缃紱鑺傜己澶辨椂鍥為€€鍒伴粯璁ゅ€笺€?        """
        self.logger = logger
        vc_conf = usr_conf.get("velocity_curriculum", {})
        tracking_reward_conf = usr_conf.get("rewards", {}).get("track_lin_vel_xy", {})

        self._tracking_reward_weight = abs(float(tracking_reward_conf.get("weight", 1.0)))
        if self._tracking_reward_weight <= 1e-6:
            logger.warning(
                "[VelocityCurriculum] track_lin_vel_xy weight is non-positive; "
                "falling back to 1.0 for curriculum normalization. "
                "Please check [rewards.track_lin_vel_xy].weight in TOML."
            )
            self._tracking_reward_weight = 1.0

        self.promote_threshold: float = self._normalize_threshold(
            float(vc_conf.get("promote_threshold", 0.64)), "promote_threshold"
        )
        self.demote_threshold:  float = self._normalize_threshold(
            float(vc_conf.get("demote_threshold", 0.32)), "demote_threshold"
        )
        self.promote_count:     int   = int(vc_conf.get("promote_count", 5))
        self.demote_count:      int   = int(vc_conf.get("demote_count",  3))

        raw_stages = vc_conf.get("stages", None)
        if raw_stages:
            self.STAGES = [
                {
                    "lin_vel_x":   list(s["lin_vel_x"]),
                    "lin_vel_y":   list(s["lin_vel_y"]),
                    "ang_vel_yaw": list(s["ang_vel_yaw"]),
                }
                for s in raw_stages
            ]
        else:
            self.STAGES = self._DEFAULT_STAGES
            logger.warning(
                "[VelocityCurriculum] No [velocity_curriculum.stages] found in usr_conf; "
                "falling back to hard-coded default stages."
            )

        command_ranges = usr_conf.get("commands", {}).get("ranges", {})
        stage0 = self.STAGES[0]
        if (
            list(command_ranges.get("lin_vel_x", [])) != stage0["lin_vel_x"]
            or list(command_ranges.get("lin_vel_y", [])) != stage0["lin_vel_y"]
            or list(command_ranges.get("ang_vel_yaw", [])) != stage0["ang_vel_yaw"]
        ):
            raise ValueError(
                "Velocity curriculum Stage 0 must exactly match [commands.ranges] in TOML. "
                f"Got commands.ranges={command_ranges}, stage0={stage0}."
            )

        self._stage_idx = 0
        self._promote_streak = 0  # consecutive checks above promote_threshold
        self._demote_streak = 0   # consecutive checks below demote_threshold
        self._last_mean_tracking_reward = 0.0
        self._last_mean_tracking_ratio = 0.0
        self._tracking_key_resolved = None
        self._tracking_key_warning_logged = False
        self._debug_check_count = 0
        logger.info(
            f"[VelocityCurriculum] Initialized: {len(self.STAGES)} stages, "
            f"tracking_weight={self._tracking_reward_weight}, "
            f"promote_threshold={self.promote_threshold}, demote_threshold={self.demote_threshold}, "
            f"promote_count={self.promote_count}, demote_count={self.demote_count}"
        )

    def _normalize_threshold(self, threshold_value: float, field_name: str) -> float:
        """Normalize legacy absolute thresholds into reward-ratio thresholds.

        Historical configs stored absolute weighted reward thresholds (e.g. 1.6).
        That makes curriculum behavior drift every time reward weight changes.
        New configs should store ratios in [0, 1], e.g. 0.55 means 55% of the
        current track_lin_vel_xy maximum reward.
        鍘嗗彶閰嶇疆浣跨敤鍔犳潈 reward 鐨勭粷瀵归槇鍊硷紙濡?1.6锛夛紝reward weight 涓€鏀瑰氨浼氭紓銆?        鐜板湪缁熶竴杞负姣斾緥闃堝€硷細[0,1] 鍖洪棿锛?.55 琛ㄧず杈惧埌褰撳墠鏈€澶?tracking reward 鐨?55%銆?        """
        if threshold_value <= 1.0:
            return threshold_value

        normalized = threshold_value / self._tracking_reward_weight
        self.logger.warning(
            f"[VelocityCurriculum] {field_name}={threshold_value} detected as legacy absolute reward; "
            f"normalized to ratio {normalized:.3f} using tracking weight {self._tracking_reward_weight:.3f}."
        )
        return normalized

    @property
    def stage(self) -> int:
        return self._stage_idx

    @property
    def last_tracking_reward(self) -> float:
        return self._last_mean_tracking_reward

    @property
    def last_tracking_ratio(self) -> float:
        return self._last_mean_tracking_ratio

    def _resolve_tracking_metric(self, ep_info):
        """Return the tracking metric value and the key used to find it.

        杩斿洖 episode info 涓殑閫熷害杩借釜鎸囨爣鍊硷紝浠ュ強鍛戒腑鐨?key銆?        """
        if self._tracking_key_resolved and self._tracking_key_resolved in ep_info:
            return ep_info[self._tracking_key_resolved], self._tracking_key_resolved

        for key in self._TRACKING_KEY_CANDIDATES:
            if key in ep_info:
                self._tracking_key_resolved = key
                return ep_info[key], key

        for key, value in ep_info.items():
            normalized = str(key).replace("/", "_")
            if normalized.endswith("track_lin_vel_xy"):
                self._tracking_key_resolved = key
                return value, key

        return None, None

    def _mean_tracking_reward(self, ep_infos) -> Tuple[Optional[float], Optional[float]]:
        """Average reward_track_lin_vel_xy across completed episodes.

        Returns both the raw weighted reward and the normalized ratio.
        杩斿洖鍔犳潈鍚庣殑鍘熷 tracking reward锛屼互鍙婄浉瀵瑰綋鍓?reward weight 鐨勫綊涓€鍖栨瘮渚嬨€?        """
        values = []
        for ep_info in ep_infos:
            v, key = self._resolve_tracking_metric(ep_info)
            if key is None:
                continue
            values.append(v.float().mean().item() if isinstance(v, torch.Tensor) else float(v))
        if not values:
            if ep_infos and not self._tracking_key_warning_logged:
                sample_keys = list(ep_infos[0].keys())
                self.logger.warning(
                    "[VelocityCurriculum] Cannot find tracking metric for velocity curriculum. "
                    f"Tried keys={self._TRACKING_KEY_CANDIDATES}; "
                    f"sample episode keys={sample_keys[:40]}"
                )
                self._tracking_key_warning_logged = True
            return None, None

        mean_reward = sum(values) / len(values)
        mean_ratio = mean_reward / self._tracking_reward_weight
        return mean_reward, mean_ratio

    def _apply_stage(self, usr_conf, env, obs, critic_obs):
        """Write current stage ranges into usr_conf and call env.reset.
        Returns (obs, critic_obs, reset_happened: bool).
        reset_happened=False on env.reset failure so caller skips stat-tensor zeroing.
        """
        cfg = self.STAGES[self._stage_idx]
        usr_conf["commands"]["ranges"]["lin_vel_x"]   = cfg["lin_vel_x"]
        usr_conf["commands"]["ranges"]["lin_vel_y"]   = cfg["lin_vel_y"]
        usr_conf["commands"]["ranges"]["ang_vel_yaw"] = cfg["ang_vel_yaw"]
        self.logger.info(
            f"[VelocityCurriculum] 鈫?Stage {self._stage_idx}: "
            f"lin_vel_x={cfg['lin_vel_x']}, lin_vel_y={cfg['lin_vel_y']}, "
            f"ang_vel_yaw={cfg['ang_vel_yaw']} 鈥?calling env.reset"
        )
        data = env.reset(usr_conf)
        if data is None:
            self.logger.error("[VelocityCurriculum] env.reset failed after stage change!")
            raise RuntimeError("VelocityCurriculum env.reset failed after stage change")
        new_obs, new_critic_obs = data
        if new_critic_obs is None:
            new_critic_obs = new_obs
        return torch.clone(new_obs), torch.clone(new_critic_obs), True

    def check_and_update(self, ep_infos, usr_conf, env, obs, critic_obs, rollout_stats=None):
        """Check episode-batch performance and promote / demote stage if warranted.

        Call this BEFORE ep_infos.clear() so the current batch's data is available.
        Returns (obs, critic_obs, reset_happened: bool).
        reset_happened=True means env.reset was called; caller should zero
        cur_reward_sum / cur_episode_length to avoid stale statistics.

        鍦?ep_infos.clear() 鍓嶈皟鐢紝纭繚鑳借鍒板綋鍓嶆壒娆＄殑鏁版嵁銆?        reset_happened=True 鏃惰皟鐢ㄦ柟闇€娓呴浂 cur_reward_sum / cur_episode_length锛?        閬垮厤 env.reset 鍚庢棫绱鍊兼薄鏌?rewbuffer 缁熻銆?        """
        self._debug_check_count += 1
        rollout_stats = rollout_stats or {}
        mean_reward, mean_ratio = self._mean_tracking_reward(ep_infos)
        metric_source = "episode"
        if mean_reward is None or mean_ratio is None:
            rollout_reward = rollout_stats.get("rollout_track_lin_vel_xy_reward")
            rollout_ratio = rollout_stats.get("rollout_track_lin_vel_xy_ratio")
            if rollout_reward is not None and rollout_ratio is not None:
                mean_reward = float(rollout_reward)
                mean_ratio = float(rollout_ratio)
                metric_source = "rollout_critic_obs"

        if mean_reward is None or mean_ratio is None:
            if self._debug_check_count <= 10 or self._debug_check_count % 20 == 0:
                sample_keys = list(ep_infos[0].keys())[:40] if ep_infos else []
                self.logger.warning(
                    "[VelocityCurriculumDebug] no tracking metric available; "
                    f"check={self._debug_check_count}, ep_infos={len(ep_infos)}, "
                    f"resolved_key={self._tracking_key_resolved}, sample_keys={sample_keys}, "
                    f"rollout_stats_keys={list(rollout_stats.keys())}"
                )
            return obs, critic_obs, False

        self._last_mean_tracking_reward = mean_reward
        self._last_mean_tracking_ratio = mean_ratio

        stage_changed = False
        old_stage = self._stage_idx

        if mean_ratio >= self.promote_threshold:
            self._promote_streak += 1
            self._demote_streak = 0
            if self._promote_streak >= self.promote_count and self._stage_idx < len(self.STAGES) - 1:
                self._stage_idx += 1
                self._promote_streak = 0
                self.logger.warning(
                    f"[VelocityCurriculum] PROMOTE 鈫?stage {self._stage_idx} "
                    f"(tracking_ratio={mean_ratio:.3f} >= {self.promote_threshold:.3f}, "
                    f"tracking_reward={mean_reward:.3f}, "
                    f"for {self.promote_count} consecutive checks)"
                )
                stage_changed = True
        elif mean_ratio < self.demote_threshold:
            self._demote_streak += 1
            self._promote_streak = 0
            if self._demote_streak >= self.demote_count and self._stage_idx > 0:
                self._stage_idx -= 1
                self._demote_streak = 0
                self.logger.warning(
                    f"[VelocityCurriculum] DEMOTE 鈫?stage {self._stage_idx} "
                    f"(tracking_ratio={mean_ratio:.3f} < {self.demote_threshold:.3f}, "
                    f"tracking_reward={mean_reward:.3f}, "
                    f"for {self.demote_count} consecutive checks)"
                )
                stage_changed = True
        else:
            # Neutral zone: slowly decay both streaks to avoid oscillation
            self._promote_streak = max(0, self._promote_streak - 1)
            self._demote_streak = max(0, self._demote_streak - 1)

        if self._debug_check_count <= 10 or self._debug_check_count % 20 == 0 or stage_changed:
            current_cfg = self.STAGES[self._stage_idx]
            self.logger.warning(
                "[VelocityCurriculumDebug] "
                f"check={self._debug_check_count}, ep_infos={len(ep_infos)}, "
                f"source={metric_source}, key={self._tracking_key_resolved}, "
                f"reward={mean_reward:.4f}, "
                f"ratio={mean_ratio:.4f}, stage={old_stage}->{self._stage_idx}, "
                f"promote={self._promote_streak}/{self.promote_count} "
                f"@{self.promote_threshold:.3f}, "
                f"demote={self._demote_streak}/{self.demote_count} "
                f"@{self.demote_threshold:.3f}, "
                f"ranges={current_cfg}"
            )

        if stage_changed:
            return self._apply_stage(usr_conf, env, obs, critic_obs)
        return obs, critic_obs, False


def _initialize_training_state(env, agent, logger):
    """
    Initialize training state including storage, buffers, and observations.
    鍒濆鍖栬缁冪姸鎬侊紝鍖呮嫭瀛樺偍銆佺紦鍐插尯鍜岃娴嬨€?
    Returns:
        tuple: (storage, obs, critic_obs, ep_infos, rewbuffer, lenbuffer,
                cur_reward_sum, cur_episode_length, reward_keys, usr_conf)
        杩斿洖鍊硷細(storage, obs, critic_obs, ep_infos, rewbuffer, lenbuffer,
                cur_reward_sum, cur_episode_length, reward_keys, usr_conf)
    """
    usr_conf, usr_conf_file, is_eval, stage = Config.load_conf(logger)

    terrain_mode = usr_conf.get("terrain", {}).get("mode", "standard")
    if terrain_mode == "standard":
        terrain_conf = usr_conf.get("terrain", {}).get("standard", {})
        terrain_keys = (
            "pyramid_slope",
            "pyramid_slope_inv",
            "pyramid_stairs",
            "pyramid_stairs_inv",
            "maze",
        )
        terrain_total = sum(float(terrain_conf.get(key, {}).get("proportion", 0.0)) for key in terrain_keys)
        if abs(terrain_total - 1.0) > 1e-6:
            message = (
                f"Invalid standard terrain proportions: sum={terrain_total:.6f}, expected 1.0. "
                f"Please check {usr_conf_file}."
            )
            logger.error(message)
            raise ValueError(message)

    # Validate configuration before proceeding

    valid, message = check_usr_conf(usr_conf, is_eval=False, logger=logger)
    if not valid:
        logger.error(message)
        raise Exception(message)

    # Set model to training mode

    # Initialize buffers and statistics
    agent.algorithm.actor_critic.train()
    ep_infos = []
    rewbuffer = deque(maxlen=100)
    lenbuffer = deque(maxlen=100)
    cur_reward_sum = torch.zeros(agent.num_envs, dtype=torch.float, device=agent.device)
    cur_episode_length = torch.zeros(agent.num_envs, dtype=torch.float, device=agent.device)

    # Use algorithm's internal storage (same object used by learn())
    # 浣跨敤绠楁硶鍐呴儴鐨?storage锛堜笌 learn() 浣跨敤鍚屼竴涓璞★級
    storage = agent.algorithm.storage

    # Reset environment and get initial observations
    data = env.reset(usr_conf)
    if data is None:
        error_message = "reset failed, please check"
        logger.error(error_message)
        raise Exception(error_message)

    obs, critic_obs = data
    if critic_obs is None:
        critic_obs = obs
    obs = torch.clone(obs)
    critic_obs = torch.clone(critic_obs)
    logger.info(f"obs.shape:{obs.shape}, critic_obs.shape:{critic_obs.shape}")

    # Load reward keys from monitor config
    # 浠?monitor 閰嶇疆鍔犺浇 reward_keys
    reward_keys = load_reward_keys_from_monitor_config()
    logger.info(f"reward_keys list is {reward_keys}")

    return (
        storage,
        obs,
        critic_obs,
        ep_infos,
        rewbuffer,
        lenbuffer,
        cur_reward_sum,
        cur_episode_length,
        reward_keys,
        usr_conf,
    )


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    """
    Main training workflow.
    涓昏缁冨伐浣滄祦銆?    """
    agent = agents[0]
    env = envs[0]

    if getattr(agent, "is_lbc", False):
        from agent_ppo.workflow.lbc_workflow import workflow as lbc_workflow

        return lbc_workflow(
            envs, agents, logger=logger, monitor=monitor, *args, **kwargs
        )

    # Initialize training state
    (
        storage,
        obs,
        critic_obs,
        ep_infos,
        rewbuffer,
        lenbuffer,
        cur_reward_sum,
        cur_episode_length,
        reward_keys,
        usr_conf,
    ) = _initialize_training_state(env, agent, logger)

    last_obs, last_critic_obs = torch.clone(obs), torch.clone(critic_obs)
    last_report_monitor_time = 0
    episode = 0

    # Velocity curriculum: expands command ranges independently of terrain curriculum.
    # terrain difficulty spans the full [0, 1.0] band via difficulty_range in TOML,
    # with 10 curriculum rows and initial placement capped at level 0;
    # velocity stages expand independently via VelocityCurriculum.
    # 閫熷害璇剧▼锛氱嫭绔嬩簬鍦板舰璇剧▼鎵╁ぇ閫熷害鎸囦护鑼冨洿銆?    # 鍦板舰闅惧害鐢?TOML difficulty_range=[0,1.0] + 10 涓绋嬫。浣嶇嫭绔嬮檺鍒讹紝
    # 鍒濆鏀剧疆绛夌骇涓婇檺涓?0锛涢€熷害鑼冨洿鐢?VelocityCurriculum 閫愰樁鎵╁ぇ銆?
    vel_curriculum = None
    vel_runtime_updates = False
    if "velocity_curriculum" in usr_conf:
        vel_runtime_updates = bool(
            usr_conf["velocity_curriculum"].get("runtime_command_updates", False)
        )
        if vel_runtime_updates:
            vel_curriculum = VelocityCurriculum(logger, usr_conf)
            last_obs, last_critic_obs = vel_curriculum.initialize_runtime(
                env, last_obs, last_critic_obs
            )
        else:
            # Standard configs also use Isaac Lab's built-in terrain
            # curriculum; preserve their established command update path.
            vel_curriculum = _LegacyInlineVelocityCurriculum(logger, usr_conf)

    nav_controller = None
    sim2real = None
    sim2real_conf = usr_conf.get("track_sim2real", {})
    if sim2real_conf:
        sim2real = TrackSim2RealAugmenter(
            agent.num_envs,
            Config.CURRENT.num_actions,
            agent.device,
            sim2real_conf,
            logger=logger,
        )
        logger.info(
            f"[TrackSim2Real] enabled={sim2real.enabled}, "
            f"clean_updates={sim2real.clean_updates}, "
            f"ramp_updates={sim2real.ramp_updates}"
        )
    if bool(usr_conf.get("track_uwb_command", {}).get("enabled", False)):
        logger.info("[TrackUWB] inline teacher command replica enabled")

    nav_conf = usr_conf.get("navigation", {})
    if bool(nav_conf.get("enabled", False)):
        logger.warning(
            "[Navigation] Ignored navigation.enabled=true because this PPO stage "
            "uses pure-RL maze navigation. No local planner will override commands."
        )

    # Main Training Loop. The platform controls the total training duration.
    while True:
        logger.info(f"Episode {episode} start, usr_conf is {usr_conf}")
        start_time = time.time()

        # Phase 1: Data Collection
        if sim2real is not None:
            sim2real.set_update(episode)
        if bool(usr_conf.get("track_uwb_command", {}).get("enabled", False)):
            setattr(env, "_track_uwb_train_update", episode)
        last_obs, last_critic_obs, storage_stats = run_episodes_(
            env,
            agent,
            storage,
            logger,
            last_obs,
            last_critic_obs,
            episode,
            ep_infos,
            cur_reward_sum,
            cur_episode_length,
            rewbuffer,
            lenbuffer,
            usr_conf,
            nav_controller=nav_controller,
            sim2real=sim2real,
        )

        episode += 1

        # Phase 1.5: Velocity Curriculum Check (performance-based, before ep_infos.clear)
        # 闃舵1.5锛氶€熷害璇剧▼妫€鏌ワ紙鎬ц兘椹卞姩锛屽繀椤诲湪 ep_infos.clear() 涔嬪墠璋冪敤锛?
        vel_stage_changed = False
        if vel_curriculum is not None:
            last_obs, last_critic_obs, vel_stage_changed = vel_curriculum.check_and_update(
                ep_infos, usr_conf, env, last_obs, last_critic_obs, rollout_stats=storage_stats
            )
            contact_penalty = getattr(vel_curriculum, "last_contact_penalty", None)
            stuck_penalty = getattr(vel_curriculum, "last_stuck_penalty", None)
            standing_speed = getattr(vel_curriculum, "last_standing_speed", None)
            if contact_penalty is not None:
                storage_stats["vel_curriculum_contact_penalty"] = (
                    contact_penalty
                )
            if stuck_penalty is not None:
                storage_stats["vel_curriculum_stuck_penalty"] = (
                    stuck_penalty
                )
            if standing_speed is not None:
                storage_stats["vel_curriculum_standing_speed"] = (
                    standing_speed
                )
            if vel_runtime_updates:
                storage_stats["vel_curriculum_safety_available"] = float(
                    vel_curriculum.last_safety_available
                )
                storage_stats["vel_curriculum_safety_ok"] = float(
                    vel_curriculum.last_safety_ok
                )
                storage_stats["vel_curriculum_safety_age"] = float(
                    vel_curriculum.safety_age_updates
                )
        if vel_stage_changed:
            if vel_runtime_updates:
                logger.info(
                    "[VelocityCurriculum] Runtime commands and observation command "
                    "slices were updated without resetting physical episodes."
                )
            else:
                cur_reward_sum.zero_()
                cur_episode_length.zero_()
                if nav_controller is not None:
                    nav_controller.reset(agent.num_envs, agent.device)

        # Phase 2: Policy Update
        # 闃舵2锛氱瓥鐣ユ洿鏂?        # framework=True lets the framework directly call back to the business layer,
        # skipping the sample data guard.
        # framework=True 璁╂鏋跺眰鐩存帴鍥炶皟涓氬姟灞傦紝璺宠繃 sample data guard
        agent.learn(list_sample_data=None)
        # Reset buffer pointer for next data collection
        # 閲嶇疆 buffer 鎸囬拡锛屼负涓嬩竴杞暟鎹敹闆嗗仛鍑嗗
        storage.clear()
        total_cost_time = round(time.time() - start_time, 2)
        logger.info(f"Episode {episode} end, cost_time is {total_cost_time} s")

        # Phase 3: Monitoring Metrics Processing
        now = time.time()
        if now - last_report_monitor_time >= 60:
            report_monitor_data(ep_infos, reward_keys, agent, monitor, episode, storage_stats,
                                vel_stage=vel_curriculum.stage if vel_curriculum is not None else 0,
                                vel_tracking_ratio=vel_curriculum.last_tracking_ratio if vel_curriculum is not None else 0.0,
                                vel_tracking_reward=vel_curriculum.last_tracking_reward if vel_curriculum is not None else 0.0,
                                lenbuffer=lenbuffer, rewbuffer=rewbuffer)
            last_report_monitor_time = now

        ep_infos.clear()

        # Phase 4: Model Saving
        if episode == 1 or episode % agent.save_interval == 0:
            logger.info(f"Saving checkpoint at episode {episode}")
            agent.save_model(id=str(episode))

    env.close()


def _extract_metric_value(ep_info, key, device):
    """Extract and convert metric value to tensor.

    鎻愬彇鎸囨爣鍊煎苟杞崲涓?tensor銆?    """
    if key not in ep_info:
        return torch.tensor(0.0, device=device, dtype=torch.float32)
    metric = ep_info[key]
    if not isinstance(metric, torch.Tensor):
        metric = torch.tensor(metric, device=device)
    return metric.float().mean()


def _aggregate_metrics(generic_metrics):
    """Aggregate metrics by computing mean values.

    閫氳繃璁＄畻鍧囧€兼眹鎬绘寚鏍囥€?    """
    aggregated = {}
    for metric_key, values in generic_metrics.items():
        if values:
            aggregated[metric_key] = torch.stack(values).mean().item()
        else:
            aggregated[metric_key] = 0.0
    return aggregated


def _collect_episode_metrics(ep_infos, reward_keys, device):
    """Collect metrics from episode infos.

    浠?episode info 涓敹闆嗘寚鏍囥€?    """
    generic_metrics = defaultdict(list)
    for ep_info in ep_infos:
        for key in reward_keys:
            metric_value = _extract_metric_value(ep_info, key, device)
            generic_metrics[key].append(metric_value)
    return _aggregate_metrics(generic_metrics)


def report_monitor_data(ep_infos, reward_keys, agent, monitor, episode, storage_stats=None,
                        vel_stage: int = 0, vel_tracking_ratio: float = 0.0,
                        vel_tracking_reward: float = 0.0, lenbuffer=None, rewbuffer=None):
    """
    Report monitoring data to monitor system.
    涓婃姤鐩戞帶鏁版嵁鍒扮洃鎺х郴缁熴€?    """
    monitor_data = {
        "episode_cnt": episode,
        "vel_curriculum_stage": vel_stage,
        "vel_curriculum_tracking_ratio": vel_tracking_ratio,
        "vel_curriculum_tracking_reward": vel_tracking_reward,
    }

    # Merge all storage stats: reward_mean/reward_std AND physics obs_ keys.
    if storage_stats:
        monitor_data.update(storage_stats)

    # Episode health metrics: episode length and cumulative reward per episode.
    if lenbuffer:
        monitor_data["mean_episode_length"] = float(sum(lenbuffer) / len(lenbuffer))
    if rewbuffer:
        monitor_data["mean_episode_reward"] = float(sum(rewbuffer) / len(rewbuffer))

    if ep_infos:
        metrics = _collect_episode_metrics(ep_infos, reward_keys, agent.device)
        # Do not let episode-level missing keys overwrite workflow-level metrics.
        # monitor_builder exposes non-episode metrics such as vel_curriculum_* and
        # obs_*; _collect_episode_metrics returns 0 for keys absent from ep_info.
        # If blindly updated, those valid workflow/storage values become flat 0
        # on the dashboard.
        for key, value in metrics.items():
            if key not in monitor_data:
                monitor_data[key] = value
        monitor_data["episode_reward"] = sum(monitor_data.get(key, 0) for key in reward_keys)

    logger = getattr(agent, "logger", None)
    if logger is not None:
        logger.warning(
            "[MonitorDebug] reporting curriculum metrics: "
            f"episode={episode}, stage={monitor_data.get('vel_curriculum_stage')}, "
            f"tracking_ratio={monitor_data.get('vel_curriculum_tracking_ratio')}, "
            f"tracking_reward={monitor_data.get('vel_curriculum_tracking_reward')}, "
            f"has_obs_lin_vel_x_error={'obs_lin_vel_x_error' in monitor_data}, "
            f"has_obs_base_height={'obs_base_height' in monitor_data}"
        )

    monitor.put_data({os.getpid(): monitor_data})


def _process_env_step_result(data, episode, logger):
    """
    Process environment step result.
    澶勭悊鐜浜や簰缁撴灉銆?    """
    if data is None:
        error_message = "step failed, please check"
        logger.error(error_message)
        raise Exception(error_message)

    frame_no, obs, rewards, terminated, truncated, (infos, privileged_obs) = data

    if privileged_obs is not None:
        critic_obs = torch.clone(privileged_obs)
    else:
        critic_obs = torch.clone(obs)
    obs = torch.clone(obs)

    if obs is None:
        logger.error(f"episode {episode}, obs is None after processing!")
        raise Exception(f"episode {episode}, obs is None after processing!")

    dones = torch.logical_or(terminated, truncated)
    return frame_no, obs, critic_obs, rewards, dones, infos


def _move_tensors_to_device(obs, critic_obs, rewards, dones, device):
    """Move tensors to specified device.

    灏嗗紶閲忕Щ鍔ㄥ埌鎸囧畾璁惧銆?    """
    return (
        obs.to(device),
        critic_obs.to(device),
        rewards.to(device),
        dones.to(device),
    )


def _update_transition_data(
    transition,
    actions,
    values,
    actions_log_prob,
    action_mean,
    action_sigma,
    obs,
    critic_obs,
    rewards,
    dones,
    infos,
    agent,
    hidden_states=None,
    timeout_bootstrap_values=None,
):
    """
    Update transition with step data.
    浣跨敤姝ラ鏁版嵁鏇存柊 transition銆?    """
    transition.actions = actions
    transition.values = values
    transition.actions_log_prob = actions_log_prob
    transition.action_mean = action_mean
    transition.action_sigma = action_sigma
    transition.observations = obs
    transition.critic_observations = critic_obs
    transition.rewards = rewards.clone()
    transition.dones = dones
    transition.hidden_states = hidden_states

    # Bootstrapping on time outs
    # 澶勭悊 timeouts
    if "time_outs" in infos:
        bootstrap_values = (
            timeout_bootstrap_values
            if timeout_bootstrap_values is not None
            else transition.values
        )
        bootstrap_values = torch.nan_to_num(
            bootstrap_values.detach(), nan=0.0, posinf=0.0, neginf=0.0
        )
        timeout_mask = infos["time_outs"].unsqueeze(1).to(
            device=agent.device, dtype=bootstrap_values.dtype
        )
        transition.rewards += agent.algorithm.gamma * torch.squeeze(
            bootstrap_values * timeout_mask, 1
        )


def _update_episode_statistics(
    dones,
    rewards,
    infos,
    cur_reward_sum,
    cur_episode_length,
    rewbuffer,
    lenbuffer,
    ep_infos,
):
    """Update episode statistics and buffers.

    鏇存柊 episode 缁熻鍜岀紦鍐插尯銆?    """
    if "episode" in infos:
        ep_infos.append(infos["episode"])

    cur_reward_sum += rewards
    cur_episode_length += 1

    new_ids = (dones > 0).nonzero(as_tuple=False)
    rewbuffer.extend(cur_reward_sum[new_ids][:, 0].cpu().numpy().tolist())
    lenbuffer.extend(cur_episode_length[new_ids][:, 0].cpu().numpy().tolist())

    cur_reward_sum[new_ids] = 0
    cur_episode_length[new_ids] = 0


def _compute_advantages_and_returns(
    storage,
    agent,
    obs,
    critic_obs,
    logger,
    env=None,
    nav_controller=None,
    usr_conf=None,
):
    """
    Compute advantage function and returns.
    璁＄畻浼樺娍鍑芥暟鍜屽洖鎶ャ€?    """
    last_obs = obs
    last_critic_obs = critic_obs
    if nav_controller is not None and last_obs is not None:
        last_obs, last_critic_obs, _ = _apply_navigation_command(
            last_obs,
            last_critic_obs,
            env,
            nav_controller,
            logger,
            update_nav_state=False,
            update_env_command=False,
        )
    if usr_conf is not None and last_obs is not None:
        last_obs, last_critic_obs, _ = _apply_rl_phase_command(
            last_obs,
            last_critic_obs,
            env,
            usr_conf,
            logger,
            update_state=False,
            update_env_command=False,
        )

    value_obs = last_critic_obs if last_critic_obs is not None else last_obs
    last_values = agent.algorithm.actor_critic.evaluate(value_obs.detach()).detach()
    storage.compute_returns(last_values, agent.algorithm.gamma, agent.algorithm.lam)

    storage_stats = {
        "reward_mean": storage.rewards.mean().item(),
        "reward_std": storage.rewards.std().item(),
    }

    return storage_stats


def _sample_rollout_tracking_stats(storage, usr_conf, logger=None):
    """Return moving-only curriculum metrics and fixed low-speed diagnostics."""

    return sample_rollout_velocity_stats(storage, usr_conf, logger)


def _get_isaac_env(env):
    """Try to unwrap the KaiwuDRL env wrapper to the underlying Isaac Lab env.

    灏濊瘯瑙ｅ寘 KaiwuDRL 鍖呰灞傦紝鑾峰彇搴曞眰鐨?Isaac Lab 鐜瀵硅薄銆?    Returns the first object that exposes a `command_manager` attribute,
    or None if none is found.
    杩斿洖绗竴涓甫鏈?command_manager 灞炴€х殑瀵硅薄锛屾壘涓嶅埌鍒欒繑鍥?None銆?    """
    # Walk common wrapper chains recursively instead of assuming one fixed depth.
    seen_ids = set()
    pending = [env]
    while pending:
        candidate = pending.pop(0)
        if candidate is None or id(candidate) in seen_ids:
            continue
        seen_ids.add(id(candidate))
        if hasattr(candidate, "command_manager") and hasattr(candidate, "scene"):
            return candidate
        for attr_name in (
            "env",
            "_env",
            "unwrapped",
            "wrapped_env",
            "_wrapped_env",
            "venv",
            "isaac_env",
            "_isaac_env",
            "sim_env",
            "_sim_env",
            "task",
            "_task",
        ):
            pending.append(getattr(candidate, attr_name, None))
    return None


def _has_robot_state(asset) -> bool:
    data = getattr(asset, "data", None)
    return (
        data is not None
        and hasattr(data, "root_lin_vel_b")
        and hasattr(data, "root_pos_w")
        and hasattr(data, "root_ang_vel_b")
    )


def _get_robot_asset_from_env(isaac_env):
    """Best-effort robot asset lookup across common Isaac Lab scene layouts.

    濂栧姳妯″潡閫氳繃骞冲彴鍩虹被闂存帴鍙?robot asset锛岃繖閲屾棤娉曞鐢ㄩ棴婧?helper锛?    鍥犳鏀逛负閬嶅巻甯歌 scene 瀹瑰櫒甯冨眬鍋氱ǔ鍋ユ煡鎵俱€?    """
    if isaac_env is None:
        return None

    scene = getattr(isaac_env, "scene", None)
    if scene is None:
        return None

    if hasattr(scene, "__getitem__"):
        scene_keys = []
        keys_fn = getattr(scene, "keys", None)
        if callable(keys_fn):
            try:
                scene_keys = list(keys_fn())
            except Exception:
                scene_keys = []
        for key in ("robot", "Robot", "go2", "Go2", "unitree_go2", "UnitreeGo2", *scene_keys):
            try:
                asset = scene[key]
            except Exception:
                asset = None
            if _has_robot_state(asset):
                return asset

    for container_name in (
        "articulations",
        "_articulations",
        "rigid_objects",
        "_rigid_objects",
        "entities",
        "_entities",
    ):
        container = getattr(scene, container_name, None)
        if container is None:
            continue

        if hasattr(container, "get"):
            for key in ("robot", "Robot", "go2", "Go2", "unitree_go2", "UnitreeGo2"):
                asset = container.get(key)
                if _has_robot_state(asset):
                    return asset

        values = getattr(container, "values", None)
        if callable(values):
            for asset in values():
                if _has_robot_state(asset):
                    return asset

    for attr_name in ("robot", "_robot"):
        asset = getattr(isaac_env, attr_name, None)
        if _has_robot_state(asset):
            return asset

    return None


def _sample_physics_stats_from_critic_obs(critic_obs):
    """Fallback physics metrics from critic observation layout.

    critic_obs layout is:
      [0:3] base_lin_vel, [3:6] base_ang_vel, [9:12] velocity command.

    This path does not provide base height because height is not part of the
    documented critic observation.  It still keeps velocity and attitude panels
    alive when the wrapped Isaac env cannot be reached from the workflow.
    """
    if critic_obs is None or not hasattr(critic_obs, "shape") or critic_obs.shape[-1] < 12:
        return {}

    actual_vx = critic_obs[:, 0]
    actual_vy = critic_obs[:, 1]
    actual_yaw = critic_obs[:, 5]
    cmd_vx = critic_obs[:, 9]
    cmd_vy = critic_obs[:, 10]
    cmd_yaw = critic_obs[:, 11]

    return {
        "obs_cmd_vel_x": cmd_vx.mean().item(),
        "obs_cmd_vel_y": cmd_vy.mean().item(),
        "obs_cmd_yaw": cmd_yaw.mean().item(),
        "obs_lin_vel_x_error": torch.abs(actual_vx - cmd_vx).mean().item(),
        "obs_lin_vel_y_error": torch.abs(actual_vy - cmd_vy).mean().item(),
        "obs_yaw_error": torch.abs(actual_yaw - cmd_yaw).mean().item(),
        "obs_actual_vel_x": actual_vx.mean().item(),
        "obs_actual_vel_y": actual_vy.mean().item(),
        "obs_actual_yaw": actual_yaw.mean().item(),
        "obs_ang_vel_xy": torch.norm(critic_obs[:, 3:5], dim=1).mean().item(),
    }


def _sample_physics_stats(env, logger=None, critic_obs=None):
    """Take a point-in-time snapshot of key physical quantities across all envs.

    鍦ㄦ墍鏈夊苟琛岀幆澧冧笂瀵瑰叧閿墿鐞嗛噺鍋氫竴娆″揩鐓э紙鍧囧€硷級銆?    杩欎簺鎸囨爣涓?reward 鏉冮噸鏃犲叧锛屾槸鍒ゆ柇绛栫暐鐪熷疄鏀舵暃鎯呭喌鐨勭涓€鎵嬩緷鎹細
      obs_lin_vel_x_error 鈥?鍓嶅悜閫熷害杩借釜璇樊 |cmd_vx - actual_vx| (m/s)
      obs_lin_vel_y_error 鈥?渚у悜閫熷害杩借釜璇樊 |cmd_vy - actual_vy| (m/s)
      obs_actual_vel_x    鈥?鏈轰綋鍓嶅悜瀹為檯閫熷害鍧囧€?(m/s)
      obs_base_height     鈥?鏈鸿韩楂樺害鍧囧€?(m)锛岀洰鏍?0.38 m
      obs_ang_vel_xy      鈥?pitch/roll 瑙掗€熷害骞呭€煎潎鍊?(rad/s)

    Falls back to critic_obs for metrics that are available there if the
    underlying Isaac Lab env is not accessible.
    濡傛灉璁块棶涓嶅埌搴曞眰 Isaac Lab 鐜锛屽垯浠?critic_obs 涓厹搴曡绠楀彲鐢ㄦ寚鏍囥€?    """
    try:
        isaac_env = _get_isaac_env(env)
        if isaac_env is None:
            if logger is not None and not getattr(env, "_physics_stats_error_logged", False):
                env._physics_stats_error_logged = True
                logger.warning(
                    "[PhysicsStats] Failed to unwrap Isaac Lab env; "
                    "falling back to critic_obs for partial physics metrics."
                )
            return _sample_physics_stats_from_critic_obs(critic_obs)

        cmd = isaac_env.command_manager.get_command("base_velocity")  # (N, 3)
        asset = _get_robot_asset_from_env(isaac_env)
        if asset is None:
            if logger is not None and not getattr(env, "_physics_stats_error_logged", False):
                env._physics_stats_error_logged = True
                logger.warning(
                    "[PhysicsStats] Failed to locate robot asset in scene; "
                    "falling back to critic_obs for partial physics metrics."
                )
            return _sample_physics_stats_from_critic_obs(critic_obs)

        actual_vx = asset.data.root_lin_vel_b[:, 0]
        actual_vy = asset.data.root_lin_vel_b[:, 1]
        actual_yaw = asset.data.root_ang_vel_b[:, 2]
        cmd_vx    = cmd[:, 0]
        cmd_vy    = cmd[:, 1]
        cmd_yaw   = cmd[:, 2]

        stats = {
            "obs_cmd_vel_x":       cmd_vx.mean().item(),
            "obs_cmd_vel_y":       cmd_vy.mean().item(),
            "obs_cmd_yaw":         cmd_yaw.mean().item(),
            "obs_lin_vel_x_error": torch.abs(actual_vx - cmd_vx).mean().item(),
            "obs_lin_vel_y_error": torch.abs(actual_vy - cmd_vy).mean().item(),
            "obs_yaw_error":       torch.abs(actual_yaw - cmd_yaw).mean().item(),
            "obs_actual_vel_x":    actual_vx.mean().item(),
            "obs_actual_vel_y":    actual_vy.mean().item(),
            "obs_actual_yaw":      actual_yaw.mean().item(),
            "obs_base_height":     asset.data.root_pos_w[:, 2].mean().item(),
            "obs_ang_vel_xy":      torch.norm(
                asset.data.root_ang_vel_b[:, :2], dim=1).mean().item(),
        }
        return stats
    except Exception as exc:
        if logger is not None and not getattr(env, "_physics_stats_error_logged", False):
            env._physics_stats_error_logged = True
            logger.warning(
                f"[PhysicsStats] Failed to sample physics metrics from Isaac env: {exc}; "
                "falling back to critic_obs for partial physics metrics."
            )
        return _sample_physics_stats_from_critic_obs(critic_obs)


def _set_env_base_velocity_command(env, command, logger=None):
    """Best-effort override of Isaac Lab's sampled base_velocity command."""
    isaac_env = _get_isaac_env(env)
    if isaac_env is None or not hasattr(isaac_env, "command_manager"):
        if logger is not None and not getattr(env, "_nav_command_error_logged", False):
            env._nav_command_error_logged = True
            logger.warning("[Navigation] Cannot unwrap Isaac env; only observation command will be overridden.")
        return False

    try:
        current_command = isaac_env.command_manager.get_command("base_velocity")
        if current_command.shape != command.shape:
            if logger is not None and not getattr(env, "_nav_command_error_logged", False):
                env._nav_command_error_logged = True
                logger.warning(
                    "[Navigation] base_velocity command shape mismatch: "
                    f"env={tuple(current_command.shape)}, nav={tuple(command.shape)}."
                )
            return False
        current_command.copy_(command.to(device=current_command.device, dtype=current_command.dtype))
        return True
    except Exception as exc:
        if logger is not None and not getattr(env, "_nav_command_error_logged", False):
            env._nav_command_error_logged = True
            logger.warning(f"[Navigation] Failed to override base_velocity command: {exc}")
        return False


def _track_uwb_smooth_curriculum(config, update, prefix, default_start, default_ramp, default_max):
    fixed_value = config.get(f"fixed_{prefix}")
    if fixed_value is not None:
        return max(0.0, min(float(fixed_value), 1.0))
    # UWB command 课程算法：smoothstep ramp，y = x*x*(3-2*x)。
    # 比线性 ramp 更柔，开始和结束斜率为 0，用于 blend/noise 两条独立课程。
    start = max(0, int(config.get(f"{prefix}_start_update", default_start)))
    ramp = max(1, int(config.get(f"{prefix}_ramp_updates", default_ramp)))
    max_value = max(0.0, min(float(config.get(f"max_{prefix}", default_max)), 1.0))
    if update < start:
        return 0.0
    progress = max(0.0, min((update - start + 1) / float(ramp), 1.0))
    smooth = progress * progress * (3.0 - 2.0 * progress)
    return max_value * smooth


def _track_uwb_range(value, default):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        value = default
    low = float(value[0])
    high = float(value[1])
    if high < low:
        low, high = high, low
    return low, high


def _get_track_uwb_command_state(env, num_envs, device, dtype, config):
    """Keep UWB state in this existing workflow without changing interfaces."""
    state = getattr(env, "_track_uwb_command_state", None)
    if (
        state is None
        or state["goal"].shape[0] != num_envs
        or state["goal"].device != device
        or state["goal"].dtype != dtype
        or "fixed_anchor" not in state
    ):
        slew = config.get("cmd_slew_rate", [0.45, 0.30, 1.20])
        if not isinstance(slew, (list, tuple)) or len(slew) != 3:
            slew = [0.45, 0.30, 1.20]
        # 私有状态挂在 env 上，不改 workflow/run_episodes_ 接口。
        # goal 是低频 UWB 包缓存；command 是上一帧输出；update_left/dropout_left 是倒计时。
        state = {
            "goal": torch.zeros(num_envs, 3, device=device, dtype=dtype),
            "command": torch.zeros(num_envs, 3, device=device, dtype=dtype),
            "update_left": torch.zeros(num_envs, device=device, dtype=torch.long),
            "dropout_left": torch.zeros(num_envs, device=device, dtype=torch.long),
            "valid": torch.zeros(num_envs, device=device, dtype=torch.bool),
            "fixed_anchor": torch.zeros(num_envs, device=device, dtype=torch.bool),
            "max_delta": torch.as_tensor(slew, device=device, dtype=dtype)
            * max(float(config.get("control_dt", 0.020)), 1.0e-4),
        }
        setattr(env, "_track_uwb_command_state", state)
    return state


def _reset_track_uwb_command_state(env, dones):
    state = getattr(env, "_track_uwb_command_state", None)
    if state is None or dones is None:
        return
    done_mask = dones.bool().view(-1)
    if done_mask.numel() != state["command"].shape[0] or not done_mask.any():
        return
    state["goal"][done_mask] = 0.0
    state["command"][done_mask] = 0.0
    state["update_left"][done_mask] = 0
    state["dropout_left"][done_mask] = 0
    state["valid"][done_mask] = False
    state["fixed_anchor"][done_mask] = False


def _apply_track_uwb_command(obs, critic_obs, env, usr_conf, logger=None, update_state=True, update_env_command=True):
    """Progressively mix noisy UWB-like commands into the Track PPO teacher."""
    config = usr_conf.get("track_uwb_command", {})
    if not bool(config.get("enabled", False)):
        return obs, critic_obs, {}
    if obs.ndim != 2 or obs.shape[-1] < 304:
        if logger is not None and not getattr(env, "_track_uwb_obs_error_logged", False):
            env._track_uwb_obs_error_logged = True
            logger.warning("[TrackUWB] Track goal obs[301:304] unavailable; command override skipped.")
        return obs, critic_obs, {}

    state = _get_track_uwb_command_state(env, obs.shape[0], obs.device, obs.dtype, config)
    command = state["command"]
    train_update = max(0, int(getattr(env, "_track_uwb_train_update", 0)))
    # blend 控制“anchor command”和“UWB-like command”的混合比例；noise_strength 控制随机扰动强度。
    # 二者分开是为了能早加噪声、晚一点再让 UWB command 影响 gait anchor。
    blend = _track_uwb_smooth_curriculum(config, train_update, "blend", 80, 900, 0.65)
    noise_strength = _track_uwb_smooth_curriculum(config, train_update, "noise", 0, 1000, 1.0)
    held = torch.ones(obs.shape[0], device=obs.device, dtype=torch.bool)
    dropout = torch.zeros(obs.shape[0], device=obs.device, dtype=torch.bool)
    fixed_anchor = state["fixed_anchor"]
    beta = torch.atan2(state["goal"][:, 1], state["goal"][:, 0])
    turn_angle = max(0.1, float(config.get("turn_in_place_angle", 1.25)))

    if update_state:
        interval = config.get("update_interval_steps", [4, 18])
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            interval = [4, 18]
        interval_low = max(1, int(interval[0]))
        interval_high = max(interval_low, int(interval[1]))
        # 低频 UWB 包算法：update_left<=0 的 env 才读取 obs[301:304] 作为新 goal，
        # 然后 randint([low, high]) 采下一次更新间隔；其他 env 继续持有旧 goal。
        fresh = state["update_left"] <= 0
        if fresh.any():
            state["goal"][fresh] = obs[fresh, 301:304]
            state["update_left"][fresh] = torch.randint(
                interval_low, interval_high + 1, (int(fresh.sum().item()),), device=obs.device
            ) - 1
            fixed_probability = max(
                0.0,
                min(float(config.get("fixed_anchor_probability", 0.0)), 1.0),
            )
            state["fixed_anchor"][fresh] = (
                torch.rand(int(fresh.sum().item()), device=obs.device)
                < fixed_probability
            )
        held = ~fresh
        if held.any():
            state["update_left"][held] = torch.clamp(state["update_left"][held] - 1, min=0)

        goal = state["goal"]
        beta = torch.atan2(goal[:, 1], goal[:, 0])
        distance = torch.clamp(goal[:, 2] * 20.0, min=0.0)
        if noise_strength > 0.0:
            # UWB goal 每帧噪声：方位角加性高斯；距离同时有比例噪声和米级加性噪声。
            beta = beta + torch.randn_like(beta) * (float(config.get("goal_bearing_noise_rad", 0.16)) * noise_strength)
            distance = distance * (1.0 + torch.randn_like(distance) * (float(config.get("goal_distance_scale_noise", 0.12)) * noise_strength))
            distance = torch.clamp(
                distance + torch.randn_like(distance) * (float(config.get("goal_distance_noise_m", 0.20)) * noise_strength),
                min=0.0,
            )

        stop_distance = max(0.0, float(config.get("stop_distance", 0.20)))
        slow_distance = max(stop_distance + 1.0e-3, float(config.get("slow_distance", 1.05)))
        max_vx = max(0.0, float(config.get("max_vx", 0.65)))
        max_vy = max(0.0, float(config.get("max_vy", 0.0)))
        max_wz = max(0.0, float(config.get("max_wz", 0.55)))
        yaw_kp = max(0.0, float(config.get("yaw_kp", 0.65)))
        turn_vx_scale = max(0.0, min(float(config.get("turn_vx_scale", 0.30)), 1.0))

        # UWB-like 控制律：用 noisy beta/distance 生成理论 vx/wz，但不完全照真机硬停。
        # distance_scale 在 stop_distance 到 slow_distance 间线性从 0 到 1。
        uwb_command = torch.zeros_like(command)
        distance_scale = torch.clamp((distance - stop_distance) / (slow_distance - stop_distance), 0.0, 1.0)
        uwb_command[:, 0] = max_vx * distance_scale * torch.clamp(torch.cos(beta), min=0.0)
        turning = beta.abs() >= turn_angle
        uwb_command[:, 0] = torch.where(turning, uwb_command[:, 0] * turn_vx_scale, uwb_command[:, 0])
        uwb_command[:, 1] = torch.clamp(max_vy * torch.sin(beta), -max_vy, max_vy)
        uwb_command[:, 2] = torch.clamp(yaw_kp * beta, -max_wz, max_wz)
        uwb_command[distance <= stop_distance] = 0.0

        # anchor command 是原训练命令/速度锚点。最终 target = anchor*(1-blend) + uwb*blend。
        # 这让老师保持 reward-driven，不会 100% 依赖可能错误的 UWB。
        anchor = obs[:, 6:9].detach().clone()
        vx_low, vx_high = _track_uwb_range(config.get("anchor_vx_range"), [0.35, 0.55])
        wz_low, wz_high = _track_uwb_range(config.get("anchor_wz_range"), [-0.45, 0.45])
        anchor[:, 0] = torch.clamp(anchor[:, 0], vx_low, vx_high)
        anchor[:, 1] = 0.0
        anchor[:, 2] = torch.clamp(anchor[:, 2], wz_low, wz_high)

        target = anchor * (1.0 - blend) + uwb_command * blend
        # Keep the fixed evaluation command inside the training distribution.
        # The choice persists for one low-rate UWB packet interval so the
        # policy sees a coherent command block instead of per-frame flicker.
        fixed_command = config.get("fixed_anchor_command", [0.55, 0.0, 0.0])
        if not isinstance(fixed_command, (list, tuple)) or len(fixed_command) != 3:
            fixed_command = [0.55, 0.0, 0.0]
        fixed_command = torch.as_tensor(
            fixed_command, device=obs.device, dtype=obs.dtype
        ).unsqueeze(0)
        target = torch.where(
            state["fixed_anchor"].unsqueeze(1), fixed_command, target
        )
        # command dropout：事件触发后持续多帧保持上一条 command，模拟 UWB/上层命令卡住。
        dropout_probability = min(float(config.get("command_dropout_probability", 0.035)) * noise_strength, 0.50)
        if dropout_probability > 0.0:
            dropout_steps = config.get("command_dropout_steps", [1, 5])
            if not isinstance(dropout_steps, (list, tuple)) or len(dropout_steps) != 2:
                dropout_steps = [1, 5]
            drop_low = max(1, int(dropout_steps[0]))
            drop_high = max(drop_low, int(dropout_steps[1]))
            start_dropout = (torch.rand(obs.shape[0], device=obs.device) < dropout_probability) & state["valid"]
            if start_dropout.any():
                state["dropout_left"][start_dropout] = torch.randint(
                    drop_low, drop_high + 1, (int(start_dropout.sum().item()),), device=obs.device
                )
            dropout = (state["dropout_left"] > 0) & state["valid"]
            state["dropout_left"].copy_(torch.clamp(state["dropout_left"] - 1, min=0))
            target = torch.where(dropout.unsqueeze(1), command, target)

        command_noise = config.get("command_noise_std", [0.08, 0.0, 0.10])
        if not isinstance(command_noise, (list, tuple)) or len(command_noise) != 3:
            command_noise = [0.08, 0.0, 0.10]
        # 最终命令再加一层高斯白噪声，std 分别对应 vx/vy/wz。
        noise = torch.as_tensor(command_noise, device=obs.device, dtype=obs.dtype) * noise_strength
        if float(noise.max().item()) > 0.0:
            target = target + torch.randn_like(target) * noise
        target[:, 0] = torch.clamp(target[:, 0], 0.0, max(max_vx, vx_high))
        target[:, 1] = torch.clamp(target[:, 1], -max(max_vy, 1.0e-6), max(max_vy, 1.0e-6))
        target[:, 2] = torch.clamp(target[:, 2], min(wz_low, -max_wz), max(wz_high, max_wz))

        # 初期 blend 很小的时候直接用 target，避免 command 从 0 慢慢爬影响基础步态。
        # 进入 UWB 混合后用 slew rate 限制每帧变化，模拟上层命令平滑/延迟。
        if blend <= float(config.get("direct_anchor_until_blend", 0.05)):
            command.copy_(target)
        else:
            command.add_(torch.clamp(target - command, -state["max_delta"], state["max_delta"]))
        state["valid"].fill_(True)

    patched_obs = obs.clone()
    patched_obs[:, 6:9] = command
    patched_critic_obs = critic_obs
    if critic_obs is not None and critic_obs.shape[-1] >= 12:
        patched_critic_obs = critic_obs.clone()
        patched_critic_obs[:, 9:12] = command.to(device=critic_obs.device, dtype=critic_obs.dtype)
    if update_env_command:
        _set_env_base_velocity_command(env, command, logger)
    return patched_obs, patched_critic_obs, {
        "track_uwb_blend": command.new_tensor(blend),
        "track_uwb_noise_strength": command.new_tensor(noise_strength),
        "track_uwb_cmd_vx": command[:, 0].detach(),
        "track_uwb_cmd_abs_wz": command[:, 2].abs().detach(),
        "track_uwb_low_vx_ratio": (command[:, 0].abs() < 0.15).float().detach(),
        "track_uwb_turn_ratio": (beta.abs() >= turn_angle).float().detach(),
        "track_uwb_hold_ratio": held.float().detach(),
        "track_uwb_dropout_ratio": dropout.float().detach(),
        "track_uwb_fixed_anchor_ratio": fixed_anchor.float().detach(),
    }

def _apply_navigation_command(
    obs,
    critic_obs,
    env,
    nav_controller,
    logger=None,
    update_nav_state=True,
    update_env_command=True,
):
    """Patch policy/critic observations and env command with navigation output."""
    if nav_controller is None:
        return obs, critic_obs, {}

    command, nav_stats = nav_controller.compute(obs, update_state=update_nav_state)
    command = command.to(device=obs.device, dtype=obs.dtype)

    obs = obs.clone()
    if obs.shape[-1] >= 9:
        obs[:, 6:9] = command

    if critic_obs is not None:
        critic_obs = critic_obs.clone()
        if critic_obs.shape[-1] >= 12:
            critic_obs[:, 9:12] = command.to(device=critic_obs.device, dtype=critic_obs.dtype)

    if update_env_command:
        _set_env_base_velocity_command(env, command, logger)
    return obs, critic_obs, nav_stats


def _compute_timeout_bootstrap_values(
    obs,
    critic_obs,
    env,
    nav_controller,
    agent,
    infos,
    logger=None,
    usr_conf=None,
):
    """Evaluate V(s_{t+1}) for timeout bootstrapping using rollout-consistent obs."""
    if "time_outs" not in infos:
        return None

    timeouts = infos["time_outs"]
    if not torch.is_tensor(timeouts):
        timeouts = torch.as_tensor(timeouts, device=agent.device)
    else:
        timeouts = timeouts.to(agent.device)
    if not timeouts.bool().any():
        return None

    value_obs = obs
    value_critic_obs = critic_obs
    if nav_controller is not None:
        value_obs, value_critic_obs, _ = _apply_navigation_command(
            obs,
            critic_obs,
            env,
            nav_controller,
            logger,
            update_nav_state=False,
            update_env_command=False,
        )
    if usr_conf is not None:
        value_obs, value_critic_obs, _ = _apply_rl_phase_command(
            value_obs,
            value_critic_obs,
            env,
            usr_conf,
            logger,
            update_state=False,
            update_env_command=False,
        )
    if usr_conf is not None:
        value_obs, value_critic_obs, _ = _apply_track_uwb_command(
            value_obs, value_critic_obs, env, usr_conf, logger,
            update_state=False, update_env_command=False,
        )

    value_input = value_critic_obs if value_critic_obs is not None else value_obs
    return agent.algorithm.actor_critic.evaluate(value_input.detach()).detach()


def _aggregate_navigation_stats(nav_metric_values):
    aggregated = {}
    for key, values in nav_metric_values.items():
        if values:
            aggregated[key] = torch.stack(values).mean().item()
    return aggregated


def _range_midpoint(value, default):
    try:
        if value is not None and len(value) == 2:
            return 0.5 * (float(value[0]) + float(value[1]))
    except Exception:
        pass
    return float(default)


def _estimate_maze_phase_from_obs(obs, usr_conf):
    """Distance-based maze phases are disabled.

    Wall rewards use height-scan geometry directly, so a fixed goal-distance
    threshold cannot change wall behavior elsewhere on the track.
    """
    return None


def _phase_command_midpoint(maze_phase, usr_conf, dtype):
    rl_nav_conf = usr_conf.get("rl_navigation", {})
    pre_vx = _range_midpoint(rl_nav_conf.get("pre_maze_lin_vel_x", [0.35, 0.55]), 0.45)
    maze_vx = _range_midpoint(rl_nav_conf.get("maze_lin_vel_x", [0.35, 0.55]), 0.45)
    yaw = _range_midpoint(rl_nav_conf.get("phase_ang_vel_yaw", [-0.5, 0.5]), 0.0)
    command = torch.zeros(maze_phase.shape[0], 3, device=maze_phase.device, dtype=dtype)
    command[:, 0] = torch.where(
        maze_phase,
        torch.full_like(command[:, 0], maze_vx),
        torch.full_like(command[:, 0], pre_vx),
    )
    command[:, 2] = yaw
    return command


def _get_phase_command_state(env, num_envs, device, dtype):
    state = getattr(env, "_rl_phase_command_state", None)
    if (
        state is None
        or state["command"].shape[0] != num_envs
        or state["command"].device != device
        or state["command"].dtype != dtype
    ):
        state = {
            "command": torch.zeros(num_envs, 3, device=device, dtype=dtype),
            "timer": torch.zeros(num_envs, dtype=torch.long, device=device),
            "maze_phase": torch.zeros(num_envs, dtype=torch.bool, device=device),
        }
        setattr(env, "_rl_phase_command_state", state)
    return state


def _reset_phase_command_state(env, dones):
    state = getattr(env, "_rl_phase_command_state", None)
    if state is None or dones is None:
        return
    done_mask = dones.bool().view(-1)
    if done_mask.any() and state["timer"].shape[0] == done_mask.shape[0]:
        state["timer"][done_mask] = 0
        state["command"][done_mask] = 0.0
        state["maze_phase"][done_mask] = False


def _apply_rl_phase_command(
    obs,
    critic_obs,
    env,
    usr_conf,
    logger=None,
    update_state=True,
    update_env_command=True,
):
    rl_nav_conf = usr_conf.get("rl_navigation", {})
    if not bool(rl_nav_conf.get("phase_command_enabled", False)):
        return obs, critic_obs, {}

    maze_phase = _estimate_maze_phase_from_obs(obs, usr_conf)
    if maze_phase is None:
        return obs, critic_obs, {}

    state = _get_phase_command_state(env, obs.shape[0], obs.device, obs.dtype)
    resample_steps = max(int(rl_nav_conf.get("phase_command_resample_steps", 96)), 1)
    command = state["command"]

    if update_state:
        timer = torch.clamp(state["timer"] - 1, min=0)
        phase_changed = maze_phase != state["maze_phase"]
        needs_sample = (timer <= 0) | phase_changed | (command[:, 0] <= 0.0)
        if needs_sample.any():
            pre_range = rl_nav_conf.get("pre_maze_lin_vel_x", [0.35, 0.55])
            maze_range = rl_nav_conf.get("maze_lin_vel_x", [0.35, 0.55])
            yaw_range = rl_nav_conf.get("phase_ang_vel_yaw", [-0.5, 0.5])
            pre_low, pre_high = float(pre_range[0]), float(pre_range[1])
            maze_low, maze_high = float(maze_range[0]), float(maze_range[1])
            yaw_low, yaw_high = float(yaw_range[0]), float(yaw_range[1])
            sampled = torch.zeros_like(command)
            rand = torch.rand(command.shape[0], device=command.device, dtype=command.dtype)
            yaw_rand = torch.rand(command.shape[0], device=command.device, dtype=command.dtype)
            sampled[:, 0] = torch.where(
                maze_phase,
                maze_low + rand * (maze_high - maze_low),
                pre_low + rand * (pre_high - pre_low),
            )
            sampled[:, 2] = yaw_low + yaw_rand * (yaw_high - yaw_low)
            command[needs_sample] = sampled[needs_sample]
            timer[needs_sample] = resample_steps
        state["timer"] = timer
        state["maze_phase"] = maze_phase
    else:
        command = command.clone()
        phase_changed = maze_phase != state["maze_phase"]
        invalid = command[:, 0] <= 0.0
        fallback = _phase_command_midpoint(maze_phase, usr_conf, obs.dtype)
        command[phase_changed | invalid] = fallback[phase_changed | invalid]

    obs = obs.clone()
    if obs.shape[-1] >= 9:
        obs[:, 6:9] = command

    if critic_obs is not None:
        critic_obs = critic_obs.clone()
        if critic_obs.shape[-1] >= 12:
            critic_obs[:, 9:12] = command

    if update_env_command:
        _set_env_base_velocity_command(env, command, logger)

    return obs, critic_obs, {
        "rl_phase_command_vx": command[:, 0].detach(),
        "rl_phase_maze_ratio": maze_phase.float().detach(),
    }


def run_episodes_(
    env,
    agent,
    storage,
    logger,
    last_obs,
    last_critic_obs,
    episode,
    ep_infos,
    cur_reward_sum,
    cur_episode_length,
    rewbuffer,
    lenbuffer,
    usr_conf,
    nav_controller=None,
    sim2real=None,
):
    """
    Run episodes to collect trajectory data.
    杩愯 episodes 鏀堕泦杞ㄨ抗鏁版嵁銆?
    Returns:
        tuple: (last_obs, last_critic_obs, storage_stats)
        杩斿洖鍊硷細(last_obs, last_critic_obs, storage_stats)
    """
    transition = RolloutStorage.Transition()
    obs, critic_obs = last_obs, last_critic_obs
    nav_metric_values = defaultdict(list)

    # TODO: for hierarchical training, handle the mismatch between env action and
    # PPO storage action on your own.
    # TODO锛氬闇€鍒嗗眰璁粌锛岃嚜琛屽鐞?env action 涓?PPO storage action 涓嶄竴鑷寸殑闂銆?
    # Policy execution loop
    # 绛栫暐鎵ц寰幆
    with torch.inference_mode():
        for i in range(agent.num_steps_per_env):
            policy_obs, policy_critic_obs, nav_stats = _apply_navigation_command(
                obs, critic_obs, env, nav_controller, logger
            )
            policy_obs, policy_critic_obs, phase_stats = _apply_rl_phase_command(
                policy_obs,
                policy_critic_obs,
                env,
                usr_conf,
                logger,
            )
            for key, value in nav_stats.items():
                nav_metric_values[key].append(value.float().mean())
            for key, value in phase_stats.items():
                nav_metric_values[key].append(value.float().mean())
            if sim2real is not None:
                policy_obs, sim2real_obs_stats = sim2real.apply_observation(policy_obs)
                for key, value in sim2real_obs_stats.items():
                    nav_metric_values[key].append(value.float().mean())

            policy_obs, policy_critic_obs, track_uwb_stats = _apply_track_uwb_command(
                policy_obs, policy_critic_obs, env, usr_conf, logger
            )
            for key, value in track_uwb_stats.items():
                nav_metric_values[key].append(value.float().mean())

            # Predict actions
            # 棰勬祴鍔ㄤ綔
            predict_data = (policy_obs, policy_critic_obs)
            predict_result = agent.predict(predict_data)

            (
                actions,
                values,
                actions_log_prob,
                action_mean,
                action_sigma,
                detach_obs,
                detach_critic_obs,
                hidden_states,
            ) = predict_result
            joint_actions = actions

            # Clip joint actions for env
            # 瑁佸壀鍏宠妭鍔ㄤ綔
            command_actions = torch.clip(joint_actions, -6.0, 6.0).to(agent.device)
            if sim2real is not None:
                command_actions, sim2real_action_stats = sim2real.apply_action(command_actions)
                for key, value in sim2real_action_stats.items():
                    nav_metric_values[key].append(value.float().mean())
            if i == 0:
                logger.info(f"clipped_action:{command_actions}")

            # Environment interaction
            # 鐜浜や簰
            data = env.step(command_actions)
            frame_no, obs, critic_obs, rewards, dones, infos = _process_env_step_result(data, episode, logger)

            # Move tensors to device
            # 灏嗗紶閲忕Щ鍔ㄥ埌璁惧
            obs, critic_obs, rewards, dones = _move_tensors_to_device(obs, critic_obs, rewards, dones, agent.device)
            timeout_bootstrap_values = _compute_timeout_bootstrap_values(
                obs,
                critic_obs,
                env,
                nav_controller,
                agent,
                infos,
                logger,
                usr_conf=usr_conf,
            )
            if nav_controller is not None:
                nav_controller.reset(dones=dones)
            _reset_phase_command_state(env, dones)
            if sim2real is not None:
                sim2real.reset(dones)
            _reset_track_uwb_command_state(env, dones)

            # Update episode statistics (always, regardless of decimation)
            _update_episode_statistics(
                dones,
                rewards,
                infos,
                cur_reward_sum,
                cur_episode_length,
                rewbuffer,
                lenbuffer,
                ep_infos,
            )

            # Write transition to storage every step (flat PPO)
            _update_transition_data(
                transition,
                actions,
                values,
                actions_log_prob,
                action_mean,
                action_sigma,
                detach_obs,
                detach_critic_obs,
                rewards,
                dones,
                infos,
                agent,
                hidden_states,
                timeout_bootstrap_values=timeout_bootstrap_values,
            )
            storage.add_transitions(transition)
            transition.clear()
            if hasattr(agent.algorithm.actor_critic, "reset"):
                agent.algorithm.actor_critic.reset(dones)

        # Compute advantages and returns
        storage_stats = _compute_advantages_and_returns(
            storage,
            agent,
            obs,
            critic_obs,
            logger,
            env=env,
            nav_controller=nav_controller,
            usr_conf=usr_conf,
        )
        storage_stats.update(_sample_rollout_tracking_stats(storage, usr_conf, logger))
        storage_stats.update(_aggregate_navigation_stats(nav_metric_values))
        last_obs = torch.clone(obs)

    # Note: batch generation now handled by AlgorithmPPO.learn()
    # Storage will be cleared after learning
    # 娉細batch 鐢熸垚宸茬敱 AlgorithmPPO.learn() 澶勭悊锛?    # storage 灏嗗湪璁粌瀹屾垚鍚庤娓呯┖銆?
    # Append a physics snapshot (averaged across all envs).
    # Wrapped in try/except inside _sample_physics_stats, so always safe.
    storage_stats.update(_sample_physics_stats(env, logger, critic_obs=critic_obs))

    return last_obs, critic_obs, storage_stats
