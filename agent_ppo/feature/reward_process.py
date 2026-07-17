#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

RewardProcess — custom reward processor.
RewardProcess — 自定义奖励处理器。

Ships one example reward:
    _reward_termination — penalise real failures (terminated ∧ ¬time_out)
预置一个示例 reward：
    _reward_termination — 惩罚真正的失败（terminated ∧ ¬time_out）

Other generic locomotion rewards (track_lin_vel_xy / joint_acc / action_rate, etc.)
are inherited from RewardProcessBase (see tools/base_env/base_reward.py).
Activate them in the TOML; no need to re-implement here.
其余通用 locomotion reward（track_lin_vel_xy / joint_acc / action_rate 等）
继承自 RewardProcessBase（见 tools/base_env/base_reward.py），
在 TOML 中激活即可，无需在此重复实现。
"""

import torch

from agent_ppo.feature.track_features import _obstacle_features
from tools.base_env.base_reward import RewardProcessBase


class RewardProcess(RewardProcessBase):
    def _robot(self):
        try:
            return self.env.scene["robot"]
        except Exception:
            return self._get_robot_asset()

    def _goal_geometry(self):
        robot = self._robot()
        goal = getattr(self.env, "goal_positions", None)
        if goal is None:
            zeros = torch.zeros(self.env.num_envs, device=self.env.device)
            return torch.zeros(self.env.num_envs, 2, device=self.env.device), zeros, torch.zeros(
                self.env.num_envs, 2, device=self.env.device
            )
        delta_w = goal[:, :2] - robot.data.root_pos_w[:, :2]
        quat = robot.data.root_quat_w
        qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        yaw = torch.atan2(
            2.0 * (qw * qz + qx * qy),
            1.0 - 2.0 * (qy * qy + qz * qz),
        )
        cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
        local_x = cos_yaw * delta_w[:, 0] + sin_yaw * delta_w[:, 1]
        local_y = -sin_yaw * delta_w[:, 0] + cos_yaw * delta_w[:, 1]
        local = torch.stack((local_x, local_y), dim=1)
        distance = torch.linalg.norm(local, dim=1)
        direction = local / torch.clamp(distance, min=1.0e-6).unsqueeze(1)
        return local, distance, direction

    def _done_mask(self):
        try:
            return self.env.termination_manager.terminated | self.env.termination_manager.time_outs
        except Exception:
            return torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)

    def _reward_termination(self):
        """Penalise real failures (terminated ∧ ¬time_out).
        惩罚真正的失败（terminated ∧ ¬time_out）。
        """
        term_mgr = self.env.termination_manager
        failure = term_mgr.terminated & ~term_mgr.time_outs
        try:
            if "goal_reached" in term_mgr.active_terms:
                failure = failure & ~term_mgr.get_term("goal_reached")
        except Exception:
            pass
        return failure.float()

    def _step_dt(self):
        return max(float(getattr(self.env, "step_dt", 0.02)), 1.0e-6)

    def _obstacles(self):
        """Compute the scan summary at most once per simulator step."""
        step = int(getattr(self.env, "common_step_counter", -1))
        if getattr(self.env, "_robust_obstacle_cache_step", None) != step:
            self.env._robust_obstacle_cache = _obstacle_features(self.env)
            self.env._robust_obstacle_cache_step = step
        return self.env._robust_obstacle_cache

    def _reward_path_progress(self, max_speed: float = 0.8, negative_scale: float = 0.25):
        """Goal potential difference in m/s.

        Negative progress remains visible (so touching a wall cannot disable the
        cost), but is softened because a valid maze detour can temporarily move
        away from the UWB target.
        """
        _, distance, _ = self._goal_geometry()
        if not hasattr(self.env, "_robust_prev_goal_distance"):
            self.env._robust_prev_goal_distance = distance.clone()
            self.env._robust_prev_goal_valid = torch.zeros_like(distance, dtype=torch.bool)
        previous = self.env._robust_prev_goal_distance
        valid = self.env._robust_prev_goal_valid
        done = self._done_mask()
        progress = (previous - distance) / self._step_dt()
        progress = torch.where(progress < 0.0, progress * float(negative_scale), progress)
        progress = torch.clamp(progress, -float(max_speed), float(max_speed))
        progress = torch.where(valid & (~done), progress, torch.zeros_like(progress))
        self.env._robust_prev_goal_distance = distance.clone()
        self.env._robust_prev_goal_valid = ~done
        return progress

    def _reward_bearing_progress(self, max_rate: float = 1.0, negative_scale: float = 0.25, stop_radius: float = 1.0):
        """Signed reduction in absolute UWB bearing error (rad/s).

        Unlike a static heading bonus this cannot be collected by merely
        standing still after facing the target.
        """
        local, distance, _ = self._goal_geometry()
        error = torch.abs(torch.atan2(local[:, 1], local[:, 0]))
        if not hasattr(self.env, "_robust_prev_bearing_error"):
            self.env._robust_prev_bearing_error = error.clone()
            self.env._robust_prev_bearing_valid = torch.zeros_like(error, dtype=torch.bool)
        done = self._done_mask()
        rate = (self.env._robust_prev_bearing_error - error) / self._step_dt()
        rate = torch.where(rate < 0.0, rate * float(negative_scale), rate)
        rate = torch.clamp(rate, -float(max_rate), float(max_rate))
        rate = torch.where(
            self.env._robust_prev_bearing_valid & (~done) & (distance > float(stop_radius)),
            rate,
            torch.zeros_like(rate),
        )
        self.env._robust_prev_bearing_error = error.clone()
        self.env._robust_prev_bearing_valid = ~done
        return rate

    def _reward_obstacle_speed(self, safe_speed: float = 0.08, obstacle_gate: float = 0.25):
        """Cost for driving forward while the navigation scan reports a blocked front."""
        robot = self._robot()
        front = self._obstacles()[:, 0]
        blocked = torch.clamp((front - float(obstacle_gate)) / max(1.0 - float(obstacle_gate), 1.0e-6), 0.0, 1.0)
        excess = torch.relu(robot.data.root_lin_vel_b[:, 0] - float(safe_speed))
        return blocked * torch.square(excess)

    def _reward_stuck(self, window_s: float = 1.5, displacement: float = 0.03, goal_radius: float = 1.0):
        """Detect sustained lack of translation, not a legitimate brief pause."""
        robot = self._robot()
        _, distance, _ = self._goal_geometry()
        position = robot.data.root_pos_w[:, :2]
        if not hasattr(self.env, "_robust_stuck_anchor"):
            self.env._robust_stuck_anchor = position.clone()
            self.env._robust_stuck_steps = torch.zeros_like(distance, dtype=torch.long)
        travel = torch.linalg.norm(position - self.env._robust_stuck_anchor, dim=1)
        done = self._done_mask()
        moved = travel >= float(displacement)
        reset = done | moved
        self.env._robust_stuck_anchor = torch.where(reset.unsqueeze(1), position, self.env._robust_stuck_anchor)
        self.env._robust_stuck_steps = torch.where(
            reset,
            torch.zeros_like(self.env._robust_stuck_steps),
            self.env._robust_stuck_steps + 1,
        )
        min_steps = max(1, int(round(float(window_s) / self._step_dt())))
        return ((self.env._robust_stuck_steps >= min_steps) & (distance > float(goal_radius))).float()

    def _reward_unsafe_tilt(self, roll_limit: float = 0.35, pitch_limit: float = 0.60):
        robot = self._robot()
        quat = robot.data.root_quat_w
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
        return torch.square(torch.relu(torch.abs(roll) - float(roll_limit))) + torch.square(
            torch.relu(torch.abs(pitch) - float(pitch_limit))
        )

    def _reward_tilt_recovery(
        self,
        trigger_roll: float = 0.22,
        trigger_pitch: float = 0.35,
        scale: float = 0.08,
    ):
        robot = self._robot()
        quat = robot.data.root_quat_w
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
        tilt = torch.abs(roll) + torch.abs(pitch)
        if not hasattr(self.env, "_robust_prev_tilt"):
            self.env._robust_prev_tilt = tilt.clone()
            self.env._robust_prev_tilt_valid = torch.zeros_like(tilt, dtype=torch.bool)
        previous = self.env._robust_prev_tilt
        dangerous = (
            (torch.abs(roll) > float(trigger_roll))
            | (torch.abs(pitch) > float(trigger_pitch))
            | (previous > float(trigger_roll) + float(trigger_pitch))
        )
        recovery = torch.clamp(
            (previous - tilt) / (self._step_dt() * max(float(scale), 1.0e-6)),
            -1.0,
            1.0,
        )
        recovery = torch.where(
            self.env._robust_prev_tilt_valid & (~self._done_mask()) & dangerous,
            recovery,
            torch.zeros_like(recovery),
        )
        self.env._robust_prev_tilt = tilt.clone()
        self.env._robust_prev_tilt_valid = ~self._done_mask()
        return recovery

    def _reward_action_magnitude_limit(self, soft_limit: float = 2.5, hard_limit: float = 3.5):
        action = self.env.action_manager.action
        soft = torch.relu(torch.abs(action) - float(soft_limit))
        hard = torch.relu(torch.abs(action) - float(hard_limit))
        return (torch.square(soft) + 3.0 * torch.square(hard)).sum(dim=1)

    def _reward_action_smoothness(self):
        """Second-order action difference; discourages hardware-hostile jerks."""
        current = self.env.action_manager.action
        previous = getattr(self.env.action_manager, "prev_action", None)
        if previous is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        if not hasattr(self.env, "_robust_prev_action_delta"):
            self.env._robust_prev_action_delta = torch.zeros_like(current)
        delta = current - previous
        second = delta - self.env._robust_prev_action_delta
        self.env._robust_prev_action_delta = torch.where(
            self._done_mask().unsqueeze(1),
            torch.zeros_like(delta),
            delta.detach(),
        )
        return torch.square(second).sum(dim=1)

    def _reward_goal_braking(
        self,
        slow_radius: float = 1.5,
        stop_radius: float = 0.6,
        max_decel: float = 0.30,
    ):
        robot = self._robot()
        _, distance, direction = self._goal_geometry()
        radial_speed = torch.sum(robot.data.root_lin_vel_b[:, :2] * direction, dim=1)
        remaining = torch.clamp(distance - float(stop_radius), min=0.0)
        allowed = torch.sqrt(2.0 * max(float(max_decel), 1.0e-6) * remaining)
        excess = torch.relu(radial_speed - allowed)
        return (distance < float(slow_radius)).float() * torch.square(excess)

    def _reward_reach_goal(self, threshold: float = 0.6):
        _, distance, _ = self._goal_geometry()
        inside = distance < float(threshold)
        previous = getattr(self.env, "_robust_goal_inside", torch.zeros_like(inside))
        event = inside & (~previous)
        self.env._robust_goal_inside = torch.where(self._done_mask(), torch.zeros_like(inside), inside)
        return event.float()

    def _reward_settled_goal(
        self,
        threshold: float = 0.6,
        max_linear_speed: float = 0.18,
        max_yaw_rate: float = 0.30,
    ):
        robot = self._robot()
        _, distance, _ = self._goal_geometry()
        linear_speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=1)
        yaw_rate = torch.abs(robot.data.root_ang_vel_b[:, 2])
        settled = (
            (distance < float(threshold))
            & (linear_speed < float(max_linear_speed))
            & (yaw_rate < float(max_yaw_rate))
        )
        previous = getattr(self.env, "_robust_goal_settled", torch.zeros_like(settled))
        event = settled & (~previous)
        self.env._robust_goal_settled = torch.where(self._done_mask(), torch.zeros_like(settled), settled)
        return event.float()

    def _reward_navigation_time(self):
        return torch.ones(self.env.num_envs, device=self.env.device)
