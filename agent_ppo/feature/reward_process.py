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

from tools.base_env.base_reward import RewardProcessBase


class RewardProcess(RewardProcessBase):
    def _tracking_command(self, command_name: str = "base_velocity"):
        return self.env.command_manager.get_command(command_name)

    def _goal_distance(self):
        if not hasattr(self.env, "goal_positions") or self.env.goal_positions is None:
            return None

        robot = self._get_robot_asset()
        robot_pos = robot.data.root_pos_w[:, :2]
        goal_pos = self.env.goal_positions[:, :2]
        return torch.norm(goal_pos - robot_pos, dim=1)

    def _reward_track_lin_vel_xy(self, std: float = 0.30, command_name: str = "base_velocity"):
        asset = self._get_robot_asset()
        cmd = self._tracking_command(command_name)
        error = cmd[:, :2] - asset.data.root_lin_vel_b[:, :2]
        return torch.exp(-torch.sum(torch.square(error), dim=1) / max(std * std, 1e-6))

    def _reward_approach_goal(self):
        current_dist = self._goal_distance()
        if current_dist is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        if (
            not hasattr(self.env, "_nav_previous_goal_dist")
            or self.env._nav_previous_goal_dist.shape != current_dist.shape
        ):
            self.env._nav_previous_goal_dist = current_dist.clone()
            self.env._nav_previous_goal_valid = torch.zeros(
                self.env.num_envs, dtype=torch.bool, device=self.env.device
            )

        if (
            not hasattr(self.env, "_nav_previous_goal_valid")
            or self.env._nav_previous_goal_valid.shape != current_dist.shape
        ):
            self.env._nav_previous_goal_valid = torch.zeros(
                self.env.num_envs, dtype=torch.bool, device=self.env.device
            )

        delta = current_dist - self.env._nav_previous_goal_dist
        term_mgr = self.env.termination_manager
        reset_mask = term_mgr.terminated | term_mgr.time_outs
        valid_mask = self.env._nav_previous_goal_valid & ~reset_mask
        delta = torch.where(valid_mask, delta, torch.zeros_like(delta))
        self.env._nav_previous_goal_dist = current_dist.clone()
        self.env._nav_previous_goal_valid = ~reset_mask
        return torch.clamp(-delta, min=-0.2, max=0.2)

    def _reward_reach_goal(self, threshold: float = 0.6):
        current_dist = self._goal_distance()
        if current_dist is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        return (current_dist < threshold).float()

    def _reward_termination(self):
        """Penalise real failures (terminated ∧ ¬time_out).
        惩罚真正的失败（terminated ∧ ¬time_out）。
        """
        term_mgr = self.env.termination_manager
        return (term_mgr.terminated & ~term_mgr.time_outs).float()
