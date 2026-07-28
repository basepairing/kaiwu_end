#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from __future__ import annotations

import math
import os
import statistics
from collections import deque
from typing import Dict, Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class AlgorithmLBC:
    """LBC (Learning by Cheating) training algorithm.
    LBC (Learning by Cheating) 训练算法。

    Teacher-student distillation for training the vision encoder against the
    frozen locomotion teacher (height_scan → latent).
    教师-学生蒸馏算法：学生 VisionEncoder 从 depth 图像回归教师 encoder(height_scan) 的 latent。

    Args:
        vision_encoder: 学生视觉编码器 (VisionEncoder)
        teacher_encoder: 教师特权编码器 (DmEncoder)
        teacher_actor: 教师 Actor 网络 (用于生成动作驱动环境)
        device: 设备 ("cuda:0" 或 "cpu")
        learning_rate: 学习率 (默认 1e-3)
        latent_dim: 潜在特征维度 (默认 32)
        max_grad_norm: 梯度裁剪范数 (默认 1.0)
        proprio_dim: 本体感知维度 (默认 45，对应 Go2 proprio)
        scan_dim: height_scan 维度 (默认 256，16×16 网格)
        depth_shape: 深度图形状 (H, W, C) (默认 (180, 320, 1))
    """

    def __init__(
        self,
        vision_encoder: nn.Module,
        teacher_encoder: nn.Module,
        teacher_actor: nn.Module,
        device: str = "cuda:0",
        learning_rate: float = 1e-3,
        latent_dim: int = 32,
        max_grad_norm: float = 1.0,
        proprio_dim: int = 45,
        scan_dim: int = 256,
        goal_dim: int = 0,
        depth_shape: Tuple[int, int, int] = (180, 320, 1),
    ):
        self.device = device
        self.mode = "loco"
        self.latent_dim = latent_dim
        self.max_grad_norm = max_grad_norm
        self.learning_rate = learning_rate
        self.proprio_dim = proprio_dim
        self.scan_dim = scan_dim
        self.goal_dim = goal_dim
        self.depth_shape = depth_shape  # (H, W, C)

        # Student: vision encoder (trainable)
        self.vision_encoder = vision_encoder.to(device)
        self.vision_encoder.train()

        # Teacher: loco encoder + loco actor (frozen)
        self.teacher_encoder = teacher_encoder.to(device)
        self.teacher_actor = teacher_actor.to(device)

        self._freeze_teacher()

        # Optimizer: 全部 vision_encoder 参数可训
        self.optimizer = torch.optim.Adam(self.vision_encoder.parameters(), lr=learning_rate)

        # Training state
        self.current_iteration = 0
        self.total_steps = 0
        self.student_checkpoint_loaded = False
        self.action_consistency_weight = 0.0
        self.latent_cosine_weight = 0.0
        self.temporal_consistency_weight = 0.0
        self.action_bound_weight = 0.0
        self.action_slew_weight = 0.0
        self.action_soft_limit = 2.7
        self.hard_sample_weight = 0.0
        self.action_tail_weight = 0.0
        self.action_tail_fraction = 0.10
        self.action_overshoot_weight = 0.0
        self.action_overshoot_margin = 0.20
        self._previous_teacher_latent = None
        self._previous_student_latent = None
        self._previous_teacher_action = None
        self._previous_student_action = None
        self._temporal_valid = None

        # Logging buffers
        self.mse_buffer = deque(maxlen=100)
        self.reward_buffer = deque(maxlen=100)
        self.episode_length_buffer = deque(maxlen=100)

    def _freeze_teacher(self):
        """Freeze teacher networks (encoder + actor)."""
        for module in (self.teacher_encoder, self.teacher_actor):
            module.eval()
            for p in module.parameters():
                p.requires_grad = False

    def configure_temporal_consistency(self, weight: float) -> None:
        """Configure delta-latent matching used for recurrent drift control."""
        self.temporal_consistency_weight = max(0.0, float(weight))
        self._previous_teacher_latent = None
        self._previous_student_latent = None
        self._temporal_valid = None

    def configure_distillation_losses(
        self,
        action_weight: float = 0.0,
        cosine_weight: float = 0.0,
        temporal_weight: float = 0.0,
        action_bound_weight: float = 0.0,
        action_slew_weight: float = 0.0,
        action_soft_limit: float = 2.7,
        hard_sample_weight: float = 0.0,
        action_tail_weight: float = 0.0,
        action_tail_fraction: float = 0.10,
        action_overshoot_weight: float = 0.0,
        action_overshoot_margin: float = 0.20,
    ) -> None:
        """Configure latent, action and temporal teacher-student supervision."""
        self.action_consistency_weight = max(0.0, float(action_weight))
        self.latent_cosine_weight = max(0.0, float(cosine_weight))
        self.action_bound_weight = max(0.0, float(action_bound_weight))
        self.action_slew_weight = max(0.0, float(action_slew_weight))
        self.action_soft_limit = max(0.5, float(action_soft_limit))
        self.hard_sample_weight = max(0.0, float(hard_sample_weight))
        self.action_tail_weight = max(0.0, float(action_tail_weight))
        self.action_tail_fraction = min(
            1.0, max(1.0e-3, float(action_tail_fraction))
        )
        self.action_overshoot_weight = max(0.0, float(action_overshoot_weight))
        self.action_overshoot_margin = max(
            0.0, float(action_overshoot_margin)
        )
        self._previous_teacher_action = None
        self._previous_student_action = None
        self.configure_temporal_consistency(temporal_weight)

    def _weighted_action_mse(self, student_actions, teacher_actions):
        """Focus imitation on large teacher motions used on stairs/recovery."""
        error = (student_actions - teacher_actions).pow(2).mean(dim=-1)
        demand = teacher_actions.detach().abs().amax(dim=-1)
        hard = torch.clamp((demand - 0.8) / 1.2, 0.0, 1.0)
        weights = 1.0 + self.hard_sample_weight * hard
        return (error * weights).sum() / weights.sum().clamp_min(1.0)

    def _action_bound_loss(self, student_actions):
        excess = F.relu(student_actions.abs() - self.action_soft_limit)
        return excess.pow(2).mean()

    def _action_tail_loss(self, student_actions, teacher_actions):
        """Penalize the worst teacher/student action errors, not only their mean.

        A small number of bad joint targets is enough to topple the real robot,
        while the ordinary MSE can still look excellent across many envs,
        timesteps and joints.
        """
        per_joint_error = (student_actions - teacher_actions).pow(2).reshape(-1)
        tail_count = max(
            1, int(math.ceil(per_joint_error.numel() * self.action_tail_fraction))
        )
        return torch.topk(
            per_joint_error, k=min(tail_count, per_joint_error.numel())
        ).values.mean()

    def _action_overshoot_loss(self, student_actions, teacher_actions):
        """Suppress student-only action spikes while preserving teacher recovery."""
        allowed = teacher_actions.detach().abs() + self.action_overshoot_margin
        overshoot = F.relu(student_actions.abs() - allowed)
        return overshoot.pow(2).mean()

    def _split_obs(self, obs) -> Dict[str, torch.Tensor]:
        """将 flat tensor obs 切分为 dict；dict 则直接返回。

        Training layout:
            [ proprio | height_scan | optional UWB goal | depth ]
        Deployment layout (real robot has no height_scan):
            [ proprio | optional UWB goal | depth ]
        """
        if isinstance(obs, dict):
            if self.goal_dim > 0 and "goal" not in obs:
                raise KeyError("Track LBC observation is missing UWB goal features")
            return obs

        H, W, C = self.depth_shape
        if obs.ndim != 2:
            got = tuple(obs.shape)
            raise ValueError(
                f"LBC observation must be a 2-D tensor, got {got}"
            )

        p_end = self.proprio_dim
        depth_dim = H * W * C
        train_dim = self.proprio_dim + self.scan_dim + self.goal_dim + depth_dim
        deploy_dim = self.proprio_dim + self.goal_dim + depth_dim
        got_dim = obs.shape[1]

        if got_dim == train_dim:
            s_end = p_end + self.scan_dim
            g_end = s_end + self.goal_dim
            height_scan = obs[:, p_end:s_end]
        elif got_dim == deploy_dim:
            s_end = p_end
            g_end = s_end + self.goal_dim
            height_scan = None
        else:
            raise ValueError(
                f"LBC observation shape mismatch: expected [B, {train_dim}] "
                f"during distillation or [B, {deploy_dim}] on the real robot "
                f"(proprio={self.proprio_dim}, scan={self.scan_dim}, "
                f"goal={self.goal_dim}, depth={H}x{W}x{C}), got {tuple(obs.shape)}"
            )

        proprio = obs[:, :p_end]
        goal = obs[:, s_end:g_end]
        depth_image = obs[:, g_end:].reshape(-1, H, W, C)
        return {
            "proprio": proprio,
            "height_scan": height_scan,
            "goal": goal,
            "depth_image": depth_image,
        }

    @staticmethod
    def _require_height_scan(obs):
        height_scan = obs.get("height_scan")
        if height_scan is None:
            raise ValueError(
                "height_scan is required for teacher supervision during LBC "
                "training, but is intentionally absent in real-robot inference"
            )
        return height_scan

    def _build_actor_input(self, proprio, latent, goal):
        parts = [proprio, latent]
        if self.goal_dim > 0:
            if goal is None or goal.shape[-1] != self.goal_dim:
                raise ValueError(
                    f"Expected goal features with dim={self.goal_dim}, got "
                    f"{None if goal is None else tuple(goal.shape)}"
                )
            parts.append(goal)
        return torch.cat(parts, dim=-1)

    def act_teacher(self, obs) -> torch.Tensor:
        """教师网络生成动作 (用于驱动环境)。

        Args:
            obs: Observation dict 或 flat tensor，包含:
                 - "proprio": proprioception [num_envs, proprio_dim]
                 - "height_scan": height scan (privileged) [num_envs, height_scan_dim]

        Returns:
            actions: 动作 [num_envs, num_actions]。
        """
        obs = self._split_obs(obs)
        with torch.no_grad():
            # Teacher encoder: height_scan → latent
            teacher_latent = self.teacher_encoder(self._require_height_scan(obs))
            # Concatenate proprio + latent
            policy_input = self._build_actor_input(
                obs["proprio"], teacher_latent, obs.get("goal")
            )
            # Actor generates actions
            actions = self.teacher_actor(policy_input)
        return actions

    def act_student(self, obs) -> torch.Tensor:
        """Student closed-loop inference: 用于可视化学生当前表现。

        depth → student_latent → teacher_actor(proprio, student_latent) → actions
        """
        obs = self._split_obs(obs)
        with torch.no_grad():
            student_latent = self.vision_encoder(
                depth_image=obs["depth_image"],
                proprio=obs["proprio"],
                masks=None,
            )
            policy_input = self._build_actor_input(
                obs["proprio"], student_latent, obs.get("goal")
            )
            actions = self.teacher_actor(policy_input)
        return actions

    def evaluate_student_step(self, obs):
        """Run one stateful student forward and return action plus metrics.

        Keeping action generation and metric calculation in one call is
        important for the LSTM: forwarding the same frame twice would advance
        its hidden state twice and make closed-loop evaluation inaccurate.
        """
        with torch.no_grad():
            obs_parts = self._split_obs(obs)
            loss_dict = self.compute_latent_loss(obs_parts)
            teacher_latent = loss_dict["teacher_latent"]
            student_latent = loss_dict["student_latent"]
            actor_input = self._build_actor_input(
                obs_parts["proprio"], student_latent, obs_parts.get("goal")
            )
            actions = self.teacher_actor(actor_input)
            return actions, {
                "total_loss": loss_dict["loss"].item(),
                "mse_loss": loss_dict["mse_loss"].item(),
                "l2_distance": loss_dict["l2_distance"].item(),
                "action_mse_loss": loss_dict["action_mse_loss"].item(),
                "cosine_loss": loss_dict["cosine_loss"].item(),
                "temporal_loss": loss_dict["temporal_loss"].item(),
                "action_bound_loss": loss_dict["action_bound_loss"].item(),
                "action_slew_loss": loss_dict["action_slew_loss"].item(),
                "grad_norm": 0.0,
                "cos_sim": F.cosine_similarity(
                    student_latent, teacher_latent, dim=-1
                ).mean().item(),
                "student_std": student_latent.std(dim=0).mean().item(),
                "teacher_std": teacher_latent.std(dim=0).mean().item(),
            }

    def compute_latent_loss(
        self,
        obs,
        masks: torch.Tensor = None,
    ) -> Dict[str, Any]:
        """Compute latent feature distillation loss.
        计算潜在特征蒸馏损失。

        Args:
            obs: Observation dict 或 flat tensor，包含:
                 - "proprio":     [num_envs, proprio_dim]
                 - "depth_image": [num_envs, H, W, C]
                 - "height_scan": [num_envs, scan_dim]
            masks: Episode reset mask [num_envs,]，True=continue，False=reset。

        Returns:
            loss_dict:
                - "loss": 总损失（== mse_loss）
                - "mse_loss": MSE 损失
                - "l2_distance": L2 距离
                - "teacher_latent" / "student_latent": 用于调试
        """
        obs = self._split_obs(obs)

        # Teacher forward (frozen)
        with torch.no_grad():
            teacher_latent = self.teacher_encoder(self._require_height_scan(obs))

        # Student forward (trainable) — LSTM 吃 cnn_feat+proprio
        student_latent = self.vision_encoder(
            depth_image=obs["depth_image"],
            proprio=obs["proprio"],
            masks=masks,
        )

        # MSE loss
        # 不用默认的 reduction='mean'（会同时按 batch 和 dim 取均值，
        # 导致 loss 数值被 latent_dim 稀释 32 倍，难以观察）。
        # 改为：先在 dim 维 sum，再在 batch 维 mean，等价于"逐样本平方距离的均值"。
        per_sample_sq = (student_latent - teacher_latent).pow(2).sum(dim=-1)  # [B]
        mse_loss = per_sample_sq.mean()

        # L2 distance (for monitoring)
        with torch.no_grad():
            l2_distance = per_sample_sq.sqrt().mean()

        # Directly match the final joint actions. The actor is frozen, but the
        # student branch keeps gradients with respect to its latent input.
        teacher_actor_input = self._build_actor_input(
            obs["proprio"], teacher_latent, obs.get("goal")
        )
        student_actor_input = self._build_actor_input(
            obs["proprio"], student_latent, obs.get("goal")
        )
        with torch.no_grad():
            teacher_actions = self.teacher_actor(teacher_actor_input)
        student_actions = self.teacher_actor(student_actor_input)
        action_mse_loss = self._weighted_action_mse(student_actions, teacher_actions)
        action_bound_loss = self._action_bound_loss(student_actions)
        action_tail_loss = self._action_tail_loss(student_actions, teacher_actions)
        action_overshoot_loss = self._action_overshoot_loss(
            student_actions, teacher_actions
        )
        cosine_loss = (
            1.0 - F.cosine_similarity(student_latent, teacher_latent, dim=-1)
        ).mean()

        temporal_loss = student_latent.new_zeros(())
        action_slew_loss = student_latent.new_zeros(())
        if (
            (self.temporal_consistency_weight > 0.0 or self.action_slew_weight > 0.0)
            and self._previous_teacher_latent is not None
            and self._previous_student_latent is not None
            and self._temporal_valid is not None
        ):
            valid = self._temporal_valid
            if valid.any():
                teacher_delta = teacher_latent - self._previous_teacher_latent
                student_delta = student_latent - self._previous_student_latent
                temporal_per_sample = (student_delta - teacher_delta).pow(2).sum(dim=-1)
                temporal_loss = temporal_per_sample[valid].mean()
                if (
                    self._previous_teacher_action is not None
                    and self._previous_student_action is not None
                ):
                    teacher_action_delta = teacher_actions - self._previous_teacher_action
                    student_action_delta = student_actions - self._previous_student_action
                    slew_error = (student_action_delta - teacher_action_delta).pow(2).mean(dim=-1)
                    action_slew_loss = slew_error[valid].mean()

        self._previous_teacher_latent = teacher_latent.detach()
        self._previous_student_latent = student_latent.detach()
        self._previous_teacher_action = teacher_actions.detach()
        self._previous_student_action = student_actions.detach()
        self._temporal_valid = torch.ones(
            student_latent.shape[0], dtype=torch.bool, device=student_latent.device
        )
        total_loss = (
            mse_loss
            + self.action_consistency_weight * action_mse_loss
            + self.latent_cosine_weight * cosine_loss
            + self.temporal_consistency_weight * temporal_loss
            + self.action_bound_weight * action_bound_loss
            + self.action_slew_weight * action_slew_loss
            + self.action_tail_weight * action_tail_loss
            + self.action_overshoot_weight * action_overshoot_loss
        )

        return {
            "loss": total_loss,
            "mse_loss": mse_loss,
            "l2_distance": l2_distance,
            "action_mse_loss": action_mse_loss,
            "cosine_loss": cosine_loss,
            "temporal_loss": temporal_loss,
            "action_bound_loss": action_bound_loss,
            "action_slew_loss": action_slew_loss,
            "action_tail_loss": action_tail_loss,
            "action_overshoot_loss": action_overshoot_loss,
            "teacher_latent": teacher_latent.detach(),
            "student_latent": student_latent.detach(),
            "teacher_actions": teacher_actions.detach(),
            "student_actions": student_actions.detach(),
        }

    def update(
        self,
        obs,
        masks: torch.Tensor = None,
    ) -> Dict[str, float]:
        """Perform one gradient update (loco distillation)."""
        loss_dict = self.compute_latent_loss(obs, masks)
        return self._apply_latent_update(loss_dict)

    def update_dagger_step(self, obs, masks: torch.Tensor = None):
        """Update on the current state and return teacher/student actions.

        The student latent used for its action comes from the same forward pass
        as the distillation loss. This keeps the recurrent hidden state aligned
        with environment time while DAgger visits student-induced states.
        """
        loss_dict = self.compute_latent_loss(obs, masks)
        teacher_actions = loss_dict["teacher_actions"]
        student_actions = loss_dict["student_actions"]
        metrics = self._apply_latent_update(loss_dict)
        return teacher_actions, student_actions, metrics

    def evaluate_dagger_step(self, obs, masks: torch.Tensor = None):
        """Return DAgger actions without changing student parameters.

        Sequence training collects a recurrent rollout with one frozen set of
        weights, then updates it with TBPTT. Updating the encoder between two
        frames would leave the carried LSTM state inconsistent with the new
        weights and corrupt the very closed-loop trajectory being replayed.
        """
        with torch.no_grad():
            loss_dict = self.compute_latent_loss(obs, masks)
            teacher_actions = loss_dict["teacher_actions"]
            student_actions = loss_dict["student_actions"]
            teacher_latent = loss_dict["teacher_latent"]
            student_latent = loss_dict["student_latent"]
            metrics = {
                "total_loss": loss_dict["loss"].item(),
                "mse_loss": loss_dict["mse_loss"].item(),
                "l2_distance": loss_dict["l2_distance"].item(),
                "action_mse_loss": loss_dict["action_mse_loss"].item(),
                "cosine_loss": loss_dict["cosine_loss"].item(),
                "temporal_loss": loss_dict["temporal_loss"].item(),
                "action_bound_loss": loss_dict["action_bound_loss"].item(),
                "action_slew_loss": loss_dict["action_slew_loss"].item(),
                "grad_norm": 0.0,
                "cos_sim": F.cosine_similarity(
                    student_latent, teacher_latent, dim=-1
                ).mean().item(),
                "student_std": student_latent.std(dim=0).mean().item(),
                "teacher_std": teacher_latent.std(dim=0).mean().item(),
            }
        return teacher_actions, student_actions, metrics

    def compute_sequence_loss(
        self,
        obs_sequence: torch.Tensor,
        dones: torch.Tensor,
        hidden_state=None,
    ) -> Dict[str, Any]:
        """Compute distillation losses on a frozen student rollout.

        ``obs_sequence`` uses [B, T, observation_dim]. The vision LSTM is
        unrolled across T while terminal transitions reset only their own
        recurrent state. The live inference hidden state is never modified.
        """
        if obs_sequence.ndim != 3:
            raise ValueError(
                f"Expected sequence observations [B,T,D], got {tuple(obs_sequence.shape)}"
            )
        batch_size, sequence_length, obs_dim = obs_sequence.shape
        if dones.shape != (batch_size, sequence_length):
            raise ValueError(
                f"Expected dones {(batch_size, sequence_length)}, got {tuple(dones.shape)}"
            )

        flat_obs = self._split_obs(obs_sequence.reshape(-1, obs_dim))
        proprio = flat_obs["proprio"].reshape(batch_size, sequence_length, -1)
        height_scan = self._require_height_scan(flat_obs).reshape(
            batch_size, sequence_length, -1
        )
        depth_image = flat_obs["depth_image"].reshape(
            batch_size, sequence_length, *self.depth_shape
        )
        goal = flat_obs.get("goal")
        if goal is not None:
            goal = goal.reshape(batch_size, sequence_length, -1)

        with torch.no_grad():
            teacher_latent = self.teacher_encoder(
                height_scan.reshape(-1, self.scan_dim)
            ).reshape(batch_size, sequence_length, -1)

        student_latent, final_hidden = self.vision_encoder.forward_sequence(
            depth_images=depth_image,
            proprio=proprio,
            dones=dones,
            hidden_state=hidden_state,
        )

        per_sample_sq = (student_latent - teacher_latent).pow(2).sum(dim=-1)
        mse_loss = per_sample_sq.mean()
        with torch.no_grad():
            l2_distance = per_sample_sq.sqrt().mean()

        flat_proprio = proprio.reshape(-1, proprio.shape[-1])
        flat_goal = None if goal is None else goal.reshape(-1, goal.shape[-1])
        teacher_actor_input = self._build_actor_input(
            flat_proprio,
            teacher_latent.reshape(-1, teacher_latent.shape[-1]),
            flat_goal,
        )
        student_actor_input = self._build_actor_input(
            flat_proprio,
            student_latent.reshape(-1, student_latent.shape[-1]),
            flat_goal,
        )
        with torch.no_grad():
            teacher_actions = self.teacher_actor(teacher_actor_input)
        student_actions = self.teacher_actor(student_actor_input)
        action_mse_loss = self._weighted_action_mse(student_actions, teacher_actions)
        action_bound_loss = self._action_bound_loss(student_actions)
        action_tail_loss = self._action_tail_loss(student_actions, teacher_actions)
        action_overshoot_loss = self._action_overshoot_loss(
            student_actions, teacher_actions
        )
        cosine_loss = (
            1.0 - F.cosine_similarity(student_latent, teacher_latent, dim=-1)
        ).mean()

        temporal_loss = student_latent.new_zeros(())
        action_slew_loss = student_latent.new_zeros(())
        if (
            (self.temporal_consistency_weight > 0.0 or self.action_slew_weight > 0.0)
            and sequence_length > 1
        ):
            valid = ~dones[:, :-1].bool()
            if valid.any():
                teacher_delta = teacher_latent[:, 1:] - teacher_latent[:, :-1]
                student_delta = student_latent[:, 1:] - student_latent[:, :-1]
                temporal_error = (student_delta - teacher_delta).pow(2).sum(dim=-1)
                temporal_loss = temporal_error[valid].mean()
                teacher_action_seq = teacher_actions.reshape(batch_size, sequence_length, -1)
                student_action_seq = student_actions.reshape(batch_size, sequence_length, -1)
                action_delta_error = (
                    (student_action_seq[:, 1:] - student_action_seq[:, :-1])
                    - (teacher_action_seq[:, 1:] - teacher_action_seq[:, :-1])
                ).pow(2).mean(dim=-1)
                action_slew_loss = action_delta_error[valid].mean()

        total_loss = (
            mse_loss
            + self.action_consistency_weight * action_mse_loss
            + self.latent_cosine_weight * cosine_loss
            + self.temporal_consistency_weight * temporal_loss
            + self.action_bound_weight * action_bound_loss
            + self.action_slew_weight * action_slew_loss
            + self.action_tail_weight * action_tail_loss
            + self.action_overshoot_weight * action_overshoot_loss
        )
        return {
            "loss": total_loss,
            "mse_loss": mse_loss,
            "l2_distance": l2_distance,
            "action_mse_loss": action_mse_loss,
            "cosine_loss": cosine_loss,
            "temporal_loss": temporal_loss,
            "action_bound_loss": action_bound_loss,
            "action_slew_loss": action_slew_loss,
            "action_tail_loss": action_tail_loss,
            "action_overshoot_loss": action_overshoot_loss,
            "teacher_latent": teacher_latent.detach().reshape(-1, self.latent_dim),
            "student_latent": student_latent.detach().reshape(-1, self.latent_dim),
            "teacher_actions": teacher_actions.detach(),
            "student_actions": student_actions.detach(),
            "final_hidden": final_hidden,
        }

    def update_sequence(self, obs_sequence, dones, hidden_state=None):
        """Apply one truncated-BPTT update and return the next chunk state."""
        loss_dict = self.compute_sequence_loss(obs_sequence, dones, hidden_state)
        final_hidden = loss_dict["final_hidden"]
        metrics = self._apply_latent_update(loss_dict)
        return metrics, final_hidden

    def begin_sequence_update(self) -> None:
        """Start one optimizer update spanning several frozen TBPTT chunks."""
        self.optimizer.zero_grad()

    def accumulate_sequence_chunk(
        self,
        obs_sequence,
        dones,
        hidden_state=None,
        loss_scale: float = 1.0,
    ):
        """Backpropagate one chunk without changing weights.

        The returned recurrent state is therefore produced by the same weights
        that will process the next chunk.  This is essential for a coherent
        truncated-BPTT trajectory.
        """
        loss_dict = self.compute_sequence_loss(obs_sequence, dones, hidden_state)
        (loss_dict["loss"] * float(loss_scale)).backward()
        metrics = self._latent_metrics(loss_dict, grad_norm=0.0)
        return metrics, loss_dict["final_hidden"]

    def finish_sequence_update(self) -> float:
        """Apply the single optimizer step for a complete replayed trajectory."""
        grad_norm = nn.utils.clip_grad_norm_(
            self.vision_encoder.parameters(),
            self.max_grad_norm,
        )
        self.optimizer.step()
        self.total_steps += 1
        return float(grad_norm.item())

    @torch.no_grad()
    def snapshot_student_rollout_state(self, env_ids: torch.Tensor):
        """Copy live recurrent state for the environments selected for replay."""
        if not hasattr(self.vision_encoder, "get_hidden_state"):
            return None
        hidden = self.vision_encoder.get_hidden_state()
        if hidden is None:
            return None
        return tuple(
            state.index_select(1, env_ids.to(state.device)).detach().clone()
            for state in hidden
        )

    @torch.no_grad()
    def rebuild_student_rollout_state(
        self,
        obs_sequence: torch.Tensor,
        dones: torch.Tensor,
    ) -> None:
        """Rebuild live LSTM state with new weights from recent observations."""
        if obs_sequence.ndim != 3:
            raise ValueError(
                f"Expected rebuild observations [B,T,D], got {tuple(obs_sequence.shape)}"
            )
        batch_size, sequence_length, obs_dim = obs_sequence.shape
        if dones.shape != (batch_size, sequence_length):
            raise ValueError(
                f"Expected rebuild dones {(batch_size, sequence_length)}, "
                f"got {tuple(dones.shape)}"
            )

        flat_obs = self._split_obs(obs_sequence.reshape(-1, obs_dim))
        proprio = flat_obs["proprio"].reshape(batch_size, sequence_length, -1)
        depth_image = flat_obs["depth_image"].reshape(
            batch_size, sequence_length, *self.depth_shape
        )
        _, final_hidden = self.vision_encoder.forward_sequence(
            depth_images=depth_image,
            proprio=proprio,
            dones=dones,
            hidden_state=None,
        )
        if final_hidden is not None:
            keep = (~dones[:, -1].bool()).to(final_hidden[0].dtype).view(1, -1, 1)
            final_hidden = tuple(state * keep for state in final_hidden)
            self.vision_encoder.set_hidden_state(final_hidden)
        self._previous_teacher_latent = None
        self._previous_student_latent = None
        self._previous_teacher_action = None
        self._previous_student_action = None
        self._temporal_valid = None

    def reset_student_rollout_state(self, batch_size: int) -> None:
        """Reset live recurrent and one-step metric state after weight updates."""
        self.vision_encoder.reset_hidden_state(
            batch_size=batch_size,
            device=self.device,
        )
        self._previous_teacher_latent = None
        self._previous_student_latent = None
        self._previous_teacher_action = None
        self._previous_student_action = None
        self._temporal_valid = None

    def _apply_latent_update(self, loss_dict) -> Dict[str, float]:
        """Backpropagate a previously computed latent distillation loss."""
        loss = loss_dict["loss"]

        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(
            self.vision_encoder.parameters(),
            self.max_grad_norm,
        )
        self.optimizer.step()

        self.total_steps += 1
        return self._latent_metrics(loss_dict, grad_norm=grad_norm.item())

    def _latent_metrics(self, loss_dict, grad_norm: float) -> Dict[str, float]:
        """Convert a latent-loss dictionary to scalar monitoring metrics."""
        mse_val = loss_dict["mse_loss"].item()
        l2_dist = loss_dict["l2_distance"].item()
        self.mse_buffer.append(mse_val)
        with torch.no_grad():
            t_lat = loss_dict["teacher_latent"]
            s_lat = loss_dict["student_latent"]
            cos_sim = F.cosine_similarity(s_lat, t_lat, dim=-1).mean().item()
            student_std = s_lat.std(dim=0).mean().item()
            teacher_std = t_lat.std(dim=0).mean().item()
            student_norm = s_lat.norm(dim=-1).mean().item()

        return {
            "total_loss": loss_dict["loss"].item(),
            "mse_loss": mse_val,
            "l2_distance": l2_dist,
            "action_mse_loss": loss_dict["action_mse_loss"].item(),
            "cosine_loss": loss_dict["cosine_loss"].item(),
            "temporal_loss": loss_dict["temporal_loss"].item(),
            "action_bound_loss": loss_dict["action_bound_loss"].item(),
            "action_slew_loss": loss_dict["action_slew_loss"].item(),
            "action_tail_loss": loss_dict["action_tail_loss"].item(),
            "action_overshoot_loss": loss_dict["action_overshoot_loss"].item(),
            "grad_norm": float(grad_norm),
            "cos_sim": cos_sim,
            "student_std": student_std,
            "teacher_std": teacher_std,
            "student_norm": student_norm,
        }

    def reset_student_hidden_states(self, dones: torch.Tensor):
        """Reset LSTM hidden states of student encoder (for terminated envs)。

        Args:
            dones: Episode termination flag [num_envs,]，True=terminated。
        """
        if hasattr(self.vision_encoder, "reset_hidden_state_for_envs"):
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                self.vision_encoder.reset_hidden_state_for_envs(done_ids)
        if self._temporal_valid is not None:
            done_mask = dones.bool().view(-1)
            if done_mask.shape[0] == self._temporal_valid.shape[0]:
                self._temporal_valid[done_mask] = False

    def student_hidden_state_metrics(self) -> Dict[str, float]:
        """Return recurrent-state norms for detecting long-horizon drift."""
        if not hasattr(self.vision_encoder, "get_hidden_state"):
            return {"lstm_hidden_norm": 0.0, "lstm_cell_norm": 0.0}
        hidden = self.vision_encoder.get_hidden_state()
        if hidden is None:
            return {"lstm_hidden_norm": 0.0, "lstm_cell_norm": 0.0}
        h, c = hidden
        return {
            "lstm_hidden_norm": h.norm(dim=-1).mean().item(),
            "lstm_cell_norm": c.norm(dim=-1).mean().item(),
        }

    def update_episode_stats(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        cur_reward_sum: torch.Tensor,
        cur_episode_length: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """更新 episode 统计信息。"""
        cur_reward_sum += rewards
        cur_episode_length += 1

        done_ids = (dones > 0).nonzero(as_tuple=False)
        if done_ids.numel() > 0:
            self.reward_buffer.extend(cur_reward_sum[done_ids][:, 0].cpu().numpy().tolist())
            self.episode_length_buffer.extend(cur_episode_length[done_ids][:, 0].cpu().numpy().tolist())
            cur_reward_sum[done_ids] = 0
            cur_episode_length[done_ids] = 0

        return cur_reward_sum, cur_episode_length

    def get_training_stats(self) -> Dict[str, float]:
        """获取训练统计信息。"""
        stats = {}
        if len(self.mse_buffer) > 0:
            stats["mean_mse_loss"] = statistics.mean(self.mse_buffer)
        if len(self.reward_buffer) > 0:
            stats["mean_reward"] = statistics.mean(self.reward_buffer)
        if len(self.episode_length_buffer) > 0:
            stats["mean_episode_length"] = statistics.mean(self.episode_length_buffer)
        return stats

    def train_mode(self):
        """Set to training mode."""
        self.vision_encoder.train()

    def eval_mode(self):
        """Set to evaluation mode."""
        self.vision_encoder.eval()

    def save(self, path: str, format_tag: str = "lbc_loco", **kwargs):
        """保存训练期 ckpt（包含续训需要的全部 state）。

        ckpt 内容：
          - format                     : 固定 "lbc_loco"
          - vision_encoder_state_dict  : 学生，真机必需
          - teacher_actor_state_dict   : 教师 loco actor，真机必需（latent → joint）
          - teacher_encoder_state_dict : loco scan encoder，仅训练期续训
          - optimizer_state_dict       : 仅续训
          - current_iteration / total_steps / learning_rate
        """
        if format_tag != "lbc_loco":
            raise ValueError(
                f"AlgorithmLBC only supports format_tag='lbc_loco', got '{format_tag}'"
            )
        saved = {
            "format": format_tag,
            "vision_encoder_state_dict": self.vision_encoder.state_dict(),
            "teacher_encoder_state_dict": self.teacher_encoder.state_dict(),
            "teacher_actor_state_dict": self.teacher_actor.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "current_iteration": self.current_iteration,
            "total_steps": self.total_steps,
            "learning_rate": self.learning_rate,
            "goal_dim": self.goal_dim,
        }
        saved.update(kwargs)

        dir_name = os.path.dirname(path)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        torch.save(saved, path)

    def load(self, path: str, expected_format: Optional[str] = None, load_optimizer: bool = True):
        """加载训练期 ckpt（续训用）。"""
        ckpt = torch.load(path, weights_only=False, map_location=self.device)

        # Format guard
        if expected_format is not None:
            got = ckpt.get("format")
            if got != expected_format:
                raise ValueError(
                    f"Ckpt format mismatch: expected '{expected_format}', "
                    f"got '{got}' at {path}. "
                    f"Keys in ckpt: {sorted(ckpt.keys())}"
                )

        checkpoint_goal_dim = int(ckpt.get("goal_dim", 0))
        if checkpoint_goal_dim != self.goal_dim:
            raise ValueError(
                f"LBC checkpoint goal_dim mismatch: expected {self.goal_dim}, "
                f"got {checkpoint_goal_dim} at {path}"
            )

        # 学生 VisionEncoder
        if "vision_encoder_state_dict" in ckpt:
            self.vision_encoder.load_state_dict(ckpt["vision_encoder_state_dict"])
            self.student_checkpoint_loaded = True

        # Loco 侧教师
        if "teacher_encoder_state_dict" in ckpt:
            self.teacher_encoder.load_state_dict(ckpt["teacher_encoder_state_dict"])
        if "teacher_actor_state_dict" in ckpt:
            self.teacher_actor.load_state_dict(ckpt["teacher_actor_state_dict"])

        # Optimizer
        if load_optimizer and "optimizer_state_dict" in ckpt:
            try:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except ValueError:
                # optimizer state 不匹配时静默忽略，不影响 student 权重
                pass

        if "current_iteration" in ckpt:
            self.current_iteration = ckpt["current_iteration"]
        if "total_steps" in ckpt:
            self.total_steps = ckpt["total_steps"]

    def load_teacher_from_locomotion_ckpt(self, ckpt_path: str):
        """从 locomotion ckpt (ActorCriticEncoder.state_dict()) 按前缀拆分加载教师。

        locomotion ckpt 格式:
            encoder.0.weight, encoder.2.weight, encoder.4.weight ...  → teacher_encoder.mlp
            actor.0.weight,   actor.2.weight,   ...                    → teacher_actor
            critic.*                                                   (丢弃)
            log_std / std                                              (丢弃)

        说明:
            - ActorCriticEncoder.encoder 是 Sequential(Linear, ELU, Linear, ELU, Linear, L2Norm)，
              与 DmEncoder.mlp 结构一致，去掉 "encoder." 前缀即可对齐。
            - 教师 Actor 期望是 nn.Sequential(Linear, Act, Linear, Act, Linear, Act, Linear)，
              ActorCritic.actor 的 key 形如 actor.0.weight ...，去掉 "actor." 前缀后能对齐。

        Args:
            ckpt_path: locomotion 模型文件路径（model.ckpt-locomotion-{id}.pkl）。
        """
        full_state = torch.load(ckpt_path, weights_only=False, map_location=self.device)

        # 拆分 encoder 权重 → teacher_encoder.mlp
        encoder_state = {
            k.replace("encoder.", ""): v
            for k, v in full_state.items()
            if k.startswith("encoder.")
        }
        if not encoder_state:
            raise ValueError(
                f"No 'encoder.*' keys found in {ckpt_path}; "
                f"this does not look like a locomotion ActorCriticEncoder ckpt."
            )
        # DmEncoder 用 self.mlp
        if hasattr(self.teacher_encoder, "mlp"):
            self.teacher_encoder.mlp.load_state_dict(encoder_state)
        else:
            self.teacher_encoder.load_state_dict(encoder_state)

        # 拆分 actor 权重 → teacher_actor
        actor_state = {
            k.replace("actor.", ""): v
            for k, v in full_state.items()
            if k.startswith("actor.")
        }
        if not actor_state:
            raise ValueError(
                f"No 'actor.*' keys found in {ckpt_path}; ckpt structure unexpected."
            )
        self.teacher_actor.load_state_dict(actor_state)

        # critic.* 和 log_std 按设计丢弃

        # 确保教师冻结
        self._freeze_teacher()
