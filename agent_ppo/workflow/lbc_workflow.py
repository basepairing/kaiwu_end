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

import torch

from agent_ppo.feature.lbc_live_score import (
    collect_pure_student_score_delta,
    collect_pure_student_scores_from_infos,
    snapshot_platform_scores,
)

from agent_ppo.conf.conf import Config
from agent_ppo.feature.lbc_sensor_augmentation import LBCSensorAugmenter


class _PersistentDriveScheduler:
    """Keep teacher/student ownership stable for multi-second DAgger blocks."""

    def __init__(
        self,
        num_envs,
        device,
        min_steps=50,
        max_steps=250,
        rescue_patience_steps=20,
        rescue_teacher_steps=40,
        rescue_enabled=True,
        score_eval_envs=1,
    ):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.min_steps = max(1, int(min_steps))
        self.max_steps = max(self.min_steps, int(max_steps))
        self.remaining = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.student = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.stuck_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.rescue_patience_steps = max(1, int(rescue_patience_steps))
        self.rescue_teacher_steps = max(1, int(rescue_teacher_steps))
        self.rescue_enabled = bool(rescue_enabled)
        score_eval_envs = max(0, min(self.num_envs, int(score_eval_envs)))
        self.score_eval_mask = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.score_eval_mask[:score_eval_envs] = True

    def sample(self, ratio):
        expired = self.remaining <= 0
        count = int(expired.sum().item())
        if count:
            self.student[expired] = (
                torch.rand(count, device=self.device) < float(ratio)
            )
            self.remaining[expired] = torch.randint(
                self.min_steps,
                self.max_steps + 1,
                (count,),
                device=self.device,
            )
        # These lanes are never teacher-driven. They provide honest,
        # continuously refreshed student episode scores throughout DAgger.
        self.student[self.score_eval_mask] = True
        self.remaining[self.score_eval_mask] = self.max_steps
        self.remaining -= 1
        return self.student.unsqueeze(1)

    def reset(self, dones):
        mask = dones.bool().view(-1)
        if mask.any():
            self.remaining[mask] = 0
            self.student[mask] = False
            self.stuck_steps[mask] = 0
        self.student[self.score_eval_mask] = True

    def observe_stuck(self, use_student, stuck):
        """Switch persistently stuck student rollouts to teacher recovery."""
        if not self.rescue_enabled:
            self.stuck_steps.zero_()
            return torch.zeros_like(stuck, dtype=torch.bool)
        use_student = use_student.bool().view(-1)
        stuck = stuck.bool().view(-1)
        active = use_student & stuck & ~self.score_eval_mask
        self.stuck_steps[active] += 1
        self.stuck_steps[~active] = 0
        rescue = active & (self.stuck_steps >= self.rescue_patience_steps)
        if rescue.any():
            self.student[rescue] = False
            self.remaining[rescue] = self.rescue_teacher_steps
            self.stuck_steps[rescue] = 0
        return rescue


class _ClosedLoopCompetenceGate:
    """Limit DAgger takeover until pure-student rollouts are actually safe.

    Imitation losses can become small while rare action spikes still make every
    autonomous episode fail.  The time schedule remains an upper target, but
    pure-student failure, progress, stuck and tail-action metrics decide how
    much of that target is currently allowed.
    """

    def __init__(
        self,
        enabled=True,
        minimum_ratio=0.10,
        initial_cap=0.12,
        maximum_ratio=1.0,
        grow_step=0.02,
        shrink_step=0.04,
        ema_alpha=0.15,
        minimum_episodes=8,
        max_failure_rate=0.35,
        max_stuck_ratio=0.25,
        min_progress_m=0.002,
        max_action_tail=0.35,
    ):
        self.enabled = bool(enabled)
        self.minimum_ratio = max(0.0, float(minimum_ratio))
        self.maximum_ratio = max(self.minimum_ratio, float(maximum_ratio))
        self.cap = min(
            self.maximum_ratio,
            max(self.minimum_ratio, float(initial_cap)),
        )
        self.grow_step = max(0.0, float(grow_step))
        self.shrink_step = max(0.0, float(shrink_step))
        self.alpha = min(1.0, max(1.0e-3, float(ema_alpha)))
        self.minimum_episodes = max(1, int(minimum_episodes))
        self.max_failure_rate = max(1.0e-6, float(max_failure_rate))
        self.max_stuck_ratio = max(1.0e-6, float(max_stuck_ratio))
        self.min_progress_m = max(1.0e-6, float(min_progress_m))
        self.max_action_tail = max(1.0e-6, float(max_action_tail))
        self.episode_count = 0
        self.failure_ema = 1.0
        self.timeout_ema = 0.0
        self.stuck_ema = 1.0
        self.progress_ema = 0.0
        self.action_tail_ema = 1.0
        self.readiness = 0.0

    def _ema(self, old, value):
        return (1.0 - self.alpha) * float(old) + self.alpha * float(value)

    def observe(self, metrics):
        if not self.enabled:
            self.readiness = 1.0
            self.cap = self.maximum_ratio
            return
        if "student_stuck_ratio" in metrics:
            self.stuck_ema = self._ema(
                self.stuck_ema, metrics["student_stuck_ratio"]
            )
        if "goal_progress_m" in metrics:
            self.progress_ema = self._ema(
                self.progress_ema, max(0.0, metrics["goal_progress_m"])
            )
        if "action_disagreement_joint_p99" in metrics:
            self.action_tail_ema = self._ema(
                self.action_tail_ema,
                metrics["action_disagreement_joint_p99"],
            )

        completed = int(metrics.get("pure_student_episode_count", 0.0))
        if completed <= 0:
            return
        self.episode_count += completed
        self.failure_ema = self._ema(
            self.failure_ema,
            metrics.get("pure_student_episode_failure_rate", 1.0),
        )
        self.timeout_ema = self._ema(
            self.timeout_ema,
            metrics.get("pure_student_episode_timeout_rate", 0.0),
        )

        failure_score = max(
            0.0, 1.0 - self.failure_ema / self.max_failure_rate
        )
        stuck_score = max(0.0, 1.0 - self.stuck_ema / self.max_stuck_ratio)
        progress_score = min(1.0, self.progress_ema / self.min_progress_m)
        tail_score = max(
            0.0, 1.0 - self.action_tail_ema / self.max_action_tail
        )
        self.readiness = (
            0.40 * failure_score
            + 0.20 * stuck_score
            + 0.20 * progress_score
            + 0.20 * tail_score
        )
        ready = (
            self.episode_count >= self.minimum_episodes
            and self.failure_ema <= self.max_failure_rate
            and self.stuck_ema <= self.max_stuck_ratio
            and self.progress_ema >= self.min_progress_m
            and self.action_tail_ema <= self.max_action_tail
        )
        step = self.grow_step if ready else -self.shrink_step
        self.cap = min(
            self.maximum_ratio,
            max(self.minimum_ratio, self.cap + step),
        )

    def apply(self, scheduled_ratio):
        scheduled_ratio = max(0.0, float(scheduled_ratio))
        if not self.enabled:
            return scheduled_ratio
        if scheduled_ratio <= 0.0:
            return 0.0
        return min(scheduled_ratio, self.cap)

    def action_guard_margin(self, minimum, maximum):
        """Relax the teacher-relative guard only after closed-loop competence."""
        minimum = max(0.0, float(minimum))
        maximum = max(minimum, float(maximum))
        if not self.enabled:
            return maximum
        return minimum + (maximum - minimum) * float(self.readiness)

    def metrics(self):
        return {
            "student_drive_competence_cap": float(self.cap),
            "student_closed_loop_readiness": float(self.readiness),
            "student_failure_ema": float(self.failure_ema),
            "student_action_tail_ema": float(self.action_tail_ema),
        }


def _select_sequence_replay_env_ids(
    drive_scheduler,
    num_envs,
    replay_count,
    device,
):
    """Prefer genuine student-distribution trajectories for TBPTT replay."""
    num_envs = int(num_envs)
    replay_count = max(1, min(num_envs, int(replay_count)))
    device = torch.device(device)
    priority = torch.zeros(num_envs, dtype=torch.bool, device=device)
    if drive_scheduler is not None:
        priority |= drive_scheduler.score_eval_mask
        priority |= drive_scheduler.student

    priority_ids = priority.nonzero(as_tuple=False).squeeze(-1)
    if priority_ids.numel() > 1:
        priority_ids = priority_ids[
            torch.randperm(priority_ids.numel(), device=device)
        ]
    chosen = priority_ids[:replay_count]
    remaining = replay_count - int(chosen.numel())
    if remaining > 0:
        available = (~priority).nonzero(as_tuple=False).squeeze(-1)
        if available.numel() > 1:
            available = available[
                torch.randperm(available.numel(), device=device)
            ]
        chosen = torch.cat((chosen, available[:remaining]), dim=0)
    return chosen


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

    max_iterations = int(lbc_conf.get("max_iterations", stage.max_iterations))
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
    state_rebuild_steps = max(
        1,
        min(
            int(lbc_conf.get("state_rebuild_steps", 16)),
            int(lbc_conf.get("num_steps_per_env", 64)),
        ),
    )
    require_student_checkpoint = bool(
        lbc_conf.get("require_student_checkpoint", False)
    )
    dagger_schedule_from_resume = bool(
        lbc_conf.get("dagger_schedule_from_resume", False)
    )
    dagger_start_ratio = float(lbc_conf.get("dagger_start_ratio", 0.25))
    dagger_end_ratio = float(lbc_conf.get("dagger_end_ratio", 1.0))
    dagger_ramp_iterations = max(
        1, int(lbc_conf.get("dagger_ramp_iterations", 500))
    )
    dagger_warmup_iterations = max(
        0, int(lbc_conf.get("dagger_warmup_iterations", 0))
    )
    dagger_min_block_steps = max(
        1, int(lbc_conf.get("dagger_min_block_steps", 50))
    )
    dagger_max_block_steps = max(
        dagger_min_block_steps,
        int(lbc_conf.get("dagger_max_block_steps", 250)),
    )
    rescue_patience_steps = max(
        1, int(lbc_conf.get("rescue_patience_steps", 20))
    )
    rescue_teacher_steps = max(
        1, int(lbc_conf.get("rescue_teacher_steps", 40))
    )
    rescue_enabled = bool(lbc_conf.get("rescue_enabled", True))
    score_eval_envs = max(
        0, min(agent.num_envs, int(lbc_conf.get("student_score_eval_envs", 1)))
    )
    student_action_guard_enabled = bool(
        lbc_conf.get("student_action_guard_enabled", True)
    )
    student_action_guard_min_margin = max(
        0.0, float(lbc_conf.get("student_action_guard_min_margin", 0.35))
    )
    student_action_guard_max_margin = max(
        student_action_guard_min_margin,
        float(lbc_conf.get("student_action_guard_max_margin", 2.0)),
    )
    stuck_command_threshold = float(
        lbc_conf.get("stuck_command_threshold", 0.12)
    )
    stuck_speed_threshold = float(lbc_conf.get("stuck_speed_threshold", 0.07))
    training_enabled = sequence_training or not student_drive or dagger_training
    if require_student_checkpoint and not getattr(
        algorithm, "student_checkpoint_loaded", False
    ):
        raise RuntimeError(
            "[LBC] This run must preload the teammate's complete Track-LBC "
            "checkpoint (model.ckpt-lbc-* or its model.ckpt-* alias); a "
            "TrackNav teacher checkpoint is not sufficient."
        )
    if student_drive and not getattr(algorithm, "student_checkpoint_loaded", False):
        raise RuntimeError(
            "[LBC] student_drive=true requires a Track-LBC student checkpoint. "
            "Select model.ckpt-track-lbc-loco-* (or its model.ckpt-* alias), "
            "not the original TrackNav teacher checkpoint."
        )
    if sequence_training and not dagger_training and not getattr(
        algorithm, "student_checkpoint_loaded", False
    ):
        raise RuntimeError(
            "[LBC] sequence_training requires a complete Track-LBC student "
            "checkpoint as platform preload."
        )
    fresh_student = not getattr(algorithm, "student_checkpoint_loaded", False)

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
    temporal_consistency_weight = max(
        0.0, float(lbc_conf.get("temporal_consistency_weight", 0.0))
    )
    action_consistency_weight = max(
        0.0, float(lbc_conf.get("action_consistency_weight", 0.0))
    )
    latent_cosine_weight = max(
        0.0, float(lbc_conf.get("latent_cosine_weight", 0.0))
    )
    action_bound_weight = max(0.0, float(lbc_conf.get("action_bound_weight", 0.0)))
    action_slew_weight = max(0.0, float(lbc_conf.get("action_slew_weight", 0.0)))
    action_tail_weight = max(0.0, float(lbc_conf.get("action_tail_weight", 0.0)))
    action_tail_fraction = min(
        1.0, max(1.0e-4, float(lbc_conf.get("action_tail_fraction", 0.10)))
    )
    action_overshoot_weight = max(
        0.0, float(lbc_conf.get("action_overshoot_weight", 0.0))
    )
    action_overshoot_margin = max(
        0.0, float(lbc_conf.get("action_overshoot_margin", 0.20))
    )
    action_soft_limit = float(lbc_conf.get("action_soft_limit", 2.7))
    hard_sample_weight = max(0.0, float(lbc_conf.get("hard_sample_weight", 0.0)))
    algorithm.configure_distillation_losses(
        action_weight=action_consistency_weight,
        cosine_weight=latent_cosine_weight,
        temporal_weight=temporal_consistency_weight,
        action_bound_weight=action_bound_weight,
        action_slew_weight=action_slew_weight,
        action_tail_weight=action_tail_weight,
        action_tail_fraction=action_tail_fraction,
        action_overshoot_weight=action_overshoot_weight,
        action_overshoot_margin=action_overshoot_margin,
        action_soft_limit=action_soft_limit,
        hard_sample_weight=hard_sample_weight,
    )

    lr_scheduler = None
    if training_enabled:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            algorithm.optimizer,
            T_max=max_iterations,
            eta_min=lr_min,
        )

    logger.info(
        f"[LBC-Loco] Start: "
        f"max_iterations={max_iterations}, log_interval={log_interval}, "
        f"save_interval={save_interval}, "
        f"save_time_interval_seconds={save_time_interval_seconds}, "
        f"num_steps_per_env={num_steps_per_env}, "
        f"student_drive={student_drive}, "
        f"student_score_eval_envs={score_eval_envs}, "
        f"dagger_training={dagger_training}, "
        f"sequence_training={sequence_training}, "
        f"sequence_replay_envs={sequence_replay_envs}, "
        f"tbptt_steps={tbptt_steps}, sequence_epochs={sequence_epochs}, "
        f"state_rebuild_steps={state_rebuild_steps}, "
        f"require_student_checkpoint={require_student_checkpoint}, "
        f"dagger_schedule_from_resume={dagger_schedule_from_resume}, "
        f"fresh_student={fresh_student}, "
        f"teacher_warmup={dagger_warmup_iterations}iter, "
        f"dagger_ratio={dagger_start_ratio:.2f}->{dagger_end_ratio:.2f}/"
        f"{dagger_ramp_iterations}iter, "
        f"dagger_blocks={dagger_min_block_steps}-{dagger_max_block_steps}steps, "
        f"loss_weights=latent:1/action:{action_consistency_weight:.2f}/"
        f"cos:{latent_cosine_weight:.2f}/temporal:{temporal_consistency_weight:.2f}, "
        f"init_lr={algorithm.optimizer.param_groups[0]['lr']:.2e}, "
        f"lr_scheduler={f'cosine(eta_min={lr_min:.0e})' if lr_scheduler else 'none'}"
    )

    # env reset
    data = env.reset(usr_conf)
    if data is None:
        raise RuntimeError("[LBC] env.reset returned None, check env configuration.")
    obs, _critic_obs = data
    obs = torch.as_tensor(obs).to(agent.device)

    sensor_augmenter = LBCSensorAugmenter(
        usr_conf.get("lbc_real_sensor_augmentation", {}),
        stage,
        agent.num_envs,
        agent.device,
    )
    sensor_augmenter.reset()
    obs, initial_aug_metrics = sensor_augmenter.apply(obs)
    drive_scheduler = _PersistentDriveScheduler(
        agent.num_envs,
        agent.device,
        dagger_min_block_steps,
        dagger_max_block_steps,
        rescue_patience_steps,
        rescue_teacher_steps,
        rescue_enabled,
        score_eval_envs,
    )
    competence_gate = _ClosedLoopCompetenceGate(
        enabled=bool(lbc_conf.get("competence_gate_enabled", True)),
        minimum_ratio=float(lbc_conf.get("competence_min_ratio", 0.10)),
        initial_cap=float(lbc_conf.get("competence_initial_cap", 0.12)),
        maximum_ratio=float(lbc_conf.get("competence_max_ratio", 1.0)),
        grow_step=float(lbc_conf.get("competence_grow_step", 0.02)),
        shrink_step=float(lbc_conf.get("competence_shrink_step", 0.04)),
        ema_alpha=float(lbc_conf.get("competence_ema_alpha", 0.15)),
        minimum_episodes=int(lbc_conf.get("competence_min_episodes", 8)),
        max_failure_rate=float(
            lbc_conf.get("competence_max_failure_rate", 0.35)
        ),
        max_stuck_ratio=float(
            lbc_conf.get("competence_max_stuck_ratio", 0.25)
        ),
        min_progress_m=float(lbc_conf.get("competence_min_progress_m", 0.002)),
        max_action_tail=float(
            lbc_conf.get("competence_max_action_tail", 0.35)
        ),
    )
    rollout_audit = {
        "teacher_touched": torch.zeros(
            agent.num_envs, dtype=torch.bool, device=agent.device
        ),
        "episode_reward": torch.zeros(
            agent.num_envs, dtype=torch.float32, device=agent.device
        ),
        "episode_steps": torch.zeros(
            agent.num_envs, dtype=torch.long, device=agent.device
        ),
    }

    # 初始化 LSTM 隐状态
    if hasattr(algorithm.vision_encoder, "reset_hidden_state"):
        algorithm.vision_encoder.reset_hidden_state(batch_size=agent.num_envs, device=agent.device)

    if training_enabled:
        algorithm.train_mode()
    else:
        algorithm.eval_mode()

    # 指标 windows
    # One iteration contributes num_steps_per_env rollout samples and may also
    # finish several episodes. A maxlen of log_interval silently discarded
    # almost every closed-loop/score event before the next dashboard flush.
    metric_window_capacity = max(
        int(log_interval),
        int(log_interval) * int(num_steps_per_env),
    )
    metric_windows = {
        "grad_norm": deque(maxlen=log_interval),
        "total_loss": deque(maxlen=log_interval),
        "mse_loss": deque(maxlen=log_interval),
        "l2_distance": deque(maxlen=log_interval),
        "action_mse_loss": deque(maxlen=log_interval),
        "cosine_loss": deque(maxlen=log_interval),
        "temporal_loss": deque(maxlen=log_interval),
        "action_bound_loss": deque(maxlen=log_interval),
        "action_slew_loss": deque(maxlen=log_interval),
        "action_tail_loss": deque(maxlen=log_interval),
        "action_overshoot_loss": deque(maxlen=log_interval),
        "cos_sim": deque(maxlen=log_interval),
        "student_std": deque(maxlen=log_interval),
        "teacher_std": deque(maxlen=log_interval),
        "student_drive_ratio": deque(maxlen=log_interval),
        "student_drive_target_ratio": deque(maxlen=log_interval),
        "student_drive_competence_cap": deque(maxlen=log_interval),
        "student_closed_loop_readiness": deque(maxlen=log_interval),
        "student_failure_ema": deque(maxlen=log_interval),
        "student_action_tail_ema": deque(maxlen=log_interval),
        "sequence_replay_student_ratio": deque(maxlen=log_interval),
        "sequence_replay_pure_ratio": deque(maxlen=log_interval),
        "depth_stale_ratio": deque(maxlen=log_interval),
        "depth_zero_ratio": deque(maxlen=log_interval),
        "depth_block_ratio": deque(maxlen=log_interval),
        "depth_invalid_ratio": deque(maxlen=log_interval),
        "uwb_stale_ratio": deque(maxlen=log_interval),
        "uwb_jump_ratio": deque(maxlen=log_interval),
        "uwb_dropout_ratio": deque(maxlen=log_interval),
        "uwb_hold_ratio": deque(maxlen=log_interval),
        "uwb_cmd_vx": deque(maxlen=log_interval),
        "uwb_cmd_abs_wz": deque(maxlen=log_interval),
        "lstm_hidden_norm": deque(maxlen=log_interval),
        "lstm_cell_norm": deque(maxlen=log_interval),
        "student_action_abs": deque(maxlen=log_interval),
        "student_action_max": deque(maxlen=log_interval),
        "teacher_action_abs": deque(maxlen=log_interval),
        "closed_loop_reward": deque(maxlen=log_interval),
        "student_closed_loop_reward": deque(maxlen=log_interval),
        "student_failure_rate": deque(maxlen=log_interval),
        "student_timeout_rate": deque(maxlen=log_interval),
        "goal_progress_m": deque(maxlen=log_interval),
        "student_stuck_ratio": deque(maxlen=log_interval),
        "action_disagreement_mean": deque(maxlen=log_interval),
        "action_disagreement_p95": deque(maxlen=log_interval),
        "action_disagreement_joint_p99": deque(maxlen=log_interval),
        "student_action_guard_ratio": deque(maxlen=log_interval),
        "student_action_guard_margin": deque(maxlen=log_interval),
        "teacher_rescue_ratio": deque(maxlen=log_interval),
        "pure_student_episode_count": deque(maxlen=log_interval),
        "pure_student_episode_reward": deque(maxlen=log_interval),
        "pure_student_episode_length": deque(maxlen=log_interval),
        "pure_student_episode_failure_rate": deque(maxlen=log_interval),
        "pure_student_episode_timeout_rate": deque(maxlen=log_interval),
        "student_platform_score_count": deque(maxlen=log_interval),
        "student_platform_total_score_sum": deque(maxlen=log_interval),
        "student_platform_time_score_sum": deque(maxlen=log_interval),
        "student_platform_pose_score_sum": deque(maxlen=log_interval),
        "student_platform_energy_score_sum": deque(maxlen=log_interval),
        "student_platform_collector_reachable": deque(maxlen=log_interval),
        "student_platform_delta_valid": deque(maxlen=log_interval),
    }
    metric_windows = {
        key: deque(window, maxlen=metric_window_capacity)
        for key, window in metric_windows.items()
    }
    for key, value in initial_aug_metrics.items():
        if key in metric_windows:
            metric_windows[key].append(value)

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
    for iteration in range(max_iterations):
        global_iteration = iteration_offset + iteration
        algorithm.current_iteration = global_iteration
        ep_start = time.time()
        if dagger_training:
            schedule_iteration = (
                iteration if dagger_schedule_from_resume else global_iteration
            )
            if schedule_iteration < dagger_warmup_iterations:
                scheduled_student_drive_ratio = 0.0
            else:
                dagger_iteration = schedule_iteration - dagger_warmup_iterations
                progress = min(1.0, dagger_iteration / dagger_ramp_iterations)
                scheduled_student_drive_ratio = dagger_start_ratio + (
                    dagger_end_ratio - dagger_start_ratio
                ) * progress
        else:
            scheduled_student_drive_ratio = float(student_drive)
        student_drive_ratio = competence_gate.apply(
            scheduled_student_drive_ratio
        )
        student_action_guard_margin = competence_gate.action_guard_margin(
            student_action_guard_min_margin,
            student_action_guard_max_margin,
        )

        sequence_obs_frames = []
        sequence_done_frames = []
        state_rebuild_obs_frames = deque(maxlen=state_rebuild_steps)
        state_rebuild_done_frames = deque(maxlen=state_rebuild_steps)
        replay_env_ids = None
        replay_initial_hidden = None
        if sequence_training:
            replay_env_ids = _select_sequence_replay_env_ids(
                drive_scheduler,
                agent.num_envs,
                sequence_replay_envs,
                agent.device,
            )
            # Replay must start from the same recurrent state that produced the
            # collected frames, rather than from an artificial zero state.
            replay_initial_hidden = algorithm.snapshot_student_rollout_state(
                replay_env_ids
            )
            replay_student = drive_scheduler.student.index_select(
                0, replay_env_ids
            )
            replay_pure = drive_scheduler.score_eval_mask.index_select(
                0, replay_env_ids
            )
            metric_windows["sequence_replay_student_ratio"].append(
                replay_student.float().mean().item()
            )
            metric_windows["sequence_replay_pure_ratio"].append(
                replay_pure.float().mean().item()
            )
        metric_windows["student_drive_target_ratio"].append(
            float(scheduled_student_drive_ratio)
        )
        for key, value in competence_gate.metrics().items():
            metric_windows[key].append(value)

        for _step in range(num_steps_per_env):
            if sequence_training:
                # Store exactly what the frozen student saw. Float16 keeps a
                # 64-frame replay small while preserving normalized depth.
                sequence_obs_frames.append(
                    obs.index_select(0, replay_env_ids)
                    .detach()
                    .to(device="cpu", dtype=torch.float16)
                )
                state_rebuild_obs_frames.append(
                    obs.detach().to(device="cpu", dtype=torch.float16)
                )
            obs, step_metrics, dones = _lbc_step(
                env,
                agent,
                algorithm,
                obs,
                student_drive=student_drive,
                dagger_training=dagger_training,
                student_drive_ratio=student_drive_ratio,
                drive_scheduler=drive_scheduler,
                sensor_augmenter=sensor_augmenter,
                rollout_audit=rollout_audit,
                stuck_command_threshold=stuck_command_threshold,
                stuck_speed_threshold=stuck_speed_threshold,
                online_dagger_updates=not sequence_training,
                student_action_guard_enabled=student_action_guard_enabled,
                student_action_guard_margin=student_action_guard_margin,
            )
            competence_gate.observe(step_metrics)
            step_metrics.update(competence_gate.metrics())
            if sequence_training:
                sequence_done_frames.append(
                    dones.index_select(0, replay_env_ids).detach().to("cpu")
                )
                state_rebuild_done_frames.append(dones.detach().to("cpu"))
            for key, window in metric_windows.items():
                if sequence_training and key in {
                    "grad_norm",
                    "total_loss",
                    "mse_loss",
                    "l2_distance",
                    "action_mse_loss",
                    "cosine_loss",
                    "temporal_loss",
                    "action_bound_loss",
                    "action_slew_loss",
                    "action_tail_loss",
                    "action_overshoot_loss",
                    "cos_sim",
                    "student_std",
                    "teacher_std",
                }:
                    continue
                if key in step_metrics:
                    window.append(step_metrics[key])

        if sequence_training:
            replay_obs = torch.stack(sequence_obs_frames, dim=1)
            replay_dones = torch.stack(sequence_done_frames, dim=1).bool()
            for _epoch in range(sequence_epochs):
                replay_hidden = (
                    None
                    if replay_initial_hidden is None
                    else tuple(state.clone() for state in replay_initial_hidden)
                )
                algorithm.begin_sequence_update()
                chunk_metrics = []
                for start in range(0, num_steps_per_env, tbptt_steps):
                    end = min(start + tbptt_steps, num_steps_per_env)
                    chunk_obs = replay_obs[:, start:end].to(
                        device=agent.device,
                        dtype=torch.float32,
                    )
                    chunk_dones = replay_dones[:, start:end].to(agent.device)
                    update_metrics, replay_hidden = algorithm.accumulate_sequence_chunk(
                        chunk_obs,
                        chunk_dones,
                        hidden_state=replay_hidden,
                        loss_scale=float(end - start) / float(num_steps_per_env),
                    )
                    chunk_metrics.append(update_metrics)
                    if replay_hidden is not None:
                        keep = (~chunk_dones[:, -1]).to(
                            replay_hidden[0].dtype
                        ).view(1, -1, 1)
                        replay_hidden = tuple(
                            state.detach() * keep for state in replay_hidden
                        )
                grad_norm = algorithm.finish_sequence_update()
                for key, window in metric_windows.items():
                    values = [
                        metrics[key] for metrics in chunk_metrics if key in metrics
                    ]
                    if values:
                        window.append(sum(values) / len(values))
                metric_windows["grad_norm"].append(grad_norm)

            # Recompute the live state with the updated encoder. A hard zero
            # reset in the middle of an episode creates a train/deploy mismatch.
            rebuild_obs = torch.stack(list(state_rebuild_obs_frames), dim=1).to(
                device=agent.device,
                dtype=torch.float32,
            )
            rebuild_dones = torch.stack(
                list(state_rebuild_done_frames), dim=1
            ).bool().to(agent.device)
            algorithm.rebuild_student_rollout_state(rebuild_obs, rebuild_dones)
            agent.learn(list_sample_data=None)

        # LR scheduler 步进
        if lr_scheduler is not None:
            lr_scheduler.step()

        # 日志
        if (iteration + 1) % log_interval == 0 or iteration == 0:

            def _avg(buf):
                return sum(buf) / max(1, len(buf))

            def _sum(buf):
                return sum(buf)

            cur_lr = algorithm.optimizer.param_groups[0]["lr"]
            dt = time.time() - ep_start

            mean_total_loss = _avg(metric_windows["total_loss"])
            mean_mse = _avg(metric_windows["mse_loss"])
            mean_l2 = _avg(metric_windows["l2_distance"])
            mean_action_mse = _avg(metric_windows["action_mse_loss"])
            mean_cosine_loss = _avg(metric_windows["cosine_loss"])
            mean_temporal = _avg(metric_windows["temporal_loss"])
            mean_action_bound = _avg(metric_windows["action_bound_loss"])
            mean_action_slew = _avg(metric_windows["action_slew_loss"])
            mean_action_tail = _avg(metric_windows["action_tail_loss"])
            mean_action_overshoot = _avg(
                metric_windows["action_overshoot_loss"]
            )
            mean_cos = _avg(metric_windows["cos_sim"])
            mean_s_std = _avg(metric_windows["student_std"])
            mean_t_std = _avg(metric_windows["teacher_std"])
            mean_grad = _avg(metric_windows["grad_norm"])
            mean_drive_ratio = _avg(metric_windows["student_drive_ratio"])
            mean_drive_target = _avg(
                metric_windows["student_drive_target_ratio"]
            )
            mean_drive_cap = _avg(
                metric_windows["student_drive_competence_cap"]
            )
            mean_readiness = _avg(
                metric_windows["student_closed_loop_readiness"]
            )
            mean_failure_ema = _avg(metric_windows["student_failure_ema"])
            mean_action_tail_ema = _avg(
                metric_windows["student_action_tail_ema"]
            )
            mean_replay_student = _avg(
                metric_windows["sequence_replay_student_ratio"]
            )
            mean_replay_pure = _avg(
                metric_windows["sequence_replay_pure_ratio"]
            )
            mean_depth_stale = _avg(metric_windows["depth_stale_ratio"])
            mean_depth_zero = _avg(metric_windows["depth_zero_ratio"])
            mean_depth_block = _avg(metric_windows["depth_block_ratio"])
            mean_depth_invalid = _avg(metric_windows["depth_invalid_ratio"])
            mean_uwb_jump = _avg(metric_windows["uwb_jump_ratio"])
            mean_uwb_stale = _avg(metric_windows["uwb_stale_ratio"])
            mean_uwb_dropout = _avg(metric_windows["uwb_dropout_ratio"])
            mean_uwb_hold = _avg(metric_windows["uwb_hold_ratio"])
            mean_cmd_vx = _avg(metric_windows["uwb_cmd_vx"])
            mean_cmd_abs_wz = _avg(metric_windows["uwb_cmd_abs_wz"])
            mean_hidden_norm = _avg(metric_windows["lstm_hidden_norm"])
            mean_cell_norm = _avg(metric_windows["lstm_cell_norm"])
            mean_student_action = _avg(metric_windows["student_action_abs"])
            max_student_action = max(
                metric_windows["student_action_max"], default=0.0
            )
            mean_teacher_action = _avg(metric_windows["teacher_action_abs"])
            mean_closed_loop_reward = _avg(metric_windows["closed_loop_reward"])
            mean_student_reward = _avg(metric_windows["student_closed_loop_reward"])
            mean_student_failure = _avg(metric_windows["student_failure_rate"])
            mean_student_timeout = _avg(metric_windows["student_timeout_rate"])
            mean_goal_progress = _avg(metric_windows["goal_progress_m"])
            mean_student_stuck = _avg(metric_windows["student_stuck_ratio"])
            mean_action_disagreement = _avg(
                metric_windows["action_disagreement_mean"]
            )
            p95_action_disagreement = _avg(
                metric_windows["action_disagreement_p95"]
            )
            p99_joint_action_disagreement = _avg(
                metric_windows["action_disagreement_joint_p99"]
            )
            mean_action_guard_ratio = _avg(
                metric_windows["student_action_guard_ratio"]
            )
            mean_action_guard_margin = _avg(
                metric_windows["student_action_guard_margin"]
            )
            mean_teacher_rescue = _avg(metric_windows["teacher_rescue_ratio"])
            pure_episode_count = sum(metric_windows["pure_student_episode_count"])
            mean_pure_episode_reward = _avg(
                metric_windows["pure_student_episode_reward"]
            )
            mean_pure_episode_length = _avg(
                metric_windows["pure_student_episode_length"]
            )
            mean_pure_episode_failure = _avg(
                metric_windows["pure_student_episode_failure_rate"]
            )
            mean_pure_episode_timeout = _avg(
                metric_windows["pure_student_episode_timeout_rate"]
            )
            platform_score_count = _sum(
                metric_windows["student_platform_score_count"]
            )
            platform_score_available = platform_score_count > 0.0
            platform_denominator = (
                platform_score_count if platform_score_available else 1.0
            )
            # No sample is represented by count=0.  Do not draw a fabricated
            # -1 "student score", which previously looked like a real failure.
            platform_total_score = (
                _sum(metric_windows["student_platform_total_score_sum"])
                / platform_denominator
                if platform_score_available
                else 0.0
            )
            platform_time_score = (
                _sum(metric_windows["student_platform_time_score_sum"])
                / platform_denominator
                if platform_score_available
                else 0.0
            )
            platform_pose_score = (
                _sum(metric_windows["student_platform_pose_score_sum"])
                / platform_denominator
                if platform_score_available
                else 0.0
            )
            platform_energy_score = (
                _sum(metric_windows["student_platform_energy_score_sum"])
                / platform_denominator
                if platform_score_available
                else 0.0
            )
            platform_collector_reachable = max(
                metric_windows["student_platform_collector_reachable"],
                default=0.0,
            )
            platform_delta_valid = max(
                metric_windows["student_platform_delta_valid"],
                default=0.0,
            )
            # angle_deg: 学生/教师 latent 的夹角（度）。两侧均 L2-normed，
            # 故 mse ≡ 2(1-cos)，真正可读指标是角度，越小越贴合。
            angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
            logger.info(
                f"[LBC-Loco] local_iter={iteration+1}/{max_iterations}  "
                f"global_iter={global_iteration+1}  "
                f"angle={angle_deg:.2f}deg  cos={mean_cos:.4f}  "
                f"loss={mean_total_loss:.5f} latent_mse={mean_mse:.5f}  "
                f"action_mse={mean_action_mse:.5f} cos_loss={mean_cosine_loss:.5f} "
                f"l2={mean_l2:.4f}  "
                f"temporal={mean_temporal:.5f}  "
                f"action_bound={mean_action_bound:.5f} action_slew={mean_action_slew:.5f} "
                f"tail={mean_action_tail:.5f} overshoot={mean_action_overshoot:.5f}  "
                f"s_lat_bstd={mean_s_std:.4f}  t_lat_bstd={mean_t_std:.4f}  "
                f"grad={mean_grad:.3f}  lr={cur_lr:.2e}  "
                f"student_drive={mean_drive_ratio:.3f}"
                f"(schedule={mean_drive_target:.3f}, cap={mean_drive_cap:.3f}, "
                f"ready={mean_readiness:.3f}) "
                f"replay_student/pure={mean_replay_student:.3f}/"
                f"{mean_replay_pure:.3f}  "
                f"depth_invalid={mean_depth_invalid:.3f} "
                f"depth_stale={mean_depth_stale:.3f} depth_zero={mean_depth_zero:.3f} "
                f"depth_block={mean_depth_block:.3f}  "
                f"uwb_jump={mean_uwb_jump:.3f} uwb_stale={mean_uwb_stale:.3f} "
                f"uwb_drop={mean_uwb_dropout:.3f}  "
                f"uwb_hold={mean_uwb_hold:.3f}  "
                f"cmd_vx={mean_cmd_vx:.3f} cmd_abs_wz={mean_cmd_abs_wz:.3f}  "
                f"lstm_h={mean_hidden_norm:.3f} lstm_c={mean_cell_norm:.3f}  "
                f"action_s/t={mean_student_action:.3f}/{mean_teacher_action:.3f} "
                f"action_s_max={max_student_action:.3f}  "
                f"student_reward={mean_student_reward:.3f} "
                f"student_fail/timeout={mean_student_failure:.3f}/"
                f"{mean_student_timeout:.3f} "
                f"progress={mean_goal_progress:.4f}m "
                f"stuck/rescue={mean_student_stuck:.3f}/{mean_teacher_rescue:.3f} "
                f"action_gap={mean_action_disagreement:.4f}"
                f"(env_p95={p95_action_disagreement:.4f}, "
                f"joint_p99={p99_joint_action_disagreement:.4f})  "
                f"pure_student_eps={pure_episode_count:.0f} "
                f"reward/steps/fail/timeout={mean_pure_episode_reward:.3f}/"
                f"{mean_pure_episode_length:.1f}/"
                f"{mean_pure_episode_failure:.3f}/{mean_pure_episode_timeout:.3f} "
                f"platform_score={platform_total_score:.2f}"
                f"(n={platform_score_count:.0f}, collector="
                f"{platform_collector_reachable:.0f}, valid={platform_delta_valid:.0f}) "
                f"total_steps={algorithm.total_steps}  iter_time={dt:.2f}s"
            )
            if monitor is not None:
                try:
                    monitor.put_data(
                        {
                            os.getpid(): {
                                "lbc_iteration": global_iteration + 1,
                                "lbc_angle_deg": angle_deg,
                                "lbc_cos_sim": mean_cos,
                                "lbc_total_loss": mean_total_loss,
                                "lbc_distill_loss": mean_mse,
                                "lbc_l2_distance": mean_l2,
                                "lbc_action_mse": mean_action_mse,
                                "lbc_cosine_loss": mean_cosine_loss,
                                "lbc_temporal_loss": mean_temporal,
                                "lbc_action_bound_loss": mean_action_bound,
                                "lbc_action_slew_loss": mean_action_slew,
                                "lbc_action_tail_loss": mean_action_tail,
                                "lbc_action_overshoot_loss": mean_action_overshoot,
                                "lbc_student_std": mean_s_std,
                                "lbc_teacher_std": mean_t_std,
                                "lbc_grad_norm": mean_grad,
                                "lbc_total_steps": algorithm.total_steps,
                                "lbc_student_drive": mean_drive_ratio,
                                "lbc_student_drive_target": mean_drive_target,
                                "lbc_student_drive_competence_cap": mean_drive_cap,
                                "lbc_student_closed_loop_readiness": mean_readiness,
                                "lbc_student_failure_ema": mean_failure_ema,
                                "lbc_student_action_tail_ema": mean_action_tail_ema,
                                "lbc_sequence_replay_student_ratio": mean_replay_student,
                                "lbc_sequence_replay_pure_ratio": mean_replay_pure,
                                "lbc_depth_invalid": mean_depth_invalid,
                                "lbc_depth_stale": mean_depth_stale,
                                "lbc_depth_zero": mean_depth_zero,
                                "lbc_depth_block": mean_depth_block,
                                "lbc_uwb_jump": mean_uwb_jump,
                                "lbc_uwb_stale": mean_uwb_stale,
                                "lbc_uwb_dropout": mean_uwb_dropout,
                                "lbc_uwb_hold": mean_uwb_hold,
                                "lbc_uwb_cmd_vx": mean_cmd_vx,
                                "lbc_uwb_cmd_abs_wz": mean_cmd_abs_wz,
                                "lbc_lstm_hidden_norm": mean_hidden_norm,
                                "lbc_lstm_cell_norm": mean_cell_norm,
                                "lbc_student_action_abs": mean_student_action,
                                "lbc_student_action_max": max_student_action,
                                "lbc_teacher_action_abs": mean_teacher_action,
                                "lbc_closed_loop_reward": mean_closed_loop_reward,
                                "lbc_student_closed_loop_reward": mean_student_reward,
                                "lbc_student_failure_rate": mean_student_failure,
                                "lbc_student_timeout_rate": mean_student_timeout,
                                "lbc_goal_progress_m": mean_goal_progress,
                                "lbc_student_stuck_ratio": mean_student_stuck,
                                "lbc_action_disagreement_mean": mean_action_disagreement,
                                "lbc_action_disagreement_p95": p95_action_disagreement,
                                "lbc_action_disagreement_joint_p99": p99_joint_action_disagreement,
                                "lbc_student_action_guard_ratio": mean_action_guard_ratio,
                                "lbc_student_action_guard_margin": mean_action_guard_margin,
                                "lbc_teacher_rescue_ratio": mean_teacher_rescue,
                                "lbc_pure_student_episode_count": pure_episode_count,
                                "lbc_pure_student_episode_reward": mean_pure_episode_reward,
                                "lbc_pure_student_episode_length": mean_pure_episode_length,
                                "lbc_pure_student_episode_failure_rate": mean_pure_episode_failure,
                                "lbc_pure_student_episode_timeout_rate": mean_pure_episode_timeout,
                                "lbc_student_platform_score_count": platform_score_count,
                                "lbc_student_platform_total_score": platform_total_score,
                                "lbc_student_platform_time_score": platform_time_score,
                                "lbc_student_platform_pose_score": platform_pose_score,
                                "lbc_student_platform_energy_score": platform_energy_score,
                                "lbc_student_platform_collector_reachable": platform_collector_reachable,
                                "lbc_student_platform_delta_valid": platform_delta_valid,
                            }
                        }
                    )
                except Exception as e:
                    logger.warning(f"[LBC-Loco] monitor.put_data failed: {e}")
            # Each point now covers exactly one reporting interval.
            for window in metric_windows.values():
                window.clear()

        # Save whenever weights are being updated (teacher-drive or DAgger).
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
                save_id = str(global_iteration + 1)
                if last_save_iter != iteration + 1:
                    agent.save_model(id=save_id)
                    last_save_iter = iteration + 1
                while time.time() >= next_save_time:
                    next_save_time += save_time_interval_seconds

    # 最终保存（仅训练模式）
    if training_enabled:
        agent.save_model(id=str(algorithm.current_iteration + 1))
    total_time = time.time() - loop_start
    logger.info(
        f"[LBC-Loco] "
        f"{'Sequence training' if sequence_training else ('DAgger training' if dagger_training else ('Training' if training_enabled else 'Student-drive eval'))} "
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
    sensor_augmenter=None,
    rollout_audit=None,
    stuck_command_threshold=0.12,
    stuck_speed_threshold=0.07,
    online_dagger_updates=True,
    student_action_guard_enabled=False,
    student_action_guard_margin=0.35,
):
    """LBC 单步。按 student_drive 分发教师/学生驱动 env，update 返回 metrics。"""
    device = agent.device

    # 1. 选择驱动源
    if dagger_training:
        if online_dagger_updates:
            teacher_actions, student_actions, step_metrics = (
                algorithm.update_dagger_step(obs)
            )
        else:
            teacher_actions, student_actions, step_metrics = (
                algorithm.evaluate_dagger_step(obs)
            )
        use_student = (
            drive_scheduler.sample(student_drive_ratio)
            if drive_scheduler is not None
            else torch.rand(student_actions.shape[0], 1, device=device)
            < student_drive_ratio
        )
        student_actions_for_env = student_actions
        guard_applied = torch.zeros_like(use_student, dtype=torch.bool)
        if student_action_guard_enabled:
            margin = max(0.0, float(student_action_guard_margin))
            guarded = teacher_actions + torch.clamp(
                student_actions - teacher_actions,
                min=-margin,
                max=margin,
            )
            # Dedicated evaluation lanes must remain raw student policy. They
            # provide an honest deployment-equivalent failure signal, while
            # guarded training lanes stay recoverable and teach the tail away.
            score_eval_mask = (
                drive_scheduler.score_eval_mask.view(-1, 1)
                if drive_scheduler is not None
                else torch.zeros_like(use_student, dtype=torch.bool)
            )
            guard_applied = use_student & ~score_eval_mask
            student_actions_for_env = torch.where(
                score_eval_mask, student_actions, guarded
            )
        actions = torch.where(
            use_student, student_actions_for_env, teacher_actions
        )
        step_metrics["student_drive_ratio"] = use_student.float().mean().item()
        step_metrics["student_action_abs"] = student_actions.abs().mean().item()
        step_metrics["student_action_max"] = student_actions.abs().max().item()
        step_metrics["teacher_action_abs"] = teacher_actions.abs().mean().item()
        action_gap = (student_actions - teacher_actions).abs().mean(dim=-1)
        joint_action_gap = (student_actions - teacher_actions).abs().reshape(-1)
        step_metrics["action_disagreement_mean"] = action_gap.mean().item()
        step_metrics["action_disagreement_p95"] = torch.quantile(
            action_gap.float(), 0.95
        ).item()
        step_metrics["action_disagreement_joint_p99"] = torch.quantile(
            joint_action_gap.float(), 0.99
        ).item()
        step_metrics["student_action_guard_ratio"] = (
            guard_applied.float().mean().item()
        )
        step_metrics["student_action_guard_margin"] = float(
            student_action_guard_margin
        )
        if online_dagger_updates:
            agent.learn(list_sample_data=None)
    elif student_drive:
        # One student forward supplies both the action and metrics, so the LSTM
        # hidden state advances exactly once per environment frame.
        actions, step_metrics = algorithm.evaluate_student_step(obs)
        step_metrics["student_drive_ratio"] = 1.0
        step_metrics["student_action_abs"] = actions.abs().mean().item()
        step_metrics["student_action_max"] = actions.abs().max().item()
    else:
        actions = algorithm.act_teacher(obs)
        step_metrics = algorithm.update(obs)
        step_metrics["student_drive_ratio"] = 0.0
        step_metrics["teacher_action_abs"] = actions.abs().mean().item()
        agent.learn(list_sample_data=None)
    actions_clipped = torch.clip(actions, -6.0, 6.0).to(device)

    # Snapshot before stepping: platform scorers append completed episode
    # scores inside env.step.  Without the pre-step cursor, those values cannot
    # be attributed honestly to pure-student episodes.
    platform_score_snapshot = snapshot_platform_scores(env)
    step_metrics["student_platform_collector_reachable"] = float(
        platform_score_snapshot is not None
    )

    # 3. env.step
    step_data = env.step(actions_clipped)
    if step_data is None:
        raise RuntimeError("[LBC] env.step returned None")

    frame_no, next_obs, rewards, terminated, truncated, (infos, privileged_obs) = step_data
    next_obs = torch.as_tensor(next_obs).to(device)
    rewards = torch.as_tensor(rewards, device=device).float().view(-1)
    terminated = torch.as_tensor(terminated, device=device).bool().view(-1)
    truncated = torch.as_tensor(truncated, device=device).bool().view(-1)
    step_metrics["closed_loop_reward"] = rewards.mean().item()

    # 4. LSTM 隐状态管理
    dones = torch.logical_or(
        terminated,
        truncated,
    ).view(-1)
    if dagger_training:
        student_mask = use_student.bool().view(-1)
    elif student_drive:
        student_mask = torch.ones(agent.num_envs, dtype=torch.bool, device=device)
    else:
        student_mask = torch.zeros(agent.num_envs, dtype=torch.bool, device=device)

    if student_mask.any():
        step_metrics["student_closed_loop_reward"] = (
            rewards[student_mask].mean().item()
        )
        step_metrics["student_failure_rate"] = (
            terminated[student_mask].float().mean().item()
        )
        step_metrics["student_timeout_rate"] = (
            truncated[student_mask].float().mean().item()
        )
    else:
        step_metrics["student_closed_loop_reward"] = 0.0
        step_metrics["student_failure_rate"] = 0.0
        step_metrics["student_timeout_rate"] = 0.0

    # Episode-level closed-loop metrics are only honest when the teacher has
    # never controlled that episode.  A teacher rescue makes the whole episode
    # ineligible instead of letting its later score masquerade as student score.
    pure_done_for_score = torch.zeros_like(dones)
    if rollout_audit is not None:
        teacher_touched = rollout_audit["teacher_touched"]
        episode_reward = rollout_audit["episode_reward"]
        episode_steps = rollout_audit["episode_steps"]
        teacher_touched.logical_or_(~student_mask)
        episode_reward.add_(rewards)
        episode_steps.add_(1)
        pure_done = dones & ~teacher_touched
        pure_done_for_score = pure_done
        pure_count = int(pure_done.sum().item())
        step_metrics["pure_student_episode_count"] = float(pure_count)
        if pure_count:
            step_metrics["pure_student_episode_reward"] = (
                episode_reward[pure_done].mean().item()
            )
            step_metrics["pure_student_episode_length"] = (
                episode_steps[pure_done].float().mean().item()
            )
            step_metrics["pure_student_episode_failure_rate"] = (
                terminated[pure_done].float().mean().item()
            )
            step_metrics["pure_student_episode_timeout_rate"] = (
                truncated[pure_done].float().mean().item()
            )
        if dones.any():
            teacher_touched[dones] = False
            episode_reward[dones] = 0.0
            episode_steps[dones] = 0

    score_delta = collect_pure_student_score_delta(
        platform_score_snapshot,
        dones,
        pure_done_for_score,
    )
    info_score_delta, info_collector_reachable = collect_pure_student_scores_from_infos(
        infos,
        dones,
        pure_done_for_score,
    )
    if not score_delta and info_score_delta:
        score_delta = info_score_delta
    step_metrics["student_platform_collector_reachable"] = float(
        platform_score_snapshot is not None or info_collector_reachable
    )
    step_metrics["student_platform_delta_valid"] = float(bool(score_delta))
    step_metrics.update(score_delta)

    # Observation layout starts with proprioception. Base planar velocity is
    # [0:2], commanded forward velocity is index 6, and goal distance is the
    # third goal feature after proprio + height scan.
    planar_speed = obs[:, 0:2].float().norm(dim=-1)
    commanded_forward = obs[:, 6].float().abs()
    stuck = (
        (commanded_forward > float(stuck_command_threshold))
        & (planar_speed < float(stuck_speed_threshold))
        & ~dones
    )
    step_metrics["student_stuck_ratio"] = (
        (stuck & student_mask).float().sum()
        / student_mask.float().sum().clamp_min(1.0)
    ).item()

    if drive_scheduler is not None:
        rescue = drive_scheduler.observe_stuck(student_mask, stuck)
        step_metrics["teacher_rescue_ratio"] = rescue.float().mean().item()
    else:
        step_metrics["teacher_rescue_ratio"] = 0.0
    if dones.any():
        algorithm.reset_student_hidden_states(dones)

    if drive_scheduler is not None:
        drive_scheduler.reset(dones)
    if sensor_augmenter is not None:
        sensor_augmenter.reset(dones)
        next_obs, aug_metrics = sensor_augmenter.apply(next_obs)
        step_metrics.update(aug_metrics)

    goal_start = int(algorithm.proprio_dim + algorithm.scan_dim)
    if next_obs.shape[1] >= goal_start + 3:
        old_distance = obs[:, goal_start + 2].float() * 20.0
        new_distance = next_obs[:, goal_start + 2].float() * 20.0
        delta = old_distance - new_distance
        valid_progress = student_mask & ~dones & (delta.abs() < 0.75)
        step_metrics["goal_progress_m"] = (
            delta[valid_progress].mean().item() if valid_progress.any() else 0.0
        )
    else:
        step_metrics["goal_progress_m"] = 0.0

    hidden_metrics = algorithm.student_hidden_state_metrics()
    step_metrics.update(hidden_metrics)

    return next_obs, step_metrics, dones
