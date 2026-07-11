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
import signal
import threading
import time
from collections import deque

import torch

from agent_ppo.conf.conf import Config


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
    agent._lbc_usr_conf = usr_conf
    section = stage.name  # "lbc_loco"
    lbc_conf = usr_conf.get(section, {}) if isinstance(usr_conf, dict) else {}

    max_iterations = int(lbc_conf.get("max_iterations", stage.max_iterations))
    log_interval = int(lbc_conf.get("log_interval", stage.log_interval))
    save_interval = int(lbc_conf.get("save_interval", stage.model_save_interval))
    monitor_interval_s = float(lbc_conf.get("monitor_interval_s", 60.0))
    num_steps_per_env = int(lbc_conf.get("num_steps_per_env", stage.num_steps_per_env))
    direct_save = bool(lbc_conf.get("direct_save", False))
    monitor_enabled = monitor is not None and bool(lbc_conf.get("monitor_enabled", False))

    student_drive = bool(lbc_conf.get("student_drive", False))
    dagger_enabled = bool(lbc_conf.get("dagger_enabled", False)) and not student_drive
    dagger_start_ratio = float(lbc_conf.get("dagger_start_ratio", 0.1))
    dagger_end_ratio = float(lbc_conf.get("dagger_end_ratio", 1.0))
    dagger_ramp_iterations = max(1, int(lbc_conf.get("dagger_ramp_iterations", 100000)))
    dagger_start_ratio = min(max(dagger_start_ratio, 0.0), 1.0)
    dagger_end_ratio = min(max(dagger_end_ratio, dagger_start_ratio), 1.0)
    if "scan_loss_weight" in lbc_conf:
        algorithm.scan_loss_weight = float(lbc_conf["scan_loss_weight"])
    if "action_loss_weight" in lbc_conf:
        algorithm.action_loss_weight = float(lbc_conf["action_loss_weight"])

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
    unlimited_iterations = max_iterations <= 0

    lr_scheduler = None
    if not student_drive:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            algorithm.optimizer,
            T_max=max(max_iterations, 100000),
            eta_min=lr_min,
        )

    logger.info(
        f"[LBC-Loco] Start: "
        f"max_iterations={'unlimited' if unlimited_iterations else max_iterations}, "
        f"log_interval={log_interval}, "
        f"save_interval={save_interval} iterations, "
        f"direct_save={direct_save}, "
        f"monitor_enabled={monitor_enabled}, monitor_interval_s={monitor_interval_s:.1f}, "
        f"num_steps_per_env={num_steps_per_env}, "
        f"student_drive={student_drive}, "
        f"dagger_enabled={dagger_enabled}, "
        f"dagger_ratio={dagger_start_ratio:.2f}->{dagger_end_ratio:.2f} "
        f"over {dagger_ramp_iterations} iterations, "
        f"scan_loss_weight={getattr(algorithm, 'scan_loss_weight', 1.0):.3f}, "
        f"action_loss_weight={getattr(algorithm, 'action_loss_weight', 0.0):.3f}, "
        f"init_lr={algorithm.optimizer.param_groups[0]['lr']:.2e}, "
        f"lr_scheduler={f'cosine(eta_min={lr_min:.0e})' if lr_scheduler else 'none'}"
    )

    logger.info("[LBC-Loco] env.reset begin")
    data = env.reset(usr_conf)
    if data is None:
        raise RuntimeError("[LBC] env.reset returned None, check env configuration.")
    obs, _critic_obs = data
    obs = torch.as_tensor(obs).to(agent.device)
    obs = _apply_phase_command_obs(obs, usr_conf)
    logger.info(f"[LBC-Loco] env.reset ok, obs_shape={tuple(obs.shape)}")

    # 初始化 LSTM 隐状态
    if hasattr(algorithm.vision_encoder, "reset_hidden_state"):
        algorithm.vision_encoder.reset_hidden_state(batch_size=agent.num_envs, device=agent.device)

    if student_drive:
        algorithm.eval_mode()
    else:
        algorithm.train_mode()

    # 指标 windows
    metric_windows = {
        "distill_loss": deque(maxlen=log_interval),
        "grad_norm": deque(maxlen=log_interval),
        "mse_loss": deque(maxlen=log_interval),
        "action_mse": deque(maxlen=log_interval),
        "l2_distance": deque(maxlen=log_interval),
        "cos_sim": deque(maxlen=log_interval),
        "student_std": deque(maxlen=log_interval),
        "teacher_std": deque(maxlen=log_interval),
    }

    loop_start = time.time()
    last_monitor_time = 0.0
    iteration = 0

    # Save the in-memory student before the platform packages files on release.
    # Chain the framework's existing SIGTERM handler so normal cleanup still runs.
    previous_sigterm_handler = None
    sigterm_save_done = False

    def _save_before_sigterm(signum, frame):
        nonlocal sigterm_save_done
        if direct_save and not student_drive and not sigterm_save_done:
            sigterm_save_done = True
            try:
                save_id = str(max(1, iteration + 1))
                agent.save_model(id=save_id)
                logger.info(
                    f"[LBC-Loco] platform release: final model save requested id={save_id}"
                )
            except Exception as exc:
                logger.exception(f"[LBC-Loco] platform release save failed: {exc}")

        if callable(previous_sigterm_handler):
            previous_sigterm_handler(signum, frame)
        else:
            raise SystemExit(0)

    if threading.current_thread() is threading.main_thread():
        previous_sigterm_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _save_before_sigterm)

    # Main loop. max_iterations <= 0 means platform-controlled training length.
    while unlimited_iterations or iteration < max_iterations:
        algorithm.current_iteration = iteration
        if dagger_enabled:
            dagger_progress = min(1.0, iteration / dagger_ramp_iterations)
            student_action_ratio = dagger_start_ratio + (
                dagger_end_ratio - dagger_start_ratio
            ) * dagger_progress
        else:
            student_action_ratio = 1.0 if student_drive else 0.0
        ep_start = time.time()
        if iteration == 0 or (iteration + 1) % log_interval == 0:
            logger.info(f"[LBC-Loco] iter={iteration+1} collect/update begin")

        for _step in range(num_steps_per_env):
            step_start = time.time()
            obs, step_metrics = _lbc_step(
                env,
                agent,
                algorithm,
                obs,
                student_drive=student_drive,
                dagger_enabled=dagger_enabled,
                student_action_ratio=student_action_ratio,
            )
            if iteration == 0 or (iteration + 1) % log_interval == 0:
                logger.info(
                    f"[LBC-Loco] iter={iteration+1} step={_step+1}/{num_steps_per_env} "
                    f"done in {time.time() - step_start:.2f}s"
                )
            for key, window in metric_windows.items():
                if key in step_metrics:
                    window.append(step_metrics[key])

        # LR scheduler 步进
        if lr_scheduler is not None:
            lr_scheduler.step()

        # 日志
        if (iteration + 1) % log_interval == 0 or iteration == 0:

            def _avg(buf):
                return sum(buf) / max(1, len(buf))

            cur_lr = algorithm.optimizer.param_groups[0]["lr"]
            dt = time.time() - ep_start

            mean_mse = _avg(metric_windows["mse_loss"])
            mean_distill = _avg(metric_windows["distill_loss"])
            mean_action_mse = _avg(metric_windows["action_mse"])
            mean_l2 = _avg(metric_windows["l2_distance"])
            mean_cos = _avg(metric_windows["cos_sim"])
            mean_s_std = _avg(metric_windows["student_std"])
            mean_t_std = _avg(metric_windows["teacher_std"])
            mean_grad = _avg(metric_windows["grad_norm"])
            # angle_deg: 学生/教师 latent 的夹角（度）。两侧均 L2-normed，
            # 故 mse ≡ 2(1-cos)，真正可读指标是角度，越小越贴合。
            angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
            logger.info(
                f"[LBC-Loco] iter={iteration+1}/{'unlimited' if unlimited_iterations else max_iterations}  "
                f"angle={angle_deg:.2f}deg  cos={mean_cos:.4f}  "
                f"loss={mean_distill:.5f}  mse={mean_mse:.5f}  "
                f"action_mse={mean_action_mse:.5f}  l2={mean_l2:.4f}  "
                f"s_lat_bstd={mean_s_std:.4f}  t_lat_bstd={mean_t_std:.4f}  "
                f"grad={mean_grad:.3f}  lr={cur_lr:.2e}  "
                f"student_drive_ratio={student_action_ratio:.3f}  "
                f"total_steps={algorithm.total_steps}  iter_time={dt:.2f}s"
            )
            now = time.time()
            if monitor_enabled and now - last_monitor_time >= monitor_interval_s:
                try:
                    monitor.put_data(
                        {
                            os.getpid(): {
                                "lbc_iteration": iteration + 1,
                                "lbc_angle_deg": angle_deg,
                                "lbc_cos_sim": mean_cos,
                                "lbc_distill_loss": mean_distill,
                                "lbc_scan_mse": mean_mse,
                                "lbc_action_mse": mean_action_mse,
                                "lbc_l2_distance": mean_l2,
                                "lbc_student_std": mean_s_std,
                                "lbc_teacher_std": mean_t_std,
                                "lbc_grad_norm": mean_grad,
                                "lbc_student_drive_ratio": student_action_ratio,
                                "lbc_total_steps": algorithm.total_steps,
                            }
                        }
                    )
                    last_monitor_time = now
                except Exception as e:
                    monitor_enabled = False
                    logger.warning(f"[LBC-Loco] monitor.put_data failed once; disable monitor reporting: {e}")

        # 保存（仅训练模式；student_drive=true 是纯评估，参数未更新，避免覆盖 preload 的 ckpt）
        if not student_drive and direct_save and (iteration + 1) % save_interval == 0:
            # Use this DAgger run's iteration count, independent of preload id.
            save_id = str(iteration + 1)
            agent.save_model(id=save_id)
            logger.info(
                f"[LBC-Loco] platform save requested id={save_id} "
                f"at iteration={iteration + 1}"
            )

        iteration += 1

    # 最终保存（仅训练模式）
    total_time = time.time() - loop_start
    if previous_sigterm_handler is not None:
        signal.signal(signal.SIGTERM, previous_sigterm_handler)
    logger.info(
        f"[LBC-Loco] "
        f"{'Training' if not student_drive else 'Student-drive eval'} "
        f"finished in {total_time:.1f}s, total steps={algorithm.total_steps}"
    )

    env.close()


def _lbc_step(
    env,
    agent,
    algorithm,
    obs,
    student_drive=False,
    dagger_enabled=False,
    student_action_ratio=0.0,
):
    """Run one LBC step with teacher, student-eval, or scheduled DAgger actions."""
    device = agent.device
    obs = _apply_phase_command_obs(obs, getattr(agent, "_lbc_usr_conf", None))

    # Reuse this forward pass for both actions and metrics. The vision LSTM must
    # advance exactly once per environment step.
    if student_drive:
        with torch.no_grad():
            loss_dict = algorithm.compute_latent_loss(obs)
            actions = loss_dict["student_actions"]
            t_lat = loss_dict["teacher_latent"]
            s_lat = loss_dict["student_latent"]
            step_metrics = {
                "distill_loss": loss_dict["loss"].item(),
                "mse_loss": loss_dict["mse_loss"].item(),
                "action_mse": loss_dict.get("action_mse", torch.zeros((), device=device)).item(),
                "l2_distance": loss_dict["l2_distance"].item(),
                "grad_norm": 0.0,
                "cos_sim": torch.nn.functional.cosine_similarity(s_lat, t_lat, dim=-1).mean().item(),
                "student_std": s_lat.std(dim=0).mean().item(),
                "teacher_std": t_lat.std(dim=0).mean().item(),
            }
    else:
        step_metrics = algorithm.update(obs)
        teacher_actions = step_metrics.pop("teacher_actions")
        student_actions = step_metrics.pop("student_actions")
        if dagger_enabled and student_action_ratio > 0.0:
            use_student = torch.rand(
                (student_actions.shape[0], 1), device=device
            ) < student_action_ratio
            actions = torch.where(use_student, student_actions, teacher_actions)
        else:
            actions = teacher_actions

    actions_clipped = torch.clip(actions, -6.0, 6.0).to(device)

    # Step with teacher, student, or the scheduled DAgger mixture.
    step_data = env.step(actions_clipped)
    if step_data is None:
        raise RuntimeError("[LBC] env.step returned None")

    frame_no, next_obs, rewards, terminated, truncated, (infos, privileged_obs) = step_data
    next_obs = torch.as_tensor(next_obs).to(device)
    next_obs = _apply_phase_command_obs(next_obs, getattr(agent, "_lbc_usr_conf", None))

    # 4. LSTM 隐状态管理
    dones = torch.logical_or(
        torch.as_tensor(terminated).to(device),
        torch.as_tensor(truncated).to(device),
    )
    if dones.any():
        algorithm.reset_student_hidden_states(dones)

    return next_obs, step_metrics


def _terrain_id_from_height_scan(obs, rl_conf):
    if obs is None or obs.shape[-1] < 301:
        return None
    scan = obs[:, 45:301].view(obs.shape[0], 16, 16)
    row_start = max(int(rl_conf.get("terrain_row_start", 3)), 0)
    row_end = min(int(rl_conf.get("terrain_row_end", 13)), 16)
    front_cols = min(int(rl_conf.get("terrain_front_cols", 8)), 16)
    sector = scan[:, row_start:row_end, :front_cols]
    if sector.shape[1] == 0 or sector.shape[2] <= 1:
        return None
    lateral_std = sector.std(dim=1, unbiased=False).mean(dim=1)
    deltas = sector[:, :, 1:] - sector[:, :, :-1]
    abs_deltas = deltas.abs()
    q = min(max(float(rl_conf.get("terrain_step_quantile", 0.85)), 0.0), 1.0)
    step_strength = torch.quantile(abs_deltas.flatten(1), q, dim=1)
    sign_consistency = deltas.mean(dim=(1, 2)).abs() / (abs_deltas.mean(dim=(1, 2)) + 1e-6)
    second_diff = (
        (deltas[:, :, 1:] - deltas[:, :, :-1]).abs().mean(dim=(1, 2))
        if deltas.shape[2] > 1
        else torch.zeros(obs.shape[0], device=obs.device, dtype=obs.dtype)
    )
    looks_like_terrain = (
        (lateral_std < float(rl_conf.get("terrain_lateral_std_threshold", 0.18)))
        & (sector.amin(dim=(1, 2)) > float(rl_conf.get("terrain_wall_height_threshold", -1.05)))
        & (step_strength > float(rl_conf.get("terrain_slope_delta_threshold", 0.035)))
    )
    looks_like_stairs = looks_like_terrain & (
        (step_strength > float(rl_conf.get("terrain_stair_delta_threshold", 0.10)))
        | (second_diff > float(rl_conf.get("terrain_stair_second_diff_threshold", 0.055)))
    )
    looks_like_slope = looks_like_terrain & ~looks_like_stairs & (
        sign_consistency > float(rl_conf.get("terrain_slope_sign_consistency_threshold", 0.55))
    )
    terrain_id = torch.zeros(obs.shape[0], dtype=torch.long, device=obs.device)
    terrain_id = torch.where(looks_like_slope, torch.ones_like(terrain_id), terrain_id)
    terrain_id = torch.where(looks_like_stairs, torch.full_like(terrain_id, 2), terrain_id)
    return terrain_id


def _midpoint(value, default):
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return 0.5 * (float(value[0]) + float(value[1]))
    return float(default)


def _apply_phase_command_obs(obs, usr_conf):
    if usr_conf is None or obs is None or obs.shape[-1] < 304:
        return obs
    rl_conf = usr_conf.get("rl_navigation", {})
    if not bool(rl_conf.get("phase_command_enabled", False)):
        return obs

    out = obs.clone()
    goal_dist = torch.clamp(out[:, 303], 0.0, 1.0) * 20.0
    maze_phase = goal_dist < float(rl_conf.get("phase_maze_goal_dist_gate", 20.0))

    pre_vx = _midpoint(rl_conf.get("pre_maze_lin_vel_x", [0.8, 0.8]), 0.8)
    slope_vx = _midpoint(rl_conf.get("slope_lin_vel_x", [pre_vx, pre_vx]), pre_vx)
    stairs_vx = _midpoint(rl_conf.get("stairs_lin_vel_x", [pre_vx, pre_vx]), pre_vx)
    maze_vx = _midpoint(rl_conf.get("maze_lin_vel_x", [pre_vx, pre_vx]), pre_vx)

    command_vx = torch.full_like(goal_dist, pre_vx)
    if bool(rl_conf.get("terrain_phase_speed_enabled", False)):
        terrain_id = _terrain_id_from_height_scan(out, rl_conf)
        if terrain_id is not None:
            command_vx = torch.where(terrain_id == 1, torch.full_like(command_vx, slope_vx), command_vx)
            command_vx = torch.where(terrain_id == 2, torch.full_like(command_vx, stairs_vx), command_vx)
    command_vx = torch.where(maze_phase, torch.full_like(command_vx, maze_vx), command_vx)

    out[:, 6] = command_vx
    out[:, 7:9] = 0.0
    return out
