# -*- coding: UTF-8 -*-
###########################################################################
# Copyright (c) 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""Velocity curriculum and rollout diagnostics used by the PPO workflow."""

from typing import Optional, Tuple

import torch

from agent_ppo.feature.isaac_env_bridge import get_isaac_env


_VELOCITY_BUCKETS = (
    ("vel_bin_000_010", 0.00, 0.10, False),
    ("vel_bin_010_015", 0.10, 0.15, False),
    ("vel_bin_015_030", 0.15, 0.30, False),
    ("vel_bin_030_060", 0.30, 0.60, True),
)
_TRACK_POLICY_OBS_DIM = 304
_TRACK_CRITIC_OBS_DIM = 319


def sample_rollout_velocity_stats(storage, usr_conf: dict, logger=None) -> dict:
    """Measure command tracking and gait stability from rollout critic observations.

    The Track teacher critic layout is ``base_lin_vel[0:3]``,
    ``base_ang_vel[3:6]`` and ``velocity_command[9:12]``.  Curriculum promotion
    deliberately uses moving samples only, so exact-zero standing samples cannot
    make a weak walking policy advance to a harder speed stage.
    """

    critic_obs = getattr(storage, "privileged_observations", None)
    step = int(getattr(storage, "step", 0))
    if critic_obs is None or step <= 0 or critic_obs.shape[-1] < 12:
        return {}

    rollout = critic_obs[:step]
    actual_xy = rollout[..., 0:2]
    ang_vel_xy = torch.linalg.vector_norm(rollout[..., 3:5], dim=-1)
    command_xy = rollout[..., 9:11]
    command_vx = command_xy[..., 0]
    actual_vx = actual_xy[..., 0]

    finite = (
        torch.isfinite(actual_xy).all(dim=-1)
        & torch.isfinite(command_xy).all(dim=-1)
        & torch.isfinite(ang_vel_xy)
    )
    if not bool(finite.all()):
        if logger is not None:
            logger.warning(
                "[VelocityCurriculum] Non-finite rollout velocity observations "
                "detected; invalid samples are excluded and reduce the tracking score."
            )
        if not bool(finite.any()):
            return {}

    reward_conf = usr_conf.get("rewards", {}).get("track_lin_vel_xy", {})
    params = reward_conf.get("params", {})
    weight = abs(float(reward_conf.get("weight", 1.0)))
    std = float(params.get("std", 0.25))
    if weight <= 1.0e-6:
        weight = 1.0
    if std <= 1.0e-6:
        if logger is not None:
            logger.warning(
                "[VelocityCurriculum] Invalid track_lin_vel_xy std; using 0.25."
            )
        std = 0.25

    valid_ratio = finite.float().mean()
    squared_error = torch.sum(torch.square(actual_xy - command_xy), dim=-1)
    per_sample_tracking = torch.exp(-squared_error / (std * std))
    global_ratio = per_sample_tracking[finite].mean() * valid_ratio

    vc_conf = usr_conf.get("velocity_curriculum", {})
    moving_threshold = float(vc_conf.get("moving_command_threshold", 0.15))
    command_speed = torch.linalg.vector_norm(command_xy, dim=-1)
    moving_mask = finite & (command_speed >= moving_threshold)
    standing_mask = finite & ~moving_mask

    stats = {
        "rollout_track_lin_vel_xy_ratio": global_ratio.item(),
        "rollout_track_lin_vel_xy_reward": (global_ratio * weight).item(),
        "rollout_velocity_valid_ratio": valid_ratio.item(),
        "rollout_moving_sample_ratio": moving_mask.float().mean().item(),
        "rollout_standing_sample_ratio": standing_mask.float().mean().item(),
    }
    if bool(moving_mask.any()):
        moving_ratio = per_sample_tracking[moving_mask].mean() * valid_ratio
        stats["rollout_moving_track_lin_vel_xy_ratio"] = moving_ratio.item()
        stats["rollout_moving_track_lin_vel_xy_reward"] = (
            moving_ratio * weight
        ).item()
    if bool(standing_mask.any()):
        stats["rollout_standing_actual_xy_speed"] = torch.linalg.vector_norm(
            actual_xy[standing_mask], dim=-1
        ).mean().item()

    exact_stop = finite & (torch.abs(command_vx) <= 1.0e-6)
    stats["vel_exact_stop_sample_ratio"] = exact_stop.float().mean().item()
    if bool(exact_stop.any()):
        stats["vel_exact_stop_actual_xy_speed"] = torch.linalg.vector_norm(
            actual_xy[exact_stop], dim=-1
        ).mean().item()

    for name, low, high, include_high in _VELOCITY_BUCKETS:
        if include_high:
            bucket_mask = finite & (command_vx >= low) & (command_vx <= high + 1.0e-6)
        else:
            bucket_mask = finite & (command_vx >= low) & (command_vx < high)
        stats[f"{name}_sample_ratio"] = bucket_mask.float().mean().item()
        if not bool(bucket_mask.any()):
            # A zero sample ratio distinguishes an empty bucket from successful
            # zero-error tracking; keep the remaining values finite for monitoring.
            stats[f"{name}_actual_vx"] = 0.0
            stats[f"{name}_mae"] = 0.0
            stats[f"{name}_relative_overspeed"] = 0.0
            stats[f"{name}_ang_vel_xy"] = 0.0
            continue
        stats[f"{name}_actual_vx"] = actual_vx[bucket_mask].mean().item()
        stats[f"{name}_mae"] = torch.abs(
            actual_vx[bucket_mask] - command_vx[bucket_mask]
        ).mean().item()
        stats[f"{name}_relative_overspeed"] = torch.relu(
            actual_vx[bucket_mask] - command_vx[bucket_mask]
        ).mean().item()
        stats[f"{name}_ang_vel_xy"] = ang_vel_xy[bucket_mask].mean().item()

    return stats


class VelocityCurriculum:
    """Performance-based command curriculum with fail-closed runtime updates."""

    _DEFAULT_STAGES = [
        {"lin_vel_x": [0.0, 0.5], "lin_vel_y": [-0.3, 0.3], "ang_vel_yaw": [-1.0, 1.0]},
        {"lin_vel_x": [0.0, 1.0], "lin_vel_y": [-0.5, 0.5], "ang_vel_yaw": [-1.5, 1.5]},
        {"lin_vel_x": [0.0, 1.5], "lin_vel_y": [-0.8, 0.8], "ang_vel_yaw": [-1.5, 1.5]},
        {"lin_vel_x": [-0.5, 2.0], "lin_vel_y": [-1.0, 1.0], "ang_vel_yaw": [-1.5, 1.5]},
    ]
    _TRACKING_KEY_CANDIDATES = (
        "reward_track_lin_vel_xy",
        "track_lin_vel_xy",
        "Episode_Reward/reward_track_lin_vel_xy",
        "Episode_Reward/track_lin_vel_xy",
    )
    _CONTACT_KEY_CANDIDATES = (
        "reward_undesired_contacts",
        "undesired_contacts",
        "Episode_Reward/reward_undesired_contacts",
        "Episode_Reward/undesired_contacts",
    )
    _STUCK_KEY_CANDIDATES = (
        "reward_stuck_penalty",
        "stuck_penalty",
        "Episode_Reward/reward_stuck_penalty",
        "Episode_Reward/stuck_penalty",
    )

    def __init__(self, logger, usr_conf: dict):
        self.logger = logger
        self._usr_conf = usr_conf
        vc_conf = usr_conf.get("velocity_curriculum", {})
        tracking_conf = usr_conf.get("rewards", {}).get("track_lin_vel_xy", {})
        self._tracking_reward_weight = abs(float(tracking_conf.get("weight", 1.0)))
        if self._tracking_reward_weight <= 1.0e-6:
            logger.warning(
                "[VelocityCurriculum] track_lin_vel_xy weight is non-positive; "
                "using 1.0 for curriculum normalization."
            )
            self._tracking_reward_weight = 1.0

        self.promote_threshold = self._normalize_threshold(
            float(vc_conf.get("promote_threshold", 0.64)), "promote_threshold"
        )
        self.demote_threshold = self._normalize_threshold(
            float(vc_conf.get("demote_threshold", 0.32)), "demote_threshold"
        )
        self.promote_count = int(vc_conf.get("promote_count", 5))
        self.demote_count = int(vc_conf.get("demote_count", 3))
        self.demote_grace_updates = int(vc_conf.get("demote_grace_updates", 8))
        self.moving_command_threshold = float(
            vc_conf.get("moving_command_threshold", 0.15)
        )
        standing_fraction = vc_conf.get("standing_fraction")
        self.standing_fraction = (
            None if standing_fraction is None else float(standing_fraction)
        )
        max_standing_speed = vc_conf.get("max_standing_speed")
        self.max_standing_speed = (
            None if max_standing_speed is None else float(max_standing_speed)
        )
        self.require_safety_metrics = bool(
            vc_conf.get("require_safety_metrics", False)
        )
        self.safety_metric_max_age_updates = int(
            vc_conf.get("safety_metric_max_age_updates", 20)
        )
        self.max_undesired_contact_penalty = float(
            vc_conf.get("max_undesired_contact_penalty", float("inf"))
        )
        self.max_stuck_penalty = float(
            vc_conf.get("max_stuck_penalty", float("inf"))
        )
        self.enforce_constant_upper = bool(
            vc_conf.get("enforce_constant_upper", False)
        )
        self.enforce_zero_lateral_yaw = bool(
            vc_conf.get("enforce_zero_lateral_yaw", False)
        )

        raw_stages = vc_conf.get("stages")
        if raw_stages:
            self.STAGES = [self._normalize_stage(stage) for stage in raw_stages]
        else:
            self.STAGES = [self._normalize_stage(stage) for stage in self._DEFAULT_STAGES]
            logger.warning(
                "[VelocityCurriculum] No configured stages; using legacy defaults."
            )

        raw_min_updates = vc_conf.get("min_stage_updates", 20)
        if isinstance(raw_min_updates, (list, tuple)):
            self.min_stage_updates = [int(value) for value in raw_min_updates]
        else:
            self.min_stage_updates = [int(raw_min_updates)] * len(self.STAGES)

        self._validate_configuration(usr_conf)
        self._stage_idx = 0
        self._stage_updates = 0
        self._promote_streak = 0
        self._demote_streak = 0
        self._last_mean_tracking_reward = 0.0
        self._last_mean_tracking_ratio = 0.0
        self._last_contact_penalty: Optional[float] = None
        self._last_stuck_penalty: Optional[float] = None
        self._last_standing_speed: Optional[float] = None
        self._contact_age_updates = self.safety_metric_max_age_updates + 1
        self._stuck_age_updates = self.safety_metric_max_age_updates + 1
        self._last_safety_available = False
        self._last_safety_ok = False
        self._tracking_key_resolved = None
        self._tracking_key_warning_logged = False
        self._debug_check_count = 0
        self._runtime_initialized = False
        logger.info(
            f"[VelocityCurriculum] Initialized with {len(self.STAGES)} stages; "
            f"promote={self.promote_threshold:.3f} x {self.promote_count}, "
            f"demote={self.demote_threshold:.3f} x {self.demote_count}, "
            f"min_stage_updates={self.min_stage_updates}."
        )

    @staticmethod
    def _normalize_stage(stage: dict) -> dict:
        normalized = {}
        for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
            values = list(stage[key])
            if len(values) != 2:
                raise ValueError(f"Velocity curriculum {key} must contain [min, max].")
            normalized[key] = [float(values[0]), float(values[1])]
        return normalized

    def _normalize_threshold(self, value: float, field_name: str) -> float:
        if value <= 1.0:
            return value
        normalized = value / self._tracking_reward_weight
        self.logger.warning(
            f"[VelocityCurriculum] {field_name}={value} is a legacy absolute "
            f"reward; normalized to {normalized:.3f}."
        )
        return normalized

    def _validate_configuration(self, usr_conf: dict) -> None:
        if not self.STAGES:
            raise ValueError("Velocity curriculum must define at least one stage.")
        if not (0.0 <= self.demote_threshold < self.promote_threshold <= 1.0):
            raise ValueError(
                "Velocity curriculum thresholds must satisfy "
                "0 <= demote_threshold < promote_threshold <= 1."
            )
        if self.promote_count < 1 or self.demote_count < 1:
            raise ValueError("Velocity curriculum streak counts must be >= 1.")
        if self.demote_grace_updates < 0:
            raise ValueError("demote_grace_updates must be >= 0.")
        if self.safety_metric_max_age_updates < 0:
            raise ValueError("safety_metric_max_age_updates must be >= 0.")
        if len(self.min_stage_updates) != len(self.STAGES) or any(
            value < 1 for value in self.min_stage_updates
        ):
            raise ValueError(
                "min_stage_updates must contain one positive value per stage."
            )
        if self.moving_command_threshold < 0.0:
            raise ValueError("moving_command_threshold must be non-negative.")
        if self.standing_fraction is not None and not (
            0.0 <= self.standing_fraction < 1.0
        ):
            raise ValueError("standing_fraction must be in [0, 1).")
        if self.max_standing_speed is not None and self.max_standing_speed < 0.0:
            raise ValueError("max_standing_speed must be non-negative.")
        if (
            self.standing_fraction is not None
            and self.standing_fraction > 0.0
            and self.max_standing_speed is None
        ):
            raise ValueError(
                "max_standing_speed is required when standing_fraction is positive."
            )
        if self.max_undesired_contact_penalty < 0.0 or self.max_stuck_penalty < 0.0:
            raise ValueError("Velocity curriculum safety thresholds must be non-negative.")
        if self.require_safety_metrics and not (
            torch.isfinite(torch.tensor(self.max_undesired_contact_penalty))
            and torch.isfinite(torch.tensor(self.max_stuck_penalty))
        ):
            raise ValueError(
                "Finite contact and stuck thresholds are required by the safety gate."
            )

        command_ranges = usr_conf.get("commands", {}).get("ranges", {})
        stage0 = self.STAGES[0]
        for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
            configured = [float(value) for value in command_ranges.get(key, [])]
            if configured != stage0[key]:
                raise ValueError(
                    "Velocity curriculum Stage 0 must exactly match "
                    f"[commands.ranges]. Mismatch for {key}: "
                    f"commands={configured}, stage0={stage0[key]}."
                )

        limits = usr_conf.get("commands", {}).get("limit", {})
        limit_keys = {
            "lin_vel_x": "lin_vel_x",
            "lin_vel_y": "lin_vel_y",
            "ang_vel_yaw": "ang_vel_z",
        }
        for stage_index, stage in enumerate(self.STAGES):
            for key, values in stage.items():
                if not all(torch.isfinite(torch.tensor(values)).tolist()):
                    raise ValueError(f"Stage {stage_index} {key} contains non-finite values.")
                if values[0] > values[1]:
                    raise ValueError(f"Stage {stage_index} {key} has min > max.")
                limit_key = limit_keys[key]
                raw_limit = limits.get(limit_key, limits.get(key))
                if raw_limit is not None:
                    lower_limit, upper_limit = (float(raw_limit[0]), float(raw_limit[1]))
                    if values[0] < lower_limit - 1.0e-6 or values[1] > upper_limit + 1.0e-6:
                        raise ValueError(
                            f"Stage {stage_index} {key}={values} exceeds "
                            f"commands.limit {raw_limit}."
                        )

        for stage_index in range(1, len(self.STAGES)):
            previous = self.STAGES[stage_index - 1]
            current = self.STAGES[stage_index]
            for key in previous:
                if (
                    current[key][0] > previous[key][0] + 1.0e-6
                    or current[key][1] < previous[key][1] - 1.0e-6
                ):
                    raise ValueError(
                        f"Velocity stage {stage_index} must contain stage "
                        f"{stage_index - 1} for {key}."
                    )

        if self.enforce_constant_upper:
            initial_upper = self.STAGES[0]["lin_vel_x"][1]
            if any(
                abs(stage["lin_vel_x"][1] - initial_upper) > 1.0e-6
                for stage in self.STAGES
            ):
                raise ValueError("All lin_vel_x upper bounds must remain constant.")
        if self.enforce_zero_lateral_yaw:
            for stage in self.STAGES:
                if any(abs(value) > 1.0e-6 for value in stage["lin_vel_y"]):
                    raise ValueError("lin_vel_y must remain zero for Track navigation.")
                if any(abs(value) > 1.0e-6 for value in stage["ang_vel_yaw"]):
                    raise ValueError("ang_vel_yaw must remain zero for Track navigation.")

    @property
    def stage(self) -> int:
        return self._stage_idx

    @property
    def last_tracking_reward(self) -> float:
        return self._last_mean_tracking_reward

    @property
    def last_tracking_ratio(self) -> float:
        return self._last_mean_tracking_ratio

    @property
    def last_contact_penalty(self) -> Optional[float]:
        return self._last_contact_penalty

    @property
    def last_stuck_penalty(self) -> Optional[float]:
        return self._last_stuck_penalty

    @property
    def last_standing_speed(self) -> Optional[float]:
        return self._last_standing_speed

    @property
    def safety_age_updates(self) -> int:
        return max(self._contact_age_updates, self._stuck_age_updates)

    @property
    def last_safety_available(self) -> bool:
        return self._last_safety_available

    @property
    def last_safety_ok(self) -> bool:
        return self._last_safety_ok

    @staticmethod
    def _set_range(ranges, name: str, values) -> None:
        runtime_values = (float(values[0]), float(values[1]))
        if isinstance(ranges, dict):
            ranges[name] = runtime_values
        else:
            setattr(ranges, name, runtime_values)

    @staticmethod
    def _read_range(ranges, name: str):
        values = ranges[name] if isinstance(ranges, dict) else getattr(ranges, name)
        return [float(values[0]), float(values[1])]

    def _sync_command_observations(self, obs, critic_obs, command):
        if (
            not isinstance(obs, torch.Tensor)
            or obs.ndim != 2
            or obs.shape[1] != _TRACK_POLICY_OBS_DIM
        ):
            raise RuntimeError(
                "Track VelocityCurriculum requires 304-D policy observations "
                "with command at [6:9]."
            )
        if (
            not isinstance(critic_obs, torch.Tensor)
            or critic_obs.ndim != 2
            or critic_obs.shape[1] != _TRACK_CRITIC_OBS_DIM
        ):
            raise RuntimeError(
                "Track VelocityCurriculum requires 319-D privileged critic "
                "observations with command at [9:12]."
            )
        if command.ndim != 2 or command.shape[0] != obs.shape[0] or command.shape[1] < 3:
            raise RuntimeError(
                "VelocityCurriculum runtime command shape does not match observations."
            )
        synced_obs = torch.clone(obs)
        synced_critic_obs = torch.clone(critic_obs)
        synced_obs[:, 6:9] = command[:, :3].to(
            device=synced_obs.device, dtype=synced_obs.dtype
        )
        synced_critic_obs[:, 9:12] = command[:, :3].to(
            device=synced_critic_obs.device, dtype=synced_critic_obs.dtype
        )
        return synced_obs, synced_critic_obs

    def _apply_stage(self, usr_conf, env, obs, critic_obs):
        cfg = self.STAGES[self._stage_idx]
        for key in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw"):
            usr_conf["commands"]["ranges"][key] = list(cfg[key])

        isaac_env = get_isaac_env(env)
        if isaac_env is None:
            raise RuntimeError(
                "VelocityCurriculum could not unwrap the running Isaac environment."
            )
        command_manager = getattr(isaac_env, "command_manager", None)
        if command_manager is None or not hasattr(command_manager, "get_term"):
            raise RuntimeError(
                "VelocityCurriculum requires command_manager.get_term()."
            )
        try:
            term = command_manager.get_term("base_velocity")
            ranges = term.cfg.ranges
            self._set_range(ranges, "lin_vel_x", cfg["lin_vel_x"])
            self._set_range(ranges, "lin_vel_y", cfg["lin_vel_y"])
            self._set_range(ranges, "ang_vel_z", cfg["ang_vel_yaw"])
            if self.standing_fraction is not None:
                if not hasattr(term.cfg, "rel_standing_envs"):
                    raise AttributeError("base_velocity cfg has no rel_standing_envs")
                term.cfg.rel_standing_envs = self.standing_fraction
            command_manager.reset()
            if not hasattr(command_manager, "compute"):
                raise AttributeError("command_manager has no compute(dt) method")
            # UniformVelocityCommand applies standing/heading overrides during
            # _update_command(), not while it resamples in reset().
            command_manager.compute(dt=0.0)
            command = command_manager.get_command("base_velocity")
        except Exception as exc:
            raise RuntimeError(
                f"VelocityCurriculum failed to apply runtime command ranges: {exc}"
            ) from exc

        runtime_ranges = {
            "lin_vel_x": self._read_range(ranges, "lin_vel_x"),
            "lin_vel_y": self._read_range(ranges, "lin_vel_y"),
            "ang_vel_yaw": self._read_range(ranges, "ang_vel_z"),
        }
        for key, expected in cfg.items():
            if any(
                abs(actual - wanted) > 1.0e-6
                for actual, wanted in zip(runtime_ranges[key], expected)
            ):
                raise RuntimeError(
                    f"VelocityCurriculum runtime readback mismatch for {key}: "
                    f"expected={expected}, actual={runtime_ranges[key]}."
                )
        if self.standing_fraction is not None and abs(
            float(term.cfg.rel_standing_envs) - self.standing_fraction
        ) > 1.0e-6:
            raise RuntimeError(
                "VelocityCurriculum standing fraction failed runtime readback."
            )
        if not isinstance(command, torch.Tensor) or command.ndim != 2 or command.shape[1] < 3:
            raise RuntimeError("VelocityCurriculum received an invalid runtime command tensor.")
        if not bool(torch.isfinite(command[:, :3]).all()):
            raise RuntimeError("VelocityCurriculum sampled non-finite runtime commands.")

        standing_mask = torch.linalg.vector_norm(command[:, :3], dim=1) <= 1.0e-6
        moving_mask = ~standing_mask
        if not bool(moving_mask.any()):
            raise RuntimeError("VelocityCurriculum sampled no moving commands.")
        component_cfg = (
            (0, "lin_vel_x"),
            (1, "lin_vel_y"),
            (2, "ang_vel_yaw"),
        )
        for component, key in component_cfg:
            values = command[moving_mask, component]
            lower, upper = cfg[key]
            if bool(((values < lower - 1.0e-5) | (values > upper + 1.0e-5)).any()):
                raise RuntimeError(
                    f"VelocityCurriculum sampled {key} outside stage bounds {cfg[key]}."
                )

        synced_obs, synced_critic_obs = self._sync_command_observations(
            obs, critic_obs, command
        )
        nonzero_vx = command[moving_mask, 0]
        self.logger.info(
            f"[VelocityCurriculum] Applied Stage {self._stage_idx} to runtime: "
            f"ranges={cfg}, standing_fraction={standing_mask.float().mean().item():.3f}, "
            f"moving_vx=[{nonzero_vx.min().item():.3f}, "
            f"{nonzero_vx.max().item():.3f}], mean={nonzero_vx.mean().item():.3f}."
        )
        return synced_obs, synced_critic_obs, True

    def initialize_runtime(self, env, obs, critic_obs):
        """Apply and verify Stage 0 after the platform creates the Isaac env."""

        synced_obs, synced_critic_obs, _ = self._apply_stage(
            self._usr_conf, env, obs, critic_obs
        )
        self._runtime_initialized = True
        return synced_obs, synced_critic_obs

    def _resolve_tracking_metric(self, ep_info):
        if self._tracking_key_resolved and self._tracking_key_resolved in ep_info:
            return ep_info[self._tracking_key_resolved]
        for key in self._TRACKING_KEY_CANDIDATES:
            if key in ep_info:
                self._tracking_key_resolved = key
                return ep_info[key]
        for key, value in ep_info.items():
            if str(key).replace("/", "_").endswith("track_lin_vel_xy"):
                self._tracking_key_resolved = key
                return value
        return None

    @staticmethod
    def _to_scalar(value) -> float:
        if isinstance(value, torch.Tensor):
            return value.float().mean().item()
        return float(value)

    def _mean_episode_tracking(self, ep_infos) -> Tuple[Optional[float], Optional[float]]:
        values = []
        for ep_info in ep_infos:
            value = self._resolve_tracking_metric(ep_info)
            if value is not None:
                values.append(self._to_scalar(value))
        if not values:
            if ep_infos and not self._tracking_key_warning_logged:
                self.logger.warning(
                    "[VelocityCurriculum] Episode tracking metric is unavailable; "
                    "rollout moving-only tracking is required for reliable promotion."
                )
                self._tracking_key_warning_logged = True
            return None, None
        reward = sum(values) / len(values)
        return reward, reward / self._tracking_reward_weight

    def _mean_penalty(self, ep_infos, candidates) -> Optional[float]:
        values = []
        for ep_info in ep_infos:
            matched = None
            for key in candidates:
                if key in ep_info:
                    matched = ep_info[key]
                    break
            if matched is None:
                suffixes = tuple(key.replace("/", "_") for key in candidates)
                for key, value in ep_info.items():
                    normalized = str(key).replace("/", "_")
                    if any(normalized.endswith(suffix) for suffix in suffixes):
                        matched = value
                        break
            if matched is not None:
                values.append(abs(self._to_scalar(matched)))
        return None if not values else sum(values) / len(values)

    def check_and_update(self, ep_infos, usr_conf, env, obs, critic_obs, rollout_stats=None):
        """Promote or demote using the current rollout and independent safety gates."""

        if not self._runtime_initialized:
            raise RuntimeError(
                "VelocityCurriculum.initialize_runtime() must run before curriculum checks."
            )
        self._debug_check_count += 1
        self._stage_updates += 1
        rollout_stats = rollout_stats or {}

        rollout_ratio = rollout_stats.get("rollout_moving_track_lin_vel_xy_ratio")
        rollout_reward = rollout_stats.get("rollout_moving_track_lin_vel_xy_reward")
        if rollout_ratio is not None and rollout_reward is not None:
            mean_ratio = float(rollout_ratio)
            mean_reward = float(rollout_reward)
            metric_source = "rollout_moving_only"
        else:
            mean_reward, mean_ratio = self._mean_episode_tracking(ep_infos)
            metric_source = "episode_fallback"

        if mean_ratio is None or mean_reward is None:
            if self._debug_check_count <= 10 or self._debug_check_count % 20 == 0:
                self.logger.warning(
                    "[VelocityCurriculum] No valid moving tracking metric; "
                    f"check={self._debug_check_count}, rollout_keys={list(rollout_stats)}."
                )
            return obs, critic_obs, False

        self._last_mean_tracking_ratio = mean_ratio
        self._last_mean_tracking_reward = mean_reward
        standing_speed = rollout_stats.get("rollout_standing_actual_xy_speed")
        self._last_standing_speed = (
            None if standing_speed is None else float(standing_speed)
        )
        contact_penalty = self._mean_penalty(
            ep_infos, self._CONTACT_KEY_CANDIDATES
        )
        stuck_penalty = self._mean_penalty(
            ep_infos, self._STUCK_KEY_CANDIDATES
        )
        if contact_penalty is not None:
            self._last_contact_penalty = contact_penalty
            self._contact_age_updates = 0
        else:
            self._contact_age_updates += 1
        if stuck_penalty is not None:
            self._last_stuck_penalty = stuck_penalty
            self._stuck_age_updates = 0
        else:
            self._stuck_age_updates += 1

        contact_fresh = (
            self._last_contact_penalty is not None
            and self._contact_age_updates <= self.safety_metric_max_age_updates
        )
        stuck_fresh = (
            self._last_stuck_penalty is not None
            and self._stuck_age_updates <= self.safety_metric_max_age_updates
        )
        safety_available = contact_fresh and stuck_fresh
        safety_ok = safety_available and (
            self._last_contact_penalty is not None
            and self._last_stuck_penalty is not None
            and self._last_contact_penalty <= self.max_undesired_contact_penalty
            and self._last_stuck_penalty <= self.max_stuck_penalty
        )
        if not self.require_safety_metrics:
            safety_ok = True
        unsafe = self.require_safety_metrics and (
            (
                contact_fresh
                and self._last_contact_penalty > self.max_undesired_contact_penalty
            )
            or (
                stuck_fresh
                and self._last_stuck_penalty > self.max_stuck_penalty
            )
        )
        self._last_safety_available = safety_available
        self._last_safety_ok = safety_ok

        standing_ok = True
        if self.standing_fraction is not None and self.standing_fraction > 0.0:
            standing_ok = (
                self._last_standing_speed is not None
                and self.max_standing_speed is not None
                and self._last_standing_speed <= self.max_standing_speed
            )

        old_stage = self._stage_idx
        stage_changed = False
        demote_reason = mean_ratio < self.demote_threshold or unsafe
        may_demote = (
            self._stage_idx > 0
            and self._stage_updates >= self.demote_grace_updates
        )
        may_promote = (
            self._stage_idx < len(self.STAGES) - 1
            and self._stage_updates >= self.min_stage_updates[self._stage_idx]
        )

        if demote_reason and may_demote:
            self._demote_streak += 1
            self._promote_streak = 0
            if self._demote_streak >= self.demote_count:
                self._stage_idx -= 1
                stage_changed = True
                self.logger.warning(
                    f"[VelocityCurriculum] DEMOTE to Stage {self._stage_idx}: "
                    f"tracking={mean_ratio:.3f}, contact={self._last_contact_penalty}, "
                    f"stuck={self._last_stuck_penalty}."
                )
        elif (
            may_promote
            and mean_ratio >= self.promote_threshold
            and safety_ok
            and standing_ok
        ):
            self._promote_streak += 1
            self._demote_streak = 0
            if self._promote_streak >= self.promote_count:
                self._stage_idx += 1
                stage_changed = True
                self.logger.warning(
                    f"[VelocityCurriculum] PROMOTE to Stage {self._stage_idx}: "
                    f"moving_tracking={mean_ratio:.3f}, "
                    f"standing_speed={self._last_standing_speed}, "
                    f"contact={self._last_contact_penalty}, "
                    f"stuck={self._last_stuck_penalty}."
                )
        else:
            self._promote_streak = 0
            if not demote_reason:
                self._demote_streak = max(0, self._demote_streak - 1)

        if stage_changed:
            self._stage_updates = 0
            self._promote_streak = 0
            self._demote_streak = 0
            return self._apply_stage(usr_conf, env, obs, critic_obs)

        if self._debug_check_count <= 10 or self._debug_check_count % 20 == 0:
            self.logger.warning(
                "[VelocityCurriculumDebug] "
                f"check={self._debug_check_count}, source={metric_source}, "
                f"stage={old_stage}, stage_updates={self._stage_updates}, "
                f"moving_tracking={mean_ratio:.4f}, standing_ok={standing_ok}, "
                f"safety_ok={safety_ok}, contact={self._last_contact_penalty}, "
                f"stuck={self._last_stuck_penalty}, promote={self._promote_streak}/"
                f"{self.promote_count}, demote={self._demote_streak}/"
                f"{self.demote_count}."
            )
        return obs, critic_obs, False


def initialize_velocity_curriculum_for_workflow(
    logger,
    usr_conf: dict,
    env,
    obs,
    critic_obs,
    *,
    legacy_factory=None,
):
    """Select the configured curriculum without touching a disabled env proxy.

    The platform workflow runs in Aisrv while the Isaac environment and its
    command manager live in a separate Environment worker.  A static training
    configuration must therefore return before inspecting ``env``; otherwise a
    disabled curriculum can still trigger an impossible cross-process unwrap.
    """

    curriculum_conf = usr_conf.get("velocity_curriculum")
    if not curriculum_conf:
        return None, False, obs, critic_obs

    if not bool(curriculum_conf.get("enabled", True)):
        ranges = usr_conf.get("commands", {}).get("ranges", {})
        if logger is not None:
            logger.info(
                "[VelocityCurriculum] Disabled; keeping worker-initialized "
                f"static command ranges={ranges}."
            )
        return None, False, obs, critic_obs

    runtime_updates = bool(
        curriculum_conf.get("runtime_command_updates", False)
    )
    if runtime_updates:
        raise RuntimeError(
            "runtime_command_updates is unsupported by the distributed training "
            "workflow: Aisrv cannot access the Environment worker command_manager. "
            "Use enabled=false with static [commands.ranges], or implement a "
            "documented worker-side curriculum."
        )

    if legacy_factory is None:
        raise ValueError(
            "An enabled non-runtime velocity curriculum requires a legacy factory."
        )
    return legacy_factory(logger, usr_conf), False, obs, critic_obs


def build_velocity_curriculum_monitor_data(curriculum) -> dict:
    """Return curriculum metrics only when a real curriculum is active."""

    if curriculum is None:
        return {}
    return {
        "vel_curriculum_stage": curriculum.stage,
        "vel_curriculum_tracking_ratio": curriculum.last_tracking_ratio,
        "vel_curriculum_tracking_reward": curriculum.last_tracking_reward,
    }
