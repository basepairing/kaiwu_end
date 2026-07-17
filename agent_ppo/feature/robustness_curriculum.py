#!/usr/bin/env python3
"""Training-only sensor/actuator robustness curriculum for Track PPO.

The simulator remains the source of clean critic observations.  Only actor
goal features and actions sent to the environment are perturbed; PPO stores
the action sampled by the policy, not the perturbed actuator command.
"""

import torch


class RobustnessCurriculum:
    TIER_NAMES = ("clean", "mild", "medium", "hard")
    PERFORMANCE_KEYS = (
        "reward_path_progress",
        "reward_track_lin_vel_xy",
        "reward_reach_goal",
        "reward_settled_goal",
    )

    def __init__(self, usr_conf, num_envs, num_actions, device, logger=None):
        cfg = usr_conf.get("robustness", {})
        self.enabled = bool(cfg.get("enabled", True))
        self.num_envs = int(num_envs)
        self.num_actions = int(num_actions)
        self.device = torch.device(device)
        self.logger = logger
        self.goal_dims = int(cfg.get("goal_dims", 3))
        self.phase_min_updates = self._three_values(cfg, "phase_min_updates", [300, 900, 2400], int)
        self.phase_min_dwell_updates = self._three_values(
            cfg, "phase_min_dwell_updates", [300, 300, 600], int
        )
        self.promotion_path_progress = self._three_values(
            cfg, "promotion_path_progress", [0.30, 0.50, 0.65], float
        )
        self.promotion_track_reward = self._three_values(
            cfg, "promotion_track_reward", [0.015, 0.020, 0.025], float
        )
        self.promotion_reach_goal = self._three_values(
            cfg, "promotion_reach_goal", [0.010, 0.015, 0.020], float
        )
        self.promotion_settled_goal = self._three_values(
            cfg, "promotion_settled_goal", [0.0, 0.0, 0.001], float
        )
        self.ema_alpha = float(cfg.get("ema_alpha", 0.05))
        self.promotion_patience = int(cfg.get("promotion_patience", 40))
        self.regression_patience = int(cfg.get("regression_patience", 80))
        self.regression_grace_updates = int(cfg.get("regression_grace_updates", 120))
        self.regression_ratio = float(cfg.get("regression_ratio", 0.55))
        self.phase = -1
        self.phase_enter_update = 0
        self.promotion_streak = 0
        self.regression_streak = 0
        self.performance_ema = {}
        self.tier = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.goal_bias = torch.zeros(self.num_envs, device=self.device)
        self.distance_scale = torch.ones(self.num_envs, device=self.device)
        self.action_gain = torch.ones(self.num_envs, self.num_actions, device=self.device)
        self.delay_enabled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.previous_action = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        # Keep persistent buffers created outside torch.inference_mode().  The
        # rollout loop only copies values into them; replacing them with
        # `tensor.clone()` inside inference mode would turn them into inference
        # tensors that cannot be updated by the next curriculum phase.
        self.previous_goal = torch.zeros(self.num_envs, self.goal_dims, device=self.device)
        self._last_stats = {}
        self.set_update(0, force=True)

    @staticmethod
    def _three_values(cfg, key, default, cast):
        values = tuple(cast(value) for value in cfg.get(key, default))
        if len(values) != 3:
            raise ValueError(f"robustness.{key} must contain exactly 3 values")
        return values

    @staticmethod
    def _ratios(phase):
        return (
            (1.00, 0.00, 0.00, 0.00),
            (0.85, 0.15, 0.00, 0.00),
            (0.55, 0.35, 0.10, 0.00),
            (0.35, 0.40, 0.22, 0.03),
        )[phase]

    def set_update(self, update, force=False):
        """Initialize the curriculum; progression is performance-gated."""
        phase = 0 if not self.enabled else max(self.phase, 0)
        if not force and self.phase >= 0:
            return
        self._activate_phase(phase, int(update), reason="initialization")

    def _activate_phase(self, phase, update, reason):
        phase = max(0, min(3, int(phase)))
        old_phase = self.phase
        self.phase = phase
        self.phase_enter_update = int(update)
        self.promotion_streak = 0
        self.regression_streak = 0
        ratios = torch.tensor(self._ratios(phase), device=self.device)
        self.tier = torch.multinomial(ratios, self.num_envs, replacement=True)
        self._resample(torch.ones(self.num_envs, dtype=torch.bool, device=self.device), preserve_tier=True)
        if self.logger is not None and old_phase != phase:
            log = self.logger.warning if phase < old_phase else self.logger.info
            log(f"[robustness] phase {old_phase} -> {phase} at update {update}: {reason}")

    @staticmethod
    def _mean_episode_metric(ep_infos, key):
        values = []
        for info in ep_infos:
            if key not in info:
                continue
            value = info[key]
            if isinstance(value, torch.Tensor):
                value = torch.nan_to_num(value.detach().float()).mean().item()
            else:
                value = float(value)
            values.append(value)
        return sum(values) / len(values) if values else None

    def _update_ema(self, ep_infos):
        for key in self.PERFORMANCE_KEYS:
            value = self._mean_episode_metric(ep_infos, key)
            if value is None:
                continue
            previous = self.performance_ema.get(key)
            self.performance_ema[key] = value if previous is None else (
                (1.0 - self.ema_alpha) * previous + self.ema_alpha * value
            )

    def _transition_thresholds(self, transition_index):
        return {
            "reward_path_progress": self.promotion_path_progress[transition_index],
            "reward_track_lin_vel_xy": self.promotion_track_reward[transition_index],
            "reward_reach_goal": self.promotion_reach_goal[transition_index],
            "reward_settled_goal": self.promotion_settled_goal[transition_index],
        }

    def _meets_thresholds(self, transition_index):
        thresholds = self._transition_thresholds(transition_index)
        for key, threshold in thresholds.items():
            if threshold <= 0.0:
                continue
            if self.performance_ema.get(key) is None or self.performance_ema[key] < threshold:
                return False
        return True

    def _has_regressed(self):
        transition_index = self.phase - 1
        thresholds = self._transition_thresholds(transition_index)
        # Goal events are sparse, so rollback is driven by the two dense motion
        # signals that exposed the phase-3 collapse in the training curves.
        for key in ("reward_path_progress", "reward_track_lin_vel_xy"):
            value = self.performance_ema.get(key)
            if value is not None and value < thresholds[key] * self.regression_ratio:
                return True
        return False

    def observe_update(self, update, ep_infos):
        """Update competence EMA and promote/rollback the next rollout phase."""
        if not self.enabled:
            return
        self._update_ema(ep_infos)
        update = int(update)

        phase_dwell = update - self.phase_enter_update
        can_promote = (
            self.phase < 3
            and update >= self.phase_min_updates[self.phase]
            and phase_dwell >= self.phase_min_dwell_updates[self.phase]
        )
        if can_promote:
            if self._meets_thresholds(self.phase):
                self.promotion_streak += 1
            else:
                self.promotion_streak = 0
            if self.promotion_streak >= self.promotion_patience:
                self._activate_phase(self.phase + 1, update, reason="competence gate passed")
                return

        if self.phase > 0 and update - self.phase_enter_update >= self.regression_grace_updates:
            if self._has_regressed():
                self.regression_streak += 1
            else:
                self.regression_streak = 0
            if self.regression_streak >= self.regression_patience:
                self._activate_phase(self.phase - 1, update, reason="motion performance regressed")

    def _resample(self, mask, preserve_tier=False):
        ids = mask.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() == 0:
            return
        if not preserve_tier:
            ratios = torch.tensor(self._ratios(self.phase), device=self.device)
            self.tier[ids] = torch.multinomial(ratios, ids.numel(), replacement=True)

        tier = self.tier[ids]
        bearing_bias = torch.tensor((0.0, 0.015, 0.035, 0.060), device=self.device)[tier]
        distance_scale = torch.tensor((0.0, 0.008, 0.020, 0.040), device=self.device)[tier]
        gain = torch.tensor((0.0, 0.012, 0.030, 0.060), device=self.device)[tier]
        delay_p = torch.tensor((0.0, 0.04, 0.12, 0.25), device=self.device)[tier]

        self.goal_bias[ids] = (2.0 * torch.rand(ids.numel(), device=self.device) - 1.0) * bearing_bias
        self.distance_scale[ids] = 1.0 + (
            2.0 * torch.rand(ids.numel(), device=self.device) - 1.0
        ) * distance_scale
        self.action_gain[ids] = 1.0 + (
            2.0 * torch.rand(ids.numel(), self.num_actions, device=self.device) - 1.0
        ) * gain.unsqueeze(1)
        self.delay_enabled[ids] = torch.rand(ids.numel(), device=self.device) < delay_p
        self.previous_action[ids] = 0.0

    def reset(self, dones):
        mask = dones.to(self.device).bool().reshape(-1)
        self._resample(mask)
        self.previous_goal[mask] = 0.0

    def augment_observation(self, obs):
        if not self.enabled or obs.shape[1] < self.goal_dims:
            return obs
        out = obs.clone()
        start = out.shape[1] - 7
        goal = out[:, start : start + self.goal_dims]
        if self.previous_goal.shape != goal.shape:
            raise RuntimeError(
                f"Robustness goal buffer shape {tuple(self.previous_goal.shape)} "
                f"does not match actor goal shape {tuple(goal.shape)}"
            )

        # Feature contract: local x/10, local y/10, distance/20.
        x, y = goal[:, 0] * 10.0, goal[:, 1] * 10.0
        distance = torch.sqrt(torch.square(x) + torch.square(y)).clamp_min(1.0e-5)
        bearing = torch.atan2(y, x)
        tier = self.tier
        bearing_std = torch.tensor((0.0, 0.010, 0.025, 0.045), device=self.device)[tier]
        distance_std = torch.tensor((0.0, 0.020, 0.055, 0.100), device=self.device)[tier]
        stale_p = torch.tensor((0.0, 0.0005, 0.002, 0.004), device=self.device)[tier]

        bearing = bearing + self.goal_bias + torch.randn_like(bearing) * bearing_std
        distance = torch.clamp(
            distance * self.distance_scale + torch.randn_like(distance) * distance_std,
            min=0.0,
        )
        noisy = torch.stack(
            (distance * torch.cos(bearing) / 10.0, distance * torch.sin(bearing) / 10.0, distance / 20.0),
            dim=1,
        )
        stale = torch.rand(self.num_envs, device=self.device) < stale_p
        noisy = torch.where(stale.unsqueeze(1), self.previous_goal, noisy)
        out[:, start : start + self.goal_dims] = noisy
        self.previous_goal.copy_(noisy)
        self._last_stats = {
            "robustness_phase": float(self.phase),
            "robustness_stale_ratio": stale.float().mean().item(),
            "robustness_delay_ratio": self.delay_enabled.float().mean().item(),
            "robustness_gain_error": torch.abs(self.action_gain - 1.0).mean().item(),
        }
        return out

    def augment_action(self, action):
        if not self.enabled:
            return action
        gained = action * self.action_gain
        executed = torch.where(self.delay_enabled.unsqueeze(1), self.previous_action, gained)
        self.previous_action.copy_(gained)
        return executed

    def stats(self):
        stats = dict(self._last_stats)
        stats.update(
            {
                "robustness_ema_path_progress": self.performance_ema.get("reward_path_progress", 0.0),
                "robustness_ema_track_reward": self.performance_ema.get("reward_track_lin_vel_xy", 0.0),
                "robustness_ema_reach_goal": self.performance_ema.get("reward_reach_goal", 0.0),
                "robustness_promotion_streak": float(self.promotion_streak),
                "robustness_regression_streak": float(self.regression_streak),
            }
        )
        return stats
