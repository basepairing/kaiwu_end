"""Training-only sensor and actuator randomization for TrackNav.

The augmenter deliberately keeps the observation layout unchanged:
45 proprioception + 256 height scan + 3-D UWB goal.  Only the actor sees
corrupted observations; the asymmetric critic can continue to use clean data.
"""

from __future__ import annotations

import math
from typing import Dict

import torch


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




