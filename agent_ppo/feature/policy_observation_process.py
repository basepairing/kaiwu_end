#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors

PolicyObservationProcess — custom policy observation processor.
PolicyObservationProcess — 自定义 policy 观测处理器。

obs layout: [proprio(45) | height_scan(256)] → 301 dim
观测布局：[proprio(45) | height_scan(256)] → 301 维

Extending to track terrain (optional):
    In track terrain the environment additionally provides the following
    read-only attributes (not available in standard terrain):
      - env.goal_positions  (num_envs, 3)  — exit position in world frame
      - env.goal_yaw        (num_envs,)    — exit heading in world frame
    The environment always exposes these scene sensors (available in both
    standard and track terrains, accessed via env.scene.sensors["<name>"]):
      - "height_scanner"  — default forward ground-clearance scan
      - "nav_scanner"     — forward-looking occlusion scan (wider range,
                             suited for obstacle avoidance / turning)
    Players can construct their own obs from these inputs. After appending,
    update the Stage config (observation dim) and model input dim accordingly.

扩展到 track 地形时（可选）：
    track 地形下，环境会额外提供以下只读属性（standard 地形没有）：
      - env.goal_positions  (num_envs, 3)  — 出口在世界坐标系下的 3D 位置
      - env.goal_yaw        (num_envs,)    — 出口在世界坐标系下的朝向
    环境在两种地形下都会通过 env.scene.sensors["<name>"] 提供以下传感器：
      - "height_scanner"  — 默认前方地面高度扫描
      - "nav_scanner"     — 前瞻遮挡扫描（范围更大，适合避障 / 转向判断）
    选手可从这些属性和传感器自行构造 obs。
    拼接后需同步修改 Stage 的观测维度和 model 输入维度。
"""

from functools import lru_cache
from pathlib import Path

import torch
import toml

from tools.base_env.observation_process import ObservationProcess


PROPRIO_DIM = 45
HEIGHT_SCAN_DIM = 256


@lru_cache(maxsize=1)
def _load_height_scan_aug_conf():
    """Read optional policy-side height_scan augmentation config.

    The default is disabled, so standard locomotion training keeps the official
    observation contract: [proprio(45) | height_scan(256)].
    """
    conf_path = (
        Path(__file__).resolve().parents[1]
        / "conf"
        / "train_env_conf_standard_locomotion.toml"
    )
    if not conf_path.exists():
        return {"enabled": False}
    try:
        data = toml.load(conf_path)
    except Exception:
        return {"enabled": False}
    return data.get("height_scan_aug", {"enabled": False})


def _augment_height_scan(obs: torch.Tensor, env) -> torch.Tensor:
    conf = _load_height_scan_aug_conf()
    if not bool(conf.get("enabled", False)):
        return obs

    # Keep eval deterministic; train envs expose _is_training in the platform runtime.
    if not bool(getattr(env, "_is_training", True)):
        return obs

    scan_start = PROPRIO_DIM
    scan_end = PROPRIO_DIM + HEIGHT_SCAN_DIM
    if obs.shape[-1] < scan_end:
        return obs

    scan = obs[:, scan_start:scan_end].clone()

    dropout_prob = float(conf.get("dropout_prob", 0.0))
    if dropout_prob > 0.0:
        keep = torch.rand_like(scan) > dropout_prob
        scan = scan * keep

    gaussian_std = float(conf.get("gaussian_std", 0.0))
    if gaussian_std > 0.0:
        scan = scan + torch.randn_like(scan) * gaussian_std

    block_dropout_prob = float(conf.get("block_dropout_prob", 0.0))
    block_size = int(conf.get("block_size", 4))
    if block_dropout_prob > 0.0 and block_size > 0:
        n, d = scan.shape
        for row in range(n):
            if torch.rand((), device=scan.device) < block_dropout_prob:
                start = torch.randint(0, max(1, d - block_size + 1), (), device=scan.device).item()
                scan[row, start:start + block_size] = 0.0

    augmented = obs.clone()
    augmented[:, scan_start:scan_end] = scan.clamp(-5.0, 5.0)
    return augmented


def _goal_features(env) -> torch.Tensor | None:
    from agent_ppo.conf.conf import Config

    feature_dim = int(getattr(Config.CURRENT, "num_goal_obs", 0))
    if feature_dim <= 0:
        return None

    zeros = torch.zeros(env.num_envs, feature_dim, device=env.device)
    if feature_dim != 3:
        return zeros

    if not hasattr(env, "goal_positions") or env.goal_positions is None:
        return zeros

    try:
        robot = env.scene["robot"]
        root_pos_w = robot.data.root_pos_w
        quat = robot.data.root_quat_w
    except Exception:
        return zeros

    delta_w = env.goal_positions[:, :2] - root_pos_w[:, :2]
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    heading = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    cos_h = torch.cos(-heading)
    sin_h = torch.sin(-heading)
    local_x = cos_h * delta_w[:, 0] - sin_h * delta_w[:, 1]
    local_y = sin_h * delta_w[:, 0] + cos_h * delta_w[:, 1]
    local_goal = torch.stack((local_x, local_y), dim=1)
    local_goal = torch.clamp(local_goal / 10.0, -1.0, 1.0)
    goal_dist = torch.clamp(torch.linalg.norm(delta_w, dim=1), 0.0, 20.0) / 20.0
    return torch.cat((local_goal, goal_dist.unsqueeze(1)), dim=1)


class PolicyObservationProcess(ObservationProcess):
    target_group = "policy"

    def process(self):
        obs = self.default_observation()
        obs = _augment_height_scan(obs, self.env)
        goal = _goal_features(self.env)
        if goal is not None:
            obs = self.concatenate_terms(obs, goal)
        # TODO (track terrain): you can construct features from env.goal_positions /
        # env.goal_yaw or env.scene.sensors["nav_scanner"] and concatenate them to obs.
        # TODO (track 地形)：可按需从 env.goal_positions / env.goal_yaw
        # 或 env.scene.sensors["nav_scanner"] 构造特征并拼接到 obs。
        return obs
