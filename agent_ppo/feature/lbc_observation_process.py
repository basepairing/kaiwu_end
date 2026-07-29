# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
LBCObservationProcess — LBC 蒸馏阶段的 policy observation processor。

obs layout:
    [proprio(45) | height_scan(256) | depth(57600)] = 57901 D

  - proprio       → 直接喂 teacher_actor
  - height_scan   → teacher_encoder → loco_latent_T   (监督 target)
  - depth         → student VisionEncoder → loco_latent_S

切分逻辑见 AlgorithmLBC._split_obs。
"""

from tools.base_env.observation_process import ObservationProcess

from agent_ppo.conf.conf import Config
from agent_ppo.feature.goal_features import build_track_goal_features
from agent_ppo.feature import nav_observation_utils


class LBCObservationProcess(ObservationProcess):
    """LBC 蒸馏阶段专用 policy 观测。"""

    target_group = "policy"
    _HEIGHT_SCAN_START = 45

    def process(self):
        # default_observation() = [proprio | height_scan] by Isaac Lab ObsCfg
        obs = self.default_observation()
        # The new Teacher sees the complete scan.  Set the stage value back to
        # five only when deliberately distilling a legacy masked checkpoint.
        obs = nav_observation_utils.zero_near_height_scan(
            obs,
            self._HEIGHT_SCAN_START,
            near_cols=getattr(Config.CURRENT, "height_scan_near_mask_cols", 0),
        )
        goal_dim = int(getattr(Config.CURRENT, "num_goal_obs", 0))
        if goal_dim > 0:
            if hasattr(self, "goal_position_in_robot_frame"):
                self.goal_position_in_robot_frame()
            goal = build_track_goal_features(self.env, goal_dim)
            obs = self.concatenate_terms(obs, goal)
        # Track-LBC adds noise progressively inside its existing workflow.  Keep
        # only that branch clean here so its warm-up is real and augmentation is
        # not applied twice; standard LBC retains the package's original noise.
        apply_training_augmentation = (
            getattr(Config.CURRENT, "task_type", "standard") != "track"
        )
        depth = nav_observation_utils.depth_camera_image(
            self.env,
            apply_training_augmentation=apply_training_augmentation,
        )
        return self.concatenate_terms(obs, depth)
