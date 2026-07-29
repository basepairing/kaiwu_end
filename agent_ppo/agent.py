#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""


import os

import numpy as np
import torch

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
np.random.seed(0)

import torch.optim as optim

from kaiwudrl.interface.agent import BaseAgent
from agent_ppo.feature.definition import ActData
from agent_ppo.conf.conf import Config, _load_toml
from agent_ppo.model.actor_critic_encoder import ActorCriticEncoder
from agent_ppo.algorithm.algorithm_ppo import AlgorithmPPO
from tools.train_env_conf_validate import check_usr_conf


class Agent(BaseAgent):
    def __init__(self, agent_type="player", device="cuda", logger=None, monitor=None):
        self.cur_model_name = "ActorCriticEncoder"
        self.device = device
        self.logger = logger
        self.monitor = monitor

        usr_conf, usr_conf_file, is_eval, stage = Config.load_conf(self.logger)
        valid, message = check_usr_conf(usr_conf, is_eval, self.logger)
        if not valid:
            self.logger.error(f"check_usr_conf is {valid}, message is {message}, please check {usr_conf_file}")
            raise Exception(f"check_usr_conf is {valid}, message is {message}, please check {usr_conf_file}")

        self.is_eval = is_eval
        self.stage = stage
        env_conf = usr_conf["env"]
        self.num_envs = env_conf["num_envs"]

        # Model architecture dims come from StageConfig (architecture constants,
        # not user-tunable business params). Do NOT read them from TOML.
        # 模型架构维度来自 StageConfig（架构常量，非业务可调参数），不从 TOML 读。
        self.num_actions = stage.num_actions
        self.num_critic_obs = stage.num_critic_observations

        num_proprio = stage.num_proprio_obs
        num_scan = stage.num_scan
        num_goal_obs = getattr(stage, "num_goal_obs", 0)

        # Policy obs layout:
        #   [proprio(45) | height_scan(256)]  = 301 D
        # LBC 阶段观测在 LBCObservationProcess 尾部再拼接 depth，
        # 由 AlgorithmLBC._split_obs 内部切分，不影响这里的 num_obs。
        # 策略观测 = 本体感知 + 扫描 + goal_obs
        self.num_obs = num_proprio + num_scan + num_goal_obs

        # Critic obs layout: [critic_proprio | height_scan] = 316 D
        # critic 观测 = critic_proprio + height_scan
        self.num_critic_obs = stage.num_critic_observations + num_goal_obs

        # Algorithm dispatch
        # 算法分发
        self.algorithm_name = getattr(stage, "algorithm", "ppo")
        self.is_lbc = self.algorithm_name == "lbc_loco"

        if self.is_lbc:
            # LBC 阶段：创建学生 + 教师；不初始化 PPO storage
            self._init_lbc_loco(num_proprio, num_scan, env_conf, stage, usr_conf)
        else:
            self._init_flat(num_proprio, num_scan, stage)

        self.eval_command_override = None
        self.eval_phase_command_enabled = False
        self.eval_pre_maze_command = None
        self.eval_maze_command = None
        self.eval_phase_maze_goal_dist_gate = 14.0
        if is_eval and stage.task_type == "track":
            train_stage_conf = self._load_train_stage_conf(stage)
            rl_nav_conf = train_stage_conf.get("rl_navigation", {}).copy()
            rl_nav_conf.update(usr_conf.get("rl_navigation", {}))
            self.eval_phase_command_enabled = bool(
                rl_nav_conf.get("phase_command_enabled", False)
            )
            self.eval_phase_maze_goal_dist_gate = float(
                rl_nav_conf.get("phase_maze_goal_dist_gate", 14.0)
            )
            pre_range = rl_nav_conf.get("pre_maze_lin_vel_x", [0.75, 1.0])
            maze_range = rl_nav_conf.get("maze_lin_vel_x", [0.45, 0.65])
            if len(pre_range) == 2:
                self.eval_pre_maze_command = torch.tensor(
                    [0.5 * (float(pre_range[0]) + float(pre_range[1])), 0.0, 0.0],
                    device=self.device,
                    dtype=torch.float32,
                )
            if len(maze_range) == 2:
                self.eval_maze_command = torch.tensor(
                    [0.5 * (float(maze_range[0]) + float(maze_range[1])), 0.0, 0.0],
                    device=self.device,
                    dtype=torch.float32,
                )
            if bool(rl_nav_conf.get("eval_command_override", True)):
                cmd = rl_nav_conf.get("eval_command", [0.55, 0.0, 0.0])
                if len(cmd) == 3:
                    self.eval_command_override = torch.tensor(
                        cmd, device=self.device, dtype=torch.float32
                    )
                    self.logger.info(
                        "[RLNavigation] Eval policy command obs override enabled: "
                        f"{cmd}"
                    )

        self.num_steps_per_env = stage.num_steps_per_env
        self.save_interval = stage.model_save_interval

        # LBC: 无 PPO storage 需要初始化
        if not self.is_lbc:
            # Initialize storage
            # 初始化存储
            self.algorithm.init_storage(
                self.num_envs,
                self.num_steps_per_env,
                actor_obs_shape=(self.num_obs,),
                critic_obs_shape=(self.num_critic_obs,),
                action_shape=(self.num_actions,),
                device=self.device,
            )

        super().__init__(agent_type, device, logger, monitor)

    def _load_train_stage_conf(self, stage):
        train_conf_file = (
            f"agent_ppo/conf/train_env_conf_{stage.task_type}_{stage.name}.toml"
        )
        if not os.path.exists(train_conf_file):
            return {}
        try:
            return _load_toml(train_conf_file)
        except Exception as exc:
            if self.logger is not None:
                self.logger.warning(
                    "[RLNavigation] Failed to load train stage config "
                    f"from {train_conf_file}: {exc}"
                )
            return {}

    def _apply_eval_command_to_obs(self, obs):
        if obs is None or obs.shape[-1] < 9:
            return obs
        if (
            self.eval_phase_command_enabled
            and self.eval_pre_maze_command is not None
            and self.eval_maze_command is not None
            and obs.shape[-1] >= 304
        ):
            nav_obs = obs.clone()
            goal_dist = torch.clamp(nav_obs[:, 303], 0.0, 1.0) * 20.0
            maze_phase = goal_dist < self.eval_phase_maze_goal_dist_gate
            pre_command = self.eval_pre_maze_command.to(
                device=obs.device, dtype=obs.dtype
            ).expand(obs.shape[0], -1)
            maze_command = self.eval_maze_command.to(
                device=obs.device, dtype=obs.dtype
            ).expand(obs.shape[0], -1)
            nav_obs[:, 6:9] = torch.where(
                maze_phase.unsqueeze(1), maze_command, pre_command
            )
            return nav_obs
        if self.eval_command_override is None:
            return obs
        nav_obs = obs.clone()
        nav_obs[:, 6:9] = self.eval_command_override.to(
            device=obs.device, dtype=obs.dtype
        )
        return nav_obs

    def _lbc_goal_distance_column(self, obs):
        """Return the normalized goal-distance column for LBC train/deploy layouts."""
        if obs is None or getattr(self.stage, "num_goal_obs", 0) < 3:
            return None
        depth_dim = (
            int(getattr(self.stage, "depth_height", 180))
            * int(getattr(self.stage, "depth_width", 320))
            * int(getattr(self.stage, "depth_channels", 1))
        )
        proprio_dim = int(getattr(self.stage, "proprio_dim", 45))
        scan_dim = int(getattr(self.stage, "scan_dim", 256))
        goal_dim = int(getattr(self.stage, "num_goal_obs", 0))
        train_dim = proprio_dim + scan_dim + goal_dim + depth_dim
        deploy_dim = proprio_dim + goal_dim + depth_dim

        if obs.shape[-1] == train_dim:
            goal_start = proprio_dim + scan_dim
        elif obs.shape[-1] == deploy_dim:
            goal_start = proprio_dim
        else:
            return None
        return goal_start + 2

    def _apply_eval_command_to_lbc_obs(self, obs):
        if obs is None or obs.shape[-1] < 9:
            return obs
        if (
            self.eval_phase_command_enabled
            and self.eval_pre_maze_command is not None
            and self.eval_maze_command is not None
        ):
            goal_dist_col = self._lbc_goal_distance_column(obs)
            if goal_dist_col is not None:
                nav_obs = obs.clone()
                goal_dist = torch.clamp(nav_obs[:, goal_dist_col], 0.0, 1.0) * 20.0
                maze_phase = goal_dist < self.eval_phase_maze_goal_dist_gate
                pre_command = self.eval_pre_maze_command.to(
                    device=obs.device, dtype=obs.dtype
                ).expand(obs.shape[0], -1)
                maze_command = self.eval_maze_command.to(
                    device=obs.device, dtype=obs.dtype
                ).expand(obs.shape[0], -1)
                nav_obs[:, 6:9] = torch.where(
                    maze_phase.unsqueeze(1), maze_command, pre_command
                )
                return nav_obs
        if self.eval_command_override is None:
            return obs
        nav_obs = obs.clone()
        nav_obs[:, 6:9] = self.eval_command_override.to(
            device=obs.device, dtype=obs.dtype
        )
        return nav_obs

    def _init_flat(self, num_proprio, num_scan, stage):
        """
        Initialize single-model (flat) architecture.
        初始化单模型（扁平）架构。

        Asymmetric AC:
          actor : proprio + actor_encoder(scan)                         →  proprio + latent
          critic_use_encoder=False: critic_proprio + scan (raw)         → 316 D
          critic_use_encoder=True : critic_proprio + critic_encoder(scan) → critic_proprio + latent
        """
        num_goal_obs = getattr(stage, "num_goal_obs", 0)
        critic_use_encoder = bool(getattr(stage, "critic_use_encoder", False))

        # Encoder parameters
        latent_dim = getattr(stage, "latent_dim", 32)
        encoder_hidden_dims = getattr(stage, "encoder_hidden_dims", [512, 256])

        # critic_obs 排布: [c_proprio | h_scan]
        critic_proprio_dim = stage.num_critic_observations - num_scan  # 60
        scan_critic_start = critic_proprio_dim                         # 60
        scan_critic_end = scan_critic_start + num_scan                 # 316

        if critic_use_encoder:
            num_critic_input = critic_proprio_dim + latent_dim + num_goal_obs
            critic_scan_slice = (scan_critic_start, scan_critic_end)
        else:
            num_critic_input = self.num_critic_obs
            critic_scan_slice = None

        self.model = ActorCriticEncoder(
            num_proprio=num_proprio,
            num_scan=num_scan,
            num_critic_input=num_critic_input,
            num_actions=self.num_actions,
            num_goal_obs=num_goal_obs,
            critic_use_encoder=critic_use_encoder,
            critic_scan_slice=critic_scan_slice,
            encoder_hidden_dims=encoder_hidden_dims,
            latent_dim=latent_dim,
            actor_hidden_dims=stage.actor_hidden_dims,
            critic_hidden_dims=stage.critic_hidden_dims,
            activation=stage.activation,
            init_noise_std=getattr(stage, "init_noise_std", 1.0),
        ).to(self.device)

        self.logger.info(f"Actor Encoder : {self.model.encoder}")
        if critic_use_encoder:
            self.logger.info(f"Critic Encoder: {self.model.critic_encoder}")
        self.logger.info(f"Actor MLP : {self.model.actor}")
        self.logger.info(f"Critic MLP: {self.model.critic}  (input={num_critic_input})")

        params = [{"params": self.model.parameters(), "name": "actor_critic"}]
        self.optimizer = optim.Adam(params, lr=stage.lr)

        self.algorithm = AlgorithmPPO(
            model=self.model,
            optimizer=self.optimizer,
            device=self.device,
            logger=self.logger,
            monitor=self.monitor,
            learning_rate=stage.lr,
            clip_param=getattr(stage, "clip_param", 0.2),
            entropy_coef=getattr(stage, "entropy_coef", 0.01),
            desired_kl=getattr(stage, "desired_kl", 0.01),
            num_mini_batches=stage.num_mini_batches,
            num_learning_epochs=stage.num_learning_epochs,
        )

    def _init_lbc_loco(self, num_proprio, num_scan, env_conf, stage, usr_conf):
        """
        Initialize LBC Loco stage (vision distillation, pure supervised).
        初始化 LBC Loco 阶段（视觉蒸馏，纯监督学习）。

        - Teacher: DmEncoder + teacher_actor (frozen, loaded from locomotion ckpt)
        - Student: VisionEncoder (CNN+LSTM), trainable
        - Algorithm: AlgorithmLBC (pure supervised MSE)
        - 教师：DmEncoder + teacher_actor（冻结，从 locomotion ckpt 加载）
        - 学生：VisionEncoder (CNN+LSTM)，可训练
        - 算法：AlgorithmLBC（纯监督 MSE）

        Does not create ActorCriticEncoder / AlgorithmPPO / RolloutStorage。
        """
        import torch.nn as _nn
        from agent_ppo.model.vision_encoder import DmEncoder, VisionEncoder
        from agent_ppo.algorithm.algorithm_lbc import AlgorithmLBC

        lbc_conf = usr_conf.get(stage.name, {}) if isinstance(usr_conf, dict) else {}
        num_goal_obs = int(getattr(stage, "num_goal_obs", 0))

        # 1. 学生：VisionEncoder (CNN + LSTM)
        #    LSTM 输入 = cat(cnn_feat, proprio)
        self.vision_encoder = VisionEncoder(
            image_shape=(stage.depth_height, stage.depth_width, stage.depth_channels),
            proprio_dim=stage.proprio_dim,
            cnn_output_dim=stage.cnn_output_dim,
            rnn_hidden_dim=stage.lstm_hidden_size,
            rnn_num_layers=stage.lstm_num_layers,
            rnn_output_dim=stage.latent_dim,
            use_lstm=True,
        ).to(self.device)

        # 2. 教师 Encoder：DmEncoder（与 ActorCriticEncoder.encoder 结构一致，便于权重拆分）
        # 注：DmEncoder / VisionEncoder 内部强制 L2 归一化，无需也不可关闭
        # （teacher_actor 依赖单位向量输入）
        self.teacher_encoder = DmEncoder(
            input_dim=stage.scan_dim,
            hidden_dims=tuple(stage.teacher_encoder_hidden_dims),
            output_dim=stage.latent_dim,
        ).to(self.device)

        # 3. 教师 Actor：复刻 ActorCriticEncoder.actor 结构
        #    actor = Sequential(Linear(77,h0), Act, Linear(h0,h1), Act, Linear(h1,h2), Act, Linear(h2,num_actions))
        activation_map = {"elu": _nn.ELU, "relu": _nn.ReLU, "tanh": _nn.Tanh}
        Act = activation_map.get(stage.teacher_actor_activation, _nn.ELU)

        actor_input_dim = stage.proprio_dim + stage.latent_dim + num_goal_obs
        hidden = list(stage.teacher_actor_hidden_dims)
        layers = []
        prev = actor_input_dim
        for h in hidden:
            layers.append(_nn.Linear(prev, h))
            layers.append(Act())
            prev = h
        layers.append(_nn.Linear(prev, self.num_actions))
        self.teacher_actor = _nn.Sequential(*layers).to(self.device)

        self.logger.info(f"[LBC-Loco] VisionEncoder:\n{self.vision_encoder}")
        self.logger.info(f"[LBC-Loco] Teacher Encoder (DmEncoder):\n{self.teacher_encoder}")
        self.logger.info(f"[LBC-Loco] Teacher Actor:\n{self.teacher_actor}")

        # 4. AlgorithmLBC（优化器只含 vision_encoder）
        self.algorithm = AlgorithmLBC(
            vision_encoder=self.vision_encoder,
            teacher_encoder=self.teacher_encoder,
            teacher_actor=self.teacher_actor,
            device=self.device,
            learning_rate=stage.lr,
            latent_dim=stage.latent_dim,
            max_grad_norm=float(lbc_conf.get("max_grad_norm", stage.max_grad_norm)),
            proprio_dim=stage.proprio_dim,
            scan_dim=stage.scan_dim,
            num_goal_obs=num_goal_obs,
            depth_shape=(stage.depth_height, stage.depth_width, stage.depth_channels),
            action_consistency_weight=float(lbc_conf.get("action_consistency_weight", 0.0)),
            latent_cosine_weight=float(lbc_conf.get("latent_cosine_weight", 0.0)),
            temporal_consistency_weight=float(lbc_conf.get("temporal_consistency_weight", 0.0)),
            action_bound_weight=float(lbc_conf.get("action_bound_weight", 0.0)),
            action_slew_weight=float(lbc_conf.get("action_slew_weight", 0.0)),
            action_soft_limit=float(lbc_conf.get("action_soft_limit", 2.5)),
            hard_sample_weight=float(lbc_conf.get("hard_sample_weight", 0.0)),
            latent_temperature=float(lbc_conf.get("latent_temperature", 1.5)),
            action_temperature=float(lbc_conf.get("action_temperature", 1.25)),
        )

        # 为与 PPO 路径下某些属性兼容，point self.model 到学生
        self.model = self.vision_encoder

    def exploit(self, list_obs_data):
        """
        Exploit learned policy for action selection in evaluation mode.
        在评估模式下利用已学习的策略进行动作选择。
        """
        (obs) = list_obs_data
        with torch.no_grad():
            if self.is_lbc:
                return self._exploit_lbc_loco(obs)
            obs = self._apply_eval_command_to_obs(obs)
            actions = self.algorithm.actor_critic.act_inference(obs)
            return [ActData(action=actions)]

    def _exploit_lbc_loco(self, obs):
        """LBC Loco eval: 学生 VisionEncoder 闭环推理。

        obs: flat tensor [B, proprio+scan+depth] = [B, 57901]
        Returns: [ActData(action=joint_actions[B, 12])]
        """
        if self.is_eval and self.stage.task_type == "track":
            obs = self._apply_eval_command_to_lbc_obs(obs)
        return [ActData(action=self.algorithm.act_student(obs))]

    def learn(self, list_sample_data=None):
        """
        Trigger learning process using sample data.
        使用样本数据触发学习过程。

        LBC 阶段：训练在 lbc_workflow 中直接调用 algorithm.update(obs)，
                  不经 agent.learn；此处 no-op 作为安全保护。
        """
        if self.is_lbc:
            return None
        return self.algorithm.learn()

    def predict(self, list_obs_data):
        """
        Generate predictions with actor-critic network.
        使用 actor-critic 网络生成预测。

        LBC 阶段：由 lbc_workflow 直接调用 algorithm.act_teacher/update，
                  此处不使用。调用时抛出明确错误。
        """
        if self.is_lbc:
            raise RuntimeError(
                "agent.predict() is not used in LBC stage; lbc_workflow calls "
                "algorithm.act_teacher/update directly."
            )
        (obs, critic_obs) = list_obs_data
        with torch.no_grad():
            if self.is_eval:
                obs = self._apply_eval_command_to_obs(obs)
            hidden_states = None
            if getattr(self.algorithm.actor_critic, "is_recurrent", False):
                current_hidden = self.algorithm.actor_critic.get_hidden_states()
                if current_hidden is None or current_hidden[0].shape[1] != obs.shape[0]:
                    self.algorithm.actor_critic._init_hidden_states(
                        obs.shape[0], obs.device, obs.dtype
                    )
                    current_hidden = self.algorithm.actor_critic.get_hidden_states()
                hidden_states = tuple(
                    state.detach().clone() for state in current_hidden
                )

            actions = self.algorithm.actor_critic.act(obs)
            values = self.algorithm.actor_critic.evaluate(critic_obs)
            log_probs = self.algorithm.actor_critic.get_actions_log_prob(actions)
            action_mean = self.algorithm.actor_critic.action_mean.detach()
            action_std = self.algorithm.actor_critic.action_std.detach()
            return (
                actions,
                values,
                log_probs,
                action_mean,
                action_std,
                obs.detach(),
                critic_obs.detach(),
                hidden_states,
            )

    def save_model(self, path=None, id="1"):
        """
        Save model checkpoint.
        保存模型 checkpoint。

        Path is driven by stage.ckpt_name:
          - LocomotionConfig  → model.ckpt-locomotion-{id}.pkl
          - LBCLocoConfig     → model.ckpt-lbc-loco-{id}.pkl
        """
        path = self._resolve_checkpoint_dir(path, create=True)
        ckpt_name = getattr(self.stage, "ckpt_name", "") or ""
        if ckpt_name:
            model_file_path = os.path.join(path, f"{ckpt_name}-{str(id)}.pkl")
        else:
            model_file_path = os.path.join(path, f"model.ckpt-{str(id)}.pkl")

        if self.is_lbc:
            # LBC saves via algorithm.save which writes the full LBC dict
            # (vision_encoder + teachers + optimizer + iter).
            self.algorithm.save(
                model_file_path,
                format_tag=self.algorithm_name,
                iteration=self.algorithm.current_iteration,
            )
            self.logger.info(f"[{self.algorithm_name}] save {model_file_path} successfully")
            platform_alias = os.path.join(path, f"model.ckpt-{str(id)}.pkl")
            if os.path.abspath(platform_alias) != os.path.abspath(model_file_path):
                self.algorithm.save(
                    platform_alias,
                    format_tag=self.algorithm_name,
                    iteration=self.algorithm.current_iteration,
                )
                self.logger.info(
                    f"[{self.algorithm_name}] save platform alias "
                    f"{platform_alias} successfully"
                )
        else:
            torch.save(self.model.state_dict(), model_file_path)
            file_size = os.path.getsize(model_file_path)
            self.logger.info(
                f"save model {model_file_path} successfully, size={file_size} bytes"
            )

        # Side model: only standard LBC has a goal-free locomotion teacher.
        # Track-LBC teacher_actor consumes [proprio | latent | goal], so saving it
        # as model.ckpt-locomotion-* would create a misleading incompatible ckpt.
        if not getattr(self.stage, "teacher_ckpt_name", None):
            self._save_side_locomotion(path, id)

    @staticmethod
    def _resolve_checkpoint_dir(path, create=False):
        """Resolve the framework checkpoint directory with a local fallback."""
        checkpoint_dir = path or os.environ.get("KAIWU_MODEL_CKPT_DIR")
        if not checkpoint_dir:
            checkpoint_dir = os.path.join(os.path.dirname(__file__), "ckpt")
        checkpoint_dir = os.path.abspath(checkpoint_dir)
        if create:
            os.makedirs(checkpoint_dir, exist_ok=True)
        return checkpoint_dir

    def _save_side_locomotion(self, path, id):
        """保存 lbc_loco 教师为 locomotion 形态的 side ckpt。

        仅当 teacher_encoder / teacher_actor 都已初始化（即 lbc_loco 阶段）时触发，
        输出 model.ckpt-locomotion-{id}.pkl，key 前缀重映射为 encoder.*/actor.*。

        :param path: checkpoint 保存目录
        :param id: checkpoint 编号
        """
        if not (hasattr(self, "teacher_encoder") and hasattr(self, "teacher_actor")):
            return

        loco_path = f"{path}/model.ckpt-locomotion-{str(id)}.pkl"
        loco_state = {}
        for k, v in self.teacher_encoder.state_dict().items():
            encoder_key = k.removeprefix("mlp.")
            loco_state[f"encoder.{encoder_key}"] = v
        for k, v in self.teacher_actor.state_dict().items():
            loco_state[f"actor.{k}"] = v
        torch.save(loco_state, loco_path)
        self.logger.info(
            f"save side: loco teacher (encoder.*/actor.*) {loco_path} successfully"
        )

    def load_model(self, path=None, id="1"):
        """
        Load model checkpoint.
        加载模型 checkpoint。

        Locomotion (flat)  : model.ckpt-locomotion-{id}.pkl
        LBC Loco (train)   : main ckpt (model.ckpt-lbc-loco-{id}.pkl) 存在则续训；
                             否则 fallback 到 model.ckpt-locomotion-{id}.pkl 拆分教师。
        LBC Loco (eval)    : 只加载 vision_encoder + teacher_actor（模拟真机视角）。
        """
        path = self._resolve_checkpoint_dir(path, create=False)
        if self.is_lbc:
            self._load_lbc_loco(path, id)
            return
        self._load_flat(path, id)

    def _load_flat(self, path, id):
        """Load single-model checkpoint."""
        ckpt_name = getattr(self.stage, "ckpt_name", "") or ""
        checkpoint_id = str(id)
        candidate_prefixes = []
        if ckpt_name:
            candidate_prefixes.append(ckpt_name)
        candidate_prefixes.extend(
            [
                "model.ckpt-nav",
                "model.ckpt-track-nav",
                "model.ckpt",
                "model.ckpt-locomotion",
            ]
        )

        candidate_paths = []
        seen = set()
        for prefix in candidate_prefixes:
            candidate = os.path.join(path, f"{prefix}-{checkpoint_id}.pkl")
            norm = os.path.abspath(candidate)
            if norm not in seen:
                candidate_paths.append(candidate)
                seen.add(norm)

        model_file_path = next(
            (candidate for candidate in candidate_paths if os.path.exists(candidate)),
            None,
        )
        if model_file_path is None:
            raise FileNotFoundError(
                f"No flat checkpoint found for id={checkpoint_id}; tried {candidate_paths}"
            )
        if self.cur_model_name == model_file_path:
            self.logger.info(f"current model is {model_file_path}, so skip load model")
            return

        pretrained = torch.load(model_file_path, map_location=self.device)
        current_state = self.model.state_dict()

        if self._ckpt_exact_match(pretrained, current_state):
            self.model.load_state_dict(pretrained)
            self.logger.info(f"load model {model_file_path} successfully (exact match)")
        else:
            self._load_model_partial(self.model, pretrained, model_file_path)

        self._enforce_action_std_bounds()
        self.cur_model_name = model_file_path

    def _enforce_action_std_bounds(self):
        min_std_cfg = getattr(self.stage, "min_normalized_std", None)
        max_std_cfg = getattr(self.stage, "max_normalized_std", None)
        if min_std_cfg is None and max_std_cfg is None:
            return

        with torch.no_grad():
            if hasattr(self.model, "std"):
                std = torch.nan_to_num(
                    self.model.std.data,
                    nan=1.0,
                    posinf=1.0e6,
                    neginf=0.0,
                )
                if min_std_cfg is not None:
                    min_std = torch.tensor(
                        min_std_cfg, device=self.device, dtype=std.dtype
                    )
                    if min_std.shape == std.shape:
                        std = torch.maximum(std, min_std)
                if max_std_cfg is not None:
                    max_std = torch.tensor(
                        max_std_cfg, device=self.device, dtype=std.dtype
                    )
                    if max_std.shape == std.shape:
                        std = torch.minimum(std, max_std)
                self.model.std.data.copy_(std)
            elif hasattr(self.model, "log_std"):
                log_std = torch.nan_to_num(
                    self.model.log_std.data,
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                if min_std_cfg is not None:
                    min_std = torch.tensor(
                        min_std_cfg, device=self.device, dtype=log_std.dtype
                    )
                    if min_std.shape == log_std.shape:
                        log_std = torch.maximum(log_std, torch.log(min_std))
                if max_std_cfg is not None:
                    max_std = torch.tensor(
                        max_std_cfg, device=self.device, dtype=log_std.dtype
                    )
                    if max_std.shape == log_std.shape:
                        log_std = torch.minimum(log_std, torch.log(max_std))
                self.model.log_std.data.copy_(log_std)

            self.logger.info(
                f"[PPO] action std bounds enforced: "
                f"min={min_std_cfg}, max={max_std_cfg}"
            )

    def _load_lbc_loco(self, path, id):
        """LBC Loco 模型加载，按 is_eval 分发训练期 / eval 两条路径。

        Eval 路径（模拟真机视角）:
            必须有 main ckpt (model.ckpt-lbc-loco-{id}.pkl)
            → 仅加载 vision_encoder + teacher_actor（不加载 teacher_encoder）
            → 真机没有 height_scan，teacher_encoder 永远不会被调用

        训练期路径:
            P1 (续训): main ckpt → algorithm.load(...)，全部恢复
            P2 (首训): model.ckpt-locomotion-{id}.pkl → 按前缀拆分教师
            miss: FileNotFoundError
        """
        ckpt_name = getattr(self.stage, "ckpt_name", "") or "model.ckpt-lbc-loco"
        teacher_ckpt_name = getattr(self.stage, "teacher_ckpt_name", None)
        checkpoint_id = str(id)
        available_files = sorted(os.listdir(path)) if os.path.isdir(path) else []

        def _paths_for_prefix(prefix):
            return [os.path.join(path, f"{prefix}-{checkpoint_id}.pkl")]

        def _dedupe(paths):
            out, seen = [], set()
            for item in paths:
                norm = os.path.abspath(item)
                if norm not in seen:
                    seen.add(norm)
                    out.append(item)
            return out

        discovered_paths = [
            os.path.join(path, name)
            for name in available_files
            if name.lower().endswith((f"-{checkpoint_id}.pkl", f"_{checkpoint_id}.pkl"))
        ]
        main_paths = _dedupe(
            _paths_for_prefix(ckpt_name)
            + _paths_for_prefix("model.ckpt")
            + discovered_paths
        )
        teacher_paths = _dedupe(
            ([_paths_for_prefix(teacher_ckpt_name)[0]] if teacher_ckpt_name else [])
            + _paths_for_prefix("model.ckpt-nav")
            + _paths_for_prefix("model.ckpt-track-nav")
            + _paths_for_prefix("model.ckpt-locomotion")
            + _paths_for_prefix("model.ckpt")
            + discovered_paths
        )

        def _is_lbc_checkpoint(candidate):
            if not os.path.exists(candidate):
                return False
            try:
                checkpoint = torch.load(
                    candidate, weights_only=False, map_location=self.device
                )
            except Exception:
                return False
            return (
                isinstance(checkpoint, dict)
                and checkpoint.get("format") == self.algorithm_name
            )

        def _first_lbc_checkpoint(candidates):
            return next(
                (
                    candidate
                    for candidate in candidates
                    if os.path.isfile(candidate) and _is_lbc_checkpoint(candidate)
                ),
                None,
            )

        # Eval 路径：模拟真机视角
        is_eval = getattr(self, "is_eval", False)
        if is_eval:
            main_path = _first_lbc_checkpoint(main_paths)
            if main_path is None:
                raise FileNotFoundError(
                    f"[LBC-Loco eval] Required vision ckpt not found; tried {main_paths}. "
                    f"Available files: {available_files}. "
                    f"Eval mode simulates real-robot deployment and cannot fall back to "
                    f"teacher-only ckpt."
                )
            self._load_lbc_loco_for_eval(main_path)
            self.cur_model_name = main_path
            return

        train_stage_conf = self._load_train_stage_conf(self.stage)
        stage_lbc_conf = train_stage_conf.get(self.stage.name, {})
        start_from_teacher = bool(stage_lbc_conf.get("start_from_teacher", False))
        teacher_path = next(
            (
                candidate
                for candidate in teacher_paths
                if os.path.exists(candidate) and not _is_lbc_checkpoint(candidate)
            ),
            None,
        )

        main_path = _first_lbc_checkpoint(main_paths)

        # Fresh distillation always leaves the student and optimizer at their
        # new initialization. Prefer a standalone Teacher; otherwise recover
        # the frozen Teacher embedded in an older LBC checkpoint.
        if start_from_teacher:
            if teacher_path is not None:
                self.algorithm.load_teacher_from_locomotion_ckpt(teacher_path)
                self.cur_model_name = teacher_path
                source_kind = "standalone Teacher"
            elif main_path is not None:
                self.algorithm.load_teacher_from_lbc_ckpt(main_path)
                self.cur_model_name = main_path
                source_kind = "Teacher embedded in LBC checkpoint"
            else:
                raise FileNotFoundError(
                    f"[LBC-Loco] start_from_teacher=true but no Teacher source "
                    f"was found in {path}/. Available files: {available_files}."
                )
            self.logger.info(
                f"[LBC-Loco] start_from_teacher=true: loaded {source_kind} "
                f"from {self.cur_model_name}; student randomly initialized."
            )
            return

        # 训练期路径 P1: 续训 main ckpt
        if main_path is not None:
            self.algorithm.load(
                main_path,
                expected_format=self.algorithm_name,
                load_optimizer=True,
            )
            self.cur_model_name = main_path
            self.logger.info(
                f"[LBC-Loco] Loaded main ckpt {main_path} "
                f"(iter={self.algorithm.current_iteration})"
            )
            return

        # 训练期路径 P2: locomotion ckpt
        if teacher_path is not None:
            self.algorithm.load_teacher_from_locomotion_ckpt(teacher_path)
            self.cur_model_name = teacher_path
            self.logger.info(
                f"[LBC-Loco] Teacher loaded by splitting flat ckpt {teacher_path}; "
                f"student randomly initialized."
            )
            return

        raise FileNotFoundError(
            f"[LBC-Loco] No ckpt found in {path}/: "
            f"tried {main_paths} (resume) and "
            f"{teacher_paths} (first-train teacher). Available files: {available_files}."
        )

    def _load_lbc_loco_for_eval(self, vision_path):
        """Eval 模式：模拟真机视角，只加载 vision_encoder + teacher_actor。

        真机部署时 teacher_encoder（吃 height_scan）不存在，故 eval 也不加载它。
        """
        ckpt = torch.load(vision_path, weights_only=False, map_location=self.device)
        got = ckpt.get("format")
        if got != self.algorithm_name:
            raise ValueError(
                f"Ckpt format mismatch: expected '{self.algorithm_name}', got '{got}' "
                f"at {vision_path}."
            )
        checkpoint_goal_dim = int(ckpt.get("goal_dim", 0))
        expected_goal_dim = int(getattr(self.stage, "num_goal_obs", 0))
        if checkpoint_goal_dim != expected_goal_dim:
            raise ValueError(
                f"LBC checkpoint goal_dim mismatch: expected {expected_goal_dim}, "
                f"got {checkpoint_goal_dim} at {vision_path}"
            )

        # 学生 VisionEncoder：真机推理主角
        if "vision_encoder_state_dict" not in ckpt:
            raise KeyError(f"vision_encoder_state_dict missing in {vision_path}")
        self.vision_encoder.load_state_dict(ckpt["vision_encoder_state_dict"])
        self.algorithm.student_checkpoint_loaded = True
        self.vision_encoder.eval()
        self.vision_encoder.reset_hidden_state(batch_size=self.num_envs, device=self.device)

        # 教师 Actor：latent → joint 的解码器，真机仍需要
        if "teacher_actor_state_dict" not in ckpt:
            raise KeyError(f"teacher_actor_state_dict missing in {vision_path}")
        self.teacher_actor.load_state_dict(ckpt["teacher_actor_state_dict"])
        self.teacher_actor.eval()

        # teacher_encoder 不加载 —— 真机无 height_scan
        self.logger.info(
            f"[LBC-Loco eval] Loaded student + teacher_actor from {vision_path} "
            f"(teacher_encoder NOT loaded — simulates real-robot view)"
        )

    @staticmethod
    def _ckpt_exact_match(pretrained: dict, current_state: dict) -> bool:
        """判断 ckpt 是否与当前模型 state_dict 完全对齐（key 集合相同 + 所有 shape 相同）。"""
        if set(pretrained.keys()) != set(current_state.keys()):
            return False
        return all(pretrained[k].shape == current_state[k].shape for k in pretrained)

    def _load_model_partial(self, model, pretrained, model_file_path):
        """
        Partial checkpoint loading for cross-stage transfer.
        部分加载 checkpoint，用于跨阶段迁移。
        """
        current_state = model.state_dict()
        loaded_keys = []
        partial_keys = []
        skipped_keys = []

        for key in current_state:
            if key not in pretrained:
                skipped_keys.append(key)
                continue

            old_param = pretrained[key]
            new_param = current_state[key]

            if old_param.shape == new_param.shape:
                new_param.copy_(old_param)
                loaded_keys.append(key)
            else:
                with torch.no_grad():
                    new_param.zero_()
                    slices = tuple(slice(0, min(o, n)) for o, n in zip(old_param.shape, new_param.shape))
                    new_param[slices] = old_param[slices]
                partial_keys.append(f"{key} {list(old_param.shape)}→{list(new_param.shape)}")

        model.load_state_dict(current_state)

        self.logger.info(
            f"Partial load model {model_file_path}: "
            f"{len(loaded_keys)} exact, {len(partial_keys)} partial, {len(skipped_keys)} skipped"
        )
        for info in partial_keys:
            self.logger.info(f"  Partial: {info}")
