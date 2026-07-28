"""Regression checks for Track teacher-to-student visual distillation."""

from pathlib import Path
import importlib.util
import sys
import tomllib
import unittest

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent_ppo.conf.conf import (  # noqa: E402
    Config,
    TrackLBCLocoConfig,
    _apply_eval_depth_camera_override,
)

algorithm_spec = importlib.util.spec_from_file_location(
    "algorithm_lbc_under_test", ROOT / "agent_ppo" / "algorithm" / "algorithm_lbc.py"
)
algorithm_module = importlib.util.module_from_spec(algorithm_spec)
algorithm_spec.loader.exec_module(algorithm_module)
AlgorithmLBC = algorithm_module.AlgorithmLBC


class TrackStudentDistillationConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = (
            ROOT / "agent_ppo" / "conf" / "train_env_conf_track_track_lbc_loco.toml"
        )
        with config_path.open("rb") as config_file:
            cls.config = tomllib.load(config_file)

    def test_selects_track_visual_distillation_stage(self):
        self.assertIs(Config.CURRENT, TrackLBCLocoConfig)
        self.assertEqual(TrackLBCLocoConfig.task_type, "track")
        self.assertEqual(TrackLBCLocoConfig.algorithm, "lbc_loco")
        self.assertEqual(
            TrackLBCLocoConfig.ckpt_name, "model.ckpt-track-lbc-loco"
        )

    def test_distillation_matches_teacher_command_distribution(self):
        self.assertNotIn("sub_terrains_random", self.config["terrain"]["track"])
        commands = self.config["commands"]
        self.assertEqual(commands["limit"]["lin_vel_x"], [0.0, 0.8])
        self.assertEqual(commands["ranges"]["lin_vel_x"], [0.8, 0.8])
        self.assertTrue(self.config["rl_navigation"]["eval_command_override"])
        self.assertEqual(
            self.config["rl_navigation"]["eval_command"], [0.55, 0.0, 0.0]
        )

    def test_depth_camera_matches_robot_calibration(self):
        camera = self.config["camera"]["depth_camera"]
        self.assertEqual(camera["offset_pos"], [0.377246, 0.025511, 0.022645])
        self.assertEqual(
            camera["offset_rot"],
            [0.944077, 0.026107, 0.321230, -0.069630],
        )

    def test_eval_depth_camera_overrides_platform_defaults(self):
        eval_config = {
            "env_conf": {"task_name": "Unitree-Go2-Velocity-Camera"},
            "terrain": {"mode": "standard"},
            "camera": {
                "depth_camera": {
                    "offset_pos": [0.0, 0.0, 0.0],
                    "offset_rot": [1.0, 0.0, 0.0, 0.0],
                }
            },
        }

        _apply_eval_depth_camera_override(eval_config, logger=None)

        self.assertEqual(eval_config["terrain"]["mode"], "track")
        self.assertEqual(
            eval_config["camera"]["depth_camera"]["offset_pos"],
            [0.377246, 0.025511, 0.022645],
        )
        self.assertEqual(
            eval_config["camera"]["depth_camera"]["offset_rot"],
            [0.944077, 0.026107, 0.321230, -0.069630],
        )

    def test_distillation_uses_closed_loop_sequence_dagger(self):
        distillation = self.config["track_lbc_loco"]
        self.assertFalse(distillation["student_drive"])
        self.assertTrue(distillation["dagger_training"])
        self.assertTrue(distillation["sequence_training"])
        self.assertGreaterEqual(distillation["student_score_eval_envs"], 4)
        self.assertGreaterEqual(distillation["sequence_replay_envs"], 16)
        self.assertGreaterEqual(distillation["tbptt_steps"], 16)
        self.assertGreater(distillation["dagger_start_ratio"], 0.0)
        self.assertEqual(distillation["dagger_end_ratio"], 1.0)
        self.assertTrue(distillation["rescue_enabled"])

    def test_closed_loop_failure_gates_student_takeover(self):
        distillation = self.config["track_lbc_loco"]
        self.assertTrue(distillation["competence_gate_enabled"])
        self.assertLessEqual(distillation["competence_initial_cap"], 0.15)
        self.assertLess(distillation["competence_max_failure_rate"], 0.5)
        self.assertGreater(distillation["action_tail_weight"], 0.0)
        self.assertGreater(distillation["action_overshoot_weight"], 0.0)
        self.assertTrue(distillation["student_action_guard_enabled"])
        self.assertLess(
            distillation["student_action_guard_min_margin"],
            distillation["student_action_guard_max_margin"],
        )

    def test_tail_loss_targets_rare_joint_outliers(self):
        teacher = torch.zeros(10, 12)
        student = teacher.clone()
        student[0, 0] = 6.0
        algorithm = AlgorithmLBC.__new__(AlgorithmLBC)
        algorithm.action_tail_fraction = 0.10
        loss = algorithm._action_tail_loss(student, teacher)
        self.assertGreater(float(loss), 0.0)

    def test_optimizer_updates_only_student_parameters(self):
        student = nn.Linear(4, 2)
        teacher_encoder = nn.Linear(4, 2)
        teacher_actor = nn.Linear(2, 1)
        algorithm = AlgorithmLBC(
            vision_encoder=student,
            teacher_encoder=teacher_encoder,
            teacher_actor=teacher_actor,
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            latent_dim=2,
            depth_shape=(1, 1, 1),
        )

        optimized = {
            id(parameter)
            for group in algorithm.optimizer.param_groups
            for parameter in group["params"]
        }
        self.assertEqual(optimized, {id(parameter) for parameter in student.parameters()})
        self.assertTrue(all(not p.requires_grad for p in teacher_encoder.parameters()))
        self.assertTrue(all(not p.requires_grad for p in teacher_actor.parameters()))


if __name__ == "__main__":
    unittest.main()
