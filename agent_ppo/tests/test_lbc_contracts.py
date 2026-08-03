import math
import pathlib
import tomllib
import unittest

import torch

from agent_ppo.conf.conf import Config, TrackLBCLocoConfig
from agent_ppo.feature.lbc_command_adapter import (
    GoalCommandAdapter,
    episode_reset_mask_from_proprio,
)
from agent_ppo.feature.lbc_sensor_augmentation import LBCSensorAugmenter
from agent_ppo.feature.nav_observation_utils import depth_camera_image
from agent_ppo.workflow.lbc_workflow import _validate_level_mix


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TRACK_LBC_TOML = (
    REPO_ROOT / "agent_ppo" / "conf" / "train_env_conf_track_track_lbc_loco.toml"
)


class _CameraData:
    def __init__(self, depth):
        self.output = {"depth": depth}


class _Camera:
    def __init__(self, depth):
        self.data = _CameraData(depth)


class _Scene:
    def __init__(self, depth):
        self.sensors = {"depth_camera": _Camera(depth)}


class _Env:
    def __init__(self, depth):
        self.scene = _Scene(depth)


class _TinyStage:
    proprio_dim = 45
    scan_dim = 256
    num_goal_obs = 3
    depth_height = 2
    depth_width = 2
    depth_channels = 1


class LBCContractTests(unittest.TestCase):
    def setUp(self):
        with TRACK_LBC_TOML.open("rb") as stream:
            self.conf = tomllib.load(stream)

    def test_track_lbc_stage_and_camera_match_evaluation_contract(self):
        self.assertIs(Config.CURRENT, TrackLBCLocoConfig)
        self.assertEqual(
            self.conf["camera"]["depth_camera"]["offset_pos"],
            [0.380194, 0.021823, 0.037754],
        )
        self.assertEqual(
            self.conf["camera"]["depth_camera"]["offset_rot"],
            [0.941876, 0.027666, 0.327860, -0.067912],
        )
        self.assertTrue(self.conf["track_lbc_loco"]["sequence_training"])
        self.assertTrue(self.conf["track_lbc_loco"]["dagger_training"])
        self.assertTrue(
            self.conf["track_lbc_loco"]["online_update_with_sequence"]
        )
        self.assertEqual(
            self.conf["track_lbc_loco"]["online_update_interval"], 1
        )
        self.assertGreater(
            self.conf["track_lbc_loco"]["lr_schedule_iterations"],
            self.conf["track_lbc_loco"]["max_iterations"],
        )
        self.assertEqual(
            self.conf["track_lbc_loco"]["initialization_mode"],
            "fresh_teacher",
        )
        self.assertEqual(self.conf["env"]["episode_length_s"], 120.0)
        self.assertEqual(
            self.conf["commands"]["ranges"]["ang_vel_yaw"],
            self.conf["commands"]["limit"]["ang_vel_z"],
        )
        self.assertEqual(
            self.conf["lbc_real_sensor_augmentation"]["uwb_command"]["max_wz"],
            self.conf["commands"]["limit"]["ang_vel_z"][1],
        )

    def test_scored_terrain_levels_are_present_and_normalized(self):
        mix = self.conf["terrain"]["level_mix"]
        _validate_level_mix(self.conf)
        self.assertTrue({0, 1, 2, 3}.issubset(set(mix["levels"])))
        self.assertAlmostEqual(sum(mix["weights"]), 1.0, places=7)
        self.assertEqual(self.conf["terrain"]["max_init_terrain_level"], 3)

    def test_depth_preprocessing_is_deterministic_and_finite(self):
        depth = torch.tensor(
            [[[[2.5], [5.0], [-1.0], [float("nan")]],
              [[float("inf")], [0.0], [4.0], [6.0]]]],
            dtype=torch.float32,
        )
        original = depth.clone()
        env = _Env(depth)
        first = depth_camera_image(env)
        env._is_training = True
        second = depth_camera_image(env)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.isfinite(first).all())
        self.assertEqual(first.shape, (1, 8))
        self.assertAlmostEqual(first[0, 0].item(), 0.5)
        self.assertAlmostEqual(first[0, 6].item(), 0.8)
        self.assertTrue(torch.equal(first[0, [1, 2, 3, 4, 5, 7]], torch.zeros(6)))
        self.assertTrue(torch.allclose(depth, original, equal_nan=True))

    def test_height_scan_cannot_change_student_visible_command(self):
        command_conf = {
            "enabled": True,
            "max_vx": 0.55,
            "max_vy": 0.0,
            "max_wz": 0.4,
            "yaw_kp": 0.8,
            "yaw_deadband_rad": 0.06,
            "yaw_ema_alpha": 0.22,
            "stop_distance": 0.2,
            "stop_exit_distance": 0.5,
            "slow_distance": 1.0,
            "heading_slow_angle_rad": 0.9,
            "min_heading_scale": 0.15,
            "maze_goal_distance_m": 20.0,
            "maze_max_vx": 0.22,
        }
        conf = {
            "enabled": True,
            "depth": {
                "pixel_dropout_prob": 0.0,
                "gaussian_noise_scale": 0.0,
                "block_occlusion_prob": 0.0,
                "stale_burst_start_prob": 0.0,
                "zero_burst_start_prob": 0.0,
            },
            "uwb": {
                "update_interval_steps": [1, 1],
                "bearing_noise_std_rad": 0.0,
                "distance_noise_std_m": 0.0,
                "stale_burst_start_prob": 0.0,
                "jump_burst_start_prob": 0.0,
                "dropout_burst_start_prob": 0.0,
            },
            "uwb_command": command_conf,
        }
        dim = 45 + 256 + 3 + 4
        low_scan = torch.zeros(1, dim)
        high_scan = low_scan.clone()
        high_scan[:, 45:301] = torch.linspace(-5.0, 5.0, 256)
        goal = torch.tensor([[0.1, 0.02, 0.1]])
        low_scan[:, 301:304] = goal
        high_scan[:, 301:304] = goal

        first = LBCSensorAugmenter(conf, _TinyStage, 1, "cpu")
        second = LBCSensorAugmenter(conf, _TinyStage, 1, "cpu")
        out_low, _ = first.apply(low_scan)
        out_high, _ = second.apply(high_scan)
        self.assertTrue(torch.allclose(out_low[:, 6:9], out_high[:, 6:9]))

        eval_adapter = GoalCommandAdapter(command_conf, 1, "cpu")
        self.assertEqual(eval_adapter.contract(), command_conf)
        self.assertTrue(
            torch.allclose(out_low[:, 6:9], eval_adapter(goal), atol=1.0e-7)
        )
        disabled = GoalCommandAdapter({"enabled": False}, 1, "cpu")
        self.assertFalse(disabled.contract()["enabled"])

    def test_goal_command_matches_teacher_maze_speed_and_yaw_dynamics(self):
        conf = self.conf["lbc_real_sensor_augmentation"]["uwb_command"]
        adapter = GoalCommandAdapter(conf, 2, "cpu")
        # Both goals point 0.5 rad left; only their distance differs.
        bearing = 0.5
        goals = torch.tensor(
            [
                [3.0 * math.cos(bearing) / 10.0, 3.0 * math.sin(bearing) / 10.0, 3.0 / 20.0],
                [20.0 * math.cos(bearing) / 10.0, 20.0 * math.sin(bearing) / 10.0, 1.0],
            ]
        )
        first = adapter(goals)
        second = adapter(goals)
        self.assertLessEqual(first[0, 0].item(), conf["maze_max_vx"])
        self.assertGreater(first[1, 0].item(), first[0, 0].item())
        self.assertGreater(second[0, 2].item(), first[0, 2].item())
        self.assertLessEqual(second[:, 2].abs().max().item(), conf["max_wz"])

        straight = torch.tensor([[0.3, 0.0, 3.0 / 20.0], [1.0, 0.0, 1.0]])
        adapter.reset()
        self.assertTrue(torch.equal(adapter(straight)[:, 2], torch.zeros(2)))

    def test_eval_episode_reset_marker_uses_documented_proprio_fields(self):
        proprio = torch.zeros(4, 45)
        proprio[1, 21] = 0.1
        proprio[2, 33] = 0.1
        proprio[3, 21] = float("nan")
        self.assertTrue(
            torch.equal(
                episode_reset_mask_from_proprio(proprio),
                torch.tensor([True, False, False, False]),
            )
        )


if __name__ == "__main__":
    unittest.main()
