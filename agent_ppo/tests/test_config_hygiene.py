"""Configuration reachability and reward-hygiene regression tests."""

from pathlib import Path
import re
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = ROOT / "agent_ppo" / "conf"


class ConfigHygieneTest(unittest.TestCase):
    def test_only_reachable_stage_tomls_remain(self):
        expected = {
            "train_env_conf_standard_locomotion.toml",
            "train_env_conf_standard_lbc_loco.toml",
            "train_env_conf_track_robust_track.toml",
        }
        actual = {path.name for path in CONF_DIR.glob("*.toml")}
        self.assertEqual(actual, expected)

    def test_active_rewards_do_not_reproduce_platform_scores(self):
        banned_terms = {
            "energy_score_formula",
            "pose_score_formula",
            "score_guidance",
            "command_speed_advantage",
            "forward_overspeed",
        }
        for name in (
            "train_env_conf_standard_locomotion.toml",
            "train_env_conf_track_robust_track.toml",
        ):
            with (CONF_DIR / name).open("rb") as config_file:
                rewards = tomllib.load(config_file).get("rewards", {})
            self.assertTrue(banned_terms.isdisjoint(rewards), name)

    def test_reward_process_has_no_platform_score_formula_methods(self):
        source = (
            ROOT / "agent_ppo" / "feature" / "reward_process.py"
        ).read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"def _reward_(?:energy_score|pose_score|score_guidance)", source)
        )

    def test_locomotion_scales_follow_go2_rl_gym_baseline(self):
        expected = {
            "track_lin_vel_xy": 1.0,
            "track_ang_vel_z": 0.5,
            "lin_vel_z": -2.0,
            "ang_vel_xy": -0.05,
            "joint_acc": -2.5e-7,
            "joint_torques": -1.0e-4,
            "dof_pos_limits": -2.0,
            "action_rate": -0.01,
            "action_smoothness": -0.01,
            "undesired_contacts": -1.0,
            "feet_air_time": 1.0,
        }
        with (CONF_DIR / "train_env_conf_standard_locomotion.toml").open("rb") as config_file:
            rewards = tomllib.load(config_file).get("rewards", {})
        for term, weight in expected.items():
            self.assertIn(term, rewards, f"standard locomotion: missing {term}")
            self.assertAlmostEqual(rewards[term]["weight"], weight, msg=f"standard locomotion: {term}")

        # Track keeps a small yaw-tracking term because its command yaw is zero;
        # a full zero-yaw weight would fight the bearing/path objective.
        with (CONF_DIR / "train_env_conf_track_robust_track.toml").open("rb") as config_file:
            rewards = tomllib.load(config_file).get("rewards", {})
        for term, weight in expected.items():
            self.assertIn(term, rewards, f"robust track: missing {term}")
            if term == "track_ang_vel_z":
                weight = 0.05
            self.assertAlmostEqual(rewards[term]["weight"], weight, msg=f"robust track: {term}")

    def test_track_ppo_rollout_matches_reference_update_shape(self):
        source = (ROOT / "agent_ppo" / "conf" / "conf.py").read_text(encoding="utf-8")
        self.assertRegex(source, r"class RobustTrackConfig")
        self.assertRegex(source, r"num_learning_epochs\s*=\s*5")
        self.assertRegex(source, r"num_mini_batches\s*=\s*4")
        self.assertRegex(source, r"num_steps_per_env\s*=\s*24")
        self.assertRegex(source, r"gamma\s*=\s*0\.99")


if __name__ == "__main__":
    unittest.main()
