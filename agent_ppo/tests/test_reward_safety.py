import pathlib
import sys
import tomllib
import types
import unittest

import torch

# The competition runtime provides this package.  Local unit tests only need
# RewardProcess's pure tensor helpers, so install the smallest compatible stub
# instead of coupling the test to an Isaac/Kaiwu installation.
if "tools.base_env.base_reward" not in sys.modules:
    tools_module = types.ModuleType("tools")
    base_env_module = types.ModuleType("tools.base_env")
    base_reward_module = types.ModuleType("tools.base_env.base_reward")

    class _RewardProcessBase:
        pass

    base_reward_module.RewardProcessBase = _RewardProcessBase
    sys.modules.setdefault("tools", tools_module)
    sys.modules.setdefault("tools.base_env", base_env_module)
    sys.modules.setdefault("tools.base_env.base_reward", base_reward_module)

from agent_ppo.feature.reward_process import RewardProcess


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TRACK_NAV_TOML = REPO_ROOT / "agent_ppo" / "conf" / "train_env_conf_track_nav.toml"


class _FakeEnv:
    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.device = torch.device("cpu")


def _make_wall_process(grids: torch.Tensor, stair_gate: torch.Tensor | None = None):
    process = RewardProcess.__new__(RewardProcess)
    process.env = _FakeEnv(grids.shape[0])
    process._height_grid = lambda: grids
    process._navigation_grid = lambda fallback_to_height=False: None
    process._maze_context_gate = lambda *args, **kwargs: torch.ones(grids.shape[0])
    if stair_gate is None:
        stair_gate = torch.zeros(grids.shape[0])
    process._stair_context_gate = lambda: stair_gate
    return process


class BodyWallClearanceTests(unittest.TestCase):
    def test_navigation_grid_uses_official_13_by_11_track_scanner(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(1)
        scan = torch.arange(143, dtype=torch.float32).reshape(1, 143) / 100.0
        ray_hits = torch.zeros(1, 143, 3)
        ray_hits[..., 2] = -scan
        scanner = types.SimpleNamespace(
            data=types.SimpleNamespace(
                pos_w=torch.zeros(1, 3),
                ray_hits_w=ray_hits,
            )
        )
        process.env.scene = types.SimpleNamespace(sensors={"nav_scanner": scanner})

        grid = process._navigation_grid()

        self.assertEqual(tuple(grid.shape), (1, 13, 11))
        self.assertTrue(torch.allclose(grid.reshape(1, 143), scan))

    def test_navigation_grid_falls_back_when_track_scanner_is_missing(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(1)
        process.env.scene = types.SimpleNamespace(sensors={})
        fallback = torch.ones(1, 16, 16)
        process._height_grid = lambda: fallback

        self.assertIs(process._navigation_grid(), fallback)
        self.assertIsNone(process._navigation_grid(fallback_to_height=False))

    def test_near_side_wall_is_riskier_than_outer_wall_or_open_space(self):
        grids = torch.ones(3, 16, 16)
        grids[0, 6, :10] = -1.0  # inside the body safety envelope
        grids[1, 0, :10] = -1.0  # wall exists, but outside the envelope
        process = _make_wall_process(grids)

        risk = process._reward_body_wall_clearance()

        self.assertGreater(risk[0].item(), 0.8)
        self.assertLess(risk[1].item(), 1.0e-5)
        self.assertLess(risk[2].item(), 1.0e-5)
        self.assertTrue(torch.all((risk >= 0.0) & (risk <= 1.0)))

    def test_single_column_doorway_edge_survives_topk_reduction(self):
        grids = torch.ones(1, 16, 16)
        grids[0, 6, 2] = -1.0
        process = _make_wall_process(grids)

        risk = process._reward_body_wall_clearance(topk_cells=3)

        self.assertGreater(risk.item(), 0.20)

    def test_late_maze_phase_keeps_floor_for_thin_corner(self):
        grids = torch.ones(1, 16, 16)
        grids[0, 6, 2] = -1.0
        process = _make_wall_process(grids)
        process.env.goal_positions = torch.zeros(1, 3)
        process._goal_delta_body = lambda: (
            torch.zeros(1, 2),
            torch.tensor([10.0]),
        )
        process._maze_context_gate = lambda *args, **kwargs: torch.zeros(1)

        risk = process._reward_body_wall_clearance(
            topk_cells=3,
            phase_gate_floor=0.35,
        )

        self.assertGreater(risk.item(), 0.05)

    def test_stair_context_suppresses_wall_clearance_penalty(self):
        grids = torch.ones(2, 16, 16)
        grids[:, 6, :10] = -1.0
        process = _make_wall_process(grids, torch.tensor([0.0, 1.0]))

        risk = process._reward_body_wall_clearance(stair_suppression=0.98)

        self.assertGreater(risk[0].item(), 0.8)
        self.assertLess(risk[1].item(), 0.03 * risk[0].item())

    def test_training_config_enables_clearance_and_real_stair_margin(self):
        with TRACK_NAV_TOML.open("rb") as stream:
            config = tomllib.load(stream)

        rewards = config["rewards"]
        self.assertLess(rewards["body_wall_clearance"]["weight"], 0.0)
        self.assertEqual(
            rewards["body_wall_clearance"]["params"]["stair_suppression"],
            0.98,
        )
        self.assertEqual(
            rewards["body_wall_clearance"]["params"]["topk_cells"],
            3,
        )
        self.assertEqual(
            rewards["feet_clearance"]["params"]["stair_target_extra_height"],
            0.025,
        )
        self.assertGreaterEqual(
            rewards["stair_step_commitment"]["params"]["target_clearance"],
            0.15,
        )


if __name__ == "__main__":
    unittest.main()
