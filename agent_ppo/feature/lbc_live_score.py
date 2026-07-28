"""Read honest, episode-level student scores from the platform scorer.

The distillation workflow mixes teacher and student control during DAgger.
Consequently the regular environment score cannot be labelled as a student
score.  This module snapshots the platform scorer before ``env.step`` and,
after the step, keeps only completed episodes that were student-controlled
from reset to termination.

The scorer periodically replaces its training buffers after reporting them.
Any buffer replacement, shrink, or ordering mismatch makes the sample
ambiguous, so that step is deliberately ignored instead of inventing a score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch


_SCORE_FIELDS = {
    "episode_total_scores": "student_platform_total_score_sum",
    "episode_step_scores": "student_platform_time_score_sum",
    "episode_pose_scores": "student_platform_pose_score_sum",
    "episode_energy_scores": "student_platform_energy_score_sum",
}

_CONTAINER_ATTRS = (
    "env",
    "_env",
    "base_env",
    "_base_env",
    "unwrapped",
    "wrapped_env",
    "_wrapped_env",
    "raw_env",
    "_raw_env",
    "gym_env",
    "_gym_env",
    "vec_env",
    "_vec_env",
    "environment",
    "_environment",
    "robot",
    "_robot",
    "env_monitor",
    "_env_monitor",
    "monitor",
    "_monitor",
)

_SCORER_ATTRS = (
    "_scorer",
    "scorer",
    "_base_scorer",
    "base_scorer",
    "_score_manager",
    "score_manager",
)

_CONTAINER_NAME_HINTS = (
    "env",
    "robot",
    "monitor",
    "scorer",
    "wrapper",
    "gym",
    "vec",
)


@dataclass(frozen=True)
class _BufferSnapshot:
    identity: int
    lengths: dict[str, int]
    tails: dict[str, float | None]


@dataclass(frozen=True)
class PlatformScoreSnapshot:
    scorer: Any
    buffers: Any
    terrain_names: tuple[str, ...]
    env_terrain_indices: tuple[int, ...]
    terrain_buffers: dict[str, _BufferSnapshot]


def find_platform_scorer(env: Any, max_depth: int = 12) -> Any | None:
    """Find BaseScorer through Kaiwu/Isaac wrapper layers without importing it."""
    queue: list[tuple[Any, int]] = [(env, 0)]
    seen: set[int] = set()
    while queue:
        obj, depth = queue.pop(0)
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))

        if (
            hasattr(obj, "_per_terrain")
            and hasattr(obj, "_env_terrain_name_idx")
            and hasattr(obj, "terrain_names")
        ):
            return obj
        if depth >= max_depth:
            continue

        children: list[Any] = []
        for attr in _SCORER_ATTRS + _CONTAINER_ATTRS:
            try:
                child = getattr(obj, attr, None)
            except Exception:
                continue
            if child is not None and child is not obj:
                children.append(child)

        # Kaiwu's runtime wrapper is platform-owned and its private child name
        # has changed between releases. Inspect only environment-like fields
        # from __dict__; this is bounded and avoids walking the Isaac scene.
        try:
            instance_vars = vars(obj)
        except (TypeError, AttributeError):
            instance_vars = {}
        if isinstance(instance_vars, dict):
            for name, child in instance_vars.items():
                lowered = str(name).lower()
                if not any(hint in lowered for hint in _CONTAINER_NAME_HINTS):
                    continue
                if child is not None and child is not obj:
                    children.append(child)

        for child in children:
            if _is_traversable(child):
                queue.append((child, depth + 1))
    return None


def _is_traversable(value: Any) -> bool:
    """Reject large/data-only objects while traversing wrapper ownership."""
    if isinstance(value, (str, bytes, int, float, bool, complex, torch.Tensor)):
        return False
    return not isinstance(value, (dict, list, tuple, set))


def snapshot_platform_scores(env: Any) -> PlatformScoreSnapshot | None:
    """Capture scorer append positions immediately before an environment step."""
    scorer = find_platform_scorer(env)
    if scorer is None:
        return None

    buffers = getattr(scorer, "_lifetime_per_terrain", None)
    if buffers is None:
        buffers = getattr(scorer, "_per_terrain", None)
    if not isinstance(buffers, dict):
        return None

    try:
        terrain_names = tuple(str(name) for name in scorer.terrain_names)
        indices = torch.as_tensor(
            scorer._env_terrain_name_idx
        ).detach().cpu().view(-1).tolist()
        env_terrain_indices = tuple(int(value) for value in indices)
    except Exception:
        return None

    snapshots: dict[str, _BufferSnapshot] = {}
    for terrain_name in terrain_names:
        terrain_buffer = buffers.get(terrain_name)
        if not isinstance(terrain_buffer, dict):
            return None
        lengths: dict[str, int] = {}
        tails: dict[str, float | None] = {}
        for field in _SCORE_FIELDS:
            values = terrain_buffer.get(field)
            if not isinstance(values, list):
                return None
            lengths[field] = len(values)
            tails[field] = float(values[-1]) if values else None
        snapshots[terrain_name] = _BufferSnapshot(
            identity=id(terrain_buffer),
            lengths=lengths,
            tails=tails,
        )

    return PlatformScoreSnapshot(
        scorer=scorer,
        buffers=buffers,
        terrain_names=terrain_names,
        env_terrain_indices=env_terrain_indices,
        terrain_buffers=snapshots,
    )


def collect_pure_student_score_delta(
    snapshot: PlatformScoreSnapshot | None,
    dones: torch.Tensor,
    pure_student_dones: torch.Tensor,
) -> dict[str, float]:
    """Return sums of newly appended platform scores for pure-student episodes."""
    if snapshot is None:
        return {}

    scorer = snapshot.scorer
    buffers = getattr(scorer, "_lifetime_per_terrain", None)
    if buffers is None:
        buffers = getattr(scorer, "_per_terrain", None)
    if buffers is not snapshot.buffers:
        return {}

    done_mask = torch.as_tensor(dones).detach().cpu().bool().view(-1)
    pure_mask = torch.as_tensor(pure_student_dones).detach().cpu().bool().view(-1)
    if done_mask.numel() != len(snapshot.env_terrain_indices):
        return {}
    if pure_mask.numel() != done_mask.numel():
        return {}

    done_ids = torch.nonzero(done_mask, as_tuple=False).view(-1).tolist()
    expected_by_terrain: dict[str, list[int]] = {
        name: [] for name in snapshot.terrain_names
    }
    for env_id in done_ids:
        terrain_idx = snapshot.env_terrain_indices[env_id]
        if terrain_idx < 0 or terrain_idx >= len(snapshot.terrain_names):
            return {}
        expected_by_terrain[snapshot.terrain_names[terrain_idx]].append(env_id)

    appended: dict[str, dict[str, list[float]]] = {}
    for terrain_name in snapshot.terrain_names:
        terrain_buffer = buffers.get(terrain_name)
        old = snapshot.terrain_buffers[terrain_name]
        if not isinstance(terrain_buffer, dict) or id(terrain_buffer) != old.identity:
            return {}

        field_values: dict[str, list[float]] = {}
        expected_count = len(expected_by_terrain[terrain_name])
        for field in _SCORE_FIELDS:
            current = terrain_buffer.get(field)
            if not isinstance(current, list):
                return {}
            old_length = old.lengths[field]
            if len(current) < old_length:
                return {}
            if old_length and not _same_number(current[old_length - 1], old.tails[field]):
                return {}
            new_values = current[old_length:]
            if len(new_values) != expected_count:
                return {}
            try:
                parsed = [float(value) for value in new_values]
            except (TypeError, ValueError):
                return {}
            if not all(math.isfinite(value) for value in parsed):
                return {}
            field_values[field] = parsed
        appended[terrain_name] = field_values

    result = {
        "student_platform_score_count": 0.0,
        **{metric_name: 0.0 for metric_name in _SCORE_FIELDS.values()},
    }
    for terrain_name, env_ids in expected_by_terrain.items():
        for offset, env_id in enumerate(env_ids):
            if not bool(pure_mask[env_id]):
                continue
            result["student_platform_score_count"] += 1.0
            for field, metric_name in _SCORE_FIELDS.items():
                result[metric_name] += appended[terrain_name][field][offset]
    return result


def _same_number(value: Any, expected: float | None) -> bool:
    if expected is None:
        return False
    try:
        current = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(current) and math.isclose(
        current, expected, rel_tol=1.0e-7, abs_tol=1.0e-9
    )
