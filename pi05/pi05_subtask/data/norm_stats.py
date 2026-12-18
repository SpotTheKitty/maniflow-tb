"""Quantile norm stats from a LeRobot dataset's ``meta/stats.json``."""

from __future__ import annotations

import json
import logging
import pathlib

import numpy as np

import openpi.shared.normalize as _normalize

log = logging.getLogger(__name__)


def load_norm_stats_from_lerobot_meta(
    dataset_root: str | pathlib.Path,
    *,
    use_delta_joint_actions: bool = False,
) -> dict[str, _normalize.NormStats]:
    """Load quantile norm stats from LeRobot ``meta/stats.json``.

    State = joint_position (7) + gripper_position (1); actions = arm targets (7)
    + gripper + pd_mode. When ``use_delta_joint_actions=True``, uses
    ``action.relative_joint_target`` instead of ``action.joint_target``.
    """
    stats_path = pathlib.Path(dataset_root) / "meta" / "stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"No stats.json at {stats_path}")

    stats = json.loads(stats_path.read_text())
    arm_key = "action.relative_joint_target" if use_delta_joint_actions else "action.joint_target"
    state_components = [
        ("observation.state.joint_position", 7),
        ("observation.state.gripper_position", 1),
    ]
    action_components = [
        (arm_key, 7),
        ("action.gripper_position", 1),
        ("action.pd_mode", 1),
    ]
    fields = ("mean", "std", "q01", "q99")

    def _as_1d(value, dim: int) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float32)
        if arr.ndim == 0:
            arr = arr[None]
        if arr.shape != (dim,):
            raise ValueError(f"Expected stat of shape ({dim},), got {arr.shape}")
        return arr

    def _concat(components):
        out = {}
        for field in fields:
            parts = []
            for key, dim in components:
                if key not in stats:
                    raise KeyError(f"Missing stats key {key!r} in {stats_path}. Available: {sorted(stats)}")
                if field not in stats[key]:
                    raise KeyError(f"stats[{key!r}] missing field {field!r}. Available: {sorted(stats[key])}")
                parts.append(_as_1d(stats[key][field], dim))
            out[field] = np.concatenate(parts, axis=0)
        return _normalize.NormStats(mean=out["mean"], std=out["std"], q01=out["q01"], q99=out["q99"])

    action_stats = _concat(action_components)
    # pd_mode (dim 8) is binary {0, 1}. LeRobot stats often have q01==q99 when one mode
    # dominates, which makes quantile normalization divide by ~1e-6 and causes spiky loss.
    q01 = np.array(action_stats.q01, copy=True)
    q99 = np.array(action_stats.q99, copy=True)
    pd_mode_idx = 8
    if q99[pd_mode_idx] - q01[pd_mode_idx] < 1e-3:
        log.info(
            "Fixing degenerate pd_mode quantiles in %s (q01=%.4f q99=%.4f -> 0, 1)",
            stats_path,
            q01[pd_mode_idx],
            q99[pd_mode_idx],
        )
        q01[pd_mode_idx] = 0.0
        q99[pd_mode_idx] = 1.0
        action_stats = _normalize.NormStats(
            mean=action_stats.mean, std=action_stats.std, q01=q01, q99=q99
        )

    return {"state": _concat(state_components), "actions": action_stats}
