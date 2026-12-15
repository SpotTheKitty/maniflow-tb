"""Tests for the target-aware rotate sub-step classifier (--target_aware_strict_rotates)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from hvla.dataloader.episode_filtering.dataset_filters import (
    SUBSTEP_KINDS,
    bad_rotate_spans_by_episode,
    bad_rotate_start_mask,
    classify_rotate_substeps,
    parse_rotate_args,
    scan_rotate_substeps,
)

FPS = 25.0


def _yaw_quat(deg: float) -> list[float]:
    h = math.radians(deg) / 2
    return [math.cos(h), 0.0, 0.0, math.sin(h)]   # o1 is the identity, so yaw is relative to C[o1]


def _command(stages, direction="ccw", ori="o1", ori2="o4", episode=0, frame0=0):
    """Rows of one rotate command. ``stages``: (low_level_action, n_frames, gripper, yaw_start, yaw_end)."""
    args = json.dumps(["robot", "block_a", direction, ori, ori2, "workspace_table"])
    rows, f = [], frame0
    for low, n, grip, y0, y1 in stages:
        for k in range(n):
            y = y0 + (y1 - y0) * (k + 1) / n
            rows.append({
                "episode_index": episode, "frame_index": f, "timestamp": f / FPS,
                "goal.action": f"rotate {direction}", "action.high_level_action": "rotate",
                "action.high_level_args": args, "action.low_level_action": low,
                "action.gripper_position": [float(grip)],
                "observation.state.object_pose.block_a": [0.5, 0.0, 0.02, *_yaw_quat(y)],
            })
            f += 1
    return rows


def _attempt(y0, y1, turn=True):
    """open, approach, grasp + twist (y0 -> y1), release, retract."""
    y_end = y1 if turn else y0
    return [("init_gripper_open_traj", 5, 0, y0, y0), ("rotate_start_traj", 10, 0, y0, y0),
            ("rotate_traj", 30, 1, y0, y_end), ("rotate_traj", 5, 0, y_end, y_end),
            ("rotate_retract_traj", 12, 0, y_end, y_end)]


def _substep(y0, y1, turn=True):
    """A split's second sub-step: descend straight from the retract, grasp + twist, release, retract."""
    y_end = y1 if turn else y0
    return [("rotate_traj", 10, 0, y0, y0), ("rotate_traj", 30, 1, y0, y_end),
            ("rotate_traj", 5, 0, y_end, y_end), ("rotate_retract_traj", 12, 0, y_end, y_end)]


def _rows_to_arrays(rows):
    """The dict _rotate_substep_rows builds, from python rows (one file)."""
    from hvla.dataloader.episode_filtering.dataset_filters import _rotate_substep_rows
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "file-000.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        return _rotate_substep_rows(str(p))


def _kinds(rows):
    out = classify_rotate_substeps(_rows_to_arrays(rows))
    return [SUBSTEP_KINDS[k] for k in out["kind"]], out


class ParseArgsTest(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(parse_rotate_args('["robot", "block_1", "cw", "o20", "o17", "workspace_table"]'),
                         ("block_1", -1, 19, 16))
        self.assertEqual(parse_rotate_args('["robot", "b", "ccw", "o3", "o2"]'), ("b", 1, 2, 1))

    def test_junk(self):
        for s in ("", "not json", '["robot", "b"]', '["robot", "b", "up", "o1", "o2"]',
                  '["robot", "b", "cw", "o0", "o2"]', '["robot", "b", "cw", "o25", "o2"]', '["robot", "b", "cw", 3, "o2"]'):
            self.assertIsNone(parse_rotate_args(s), s)


class ClassifyTest(unittest.TestCase):
    def test_single_grasp(self):
        kinds, _ = _kinds(_command(_attempt(10, 90)))                    # 10 deg ahead -> one 80 deg turn
        self.assertEqual(kinds, ["ok"])

    def test_cw_single_grasp(self):
        kinds, _ = _kinds(_command(_attempt(-10, -90), direction="cw", ori2="o2"))
        self.assertEqual(kinds, ["ok"])

    def test_split(self):
        kinds, _ = _kinds(_command(_attempt(-20, 0) + _substep(0, 90)))  # 20 deg behind: straighten, then 90
        self.assertEqual(kinds, ["ok", "ok"])

    def test_slipped_straighten(self):
        kinds, _ = _kinds(_command(_attempt(-20, 0, turn=False) + _substep(-20, 90)))
        self.assertEqual(kinds, ["missed", "wrong_target"])

    def test_aborted_missed_then_success(self):
        stub = [("init_gripper_open_traj", 5, 0, 10, 10), ("rotate_start_traj", 10, 0, 10, 10)]
        kinds, out = _kinds(_command(stub + _attempt(10, 90, turn=False) + _attempt(10, 90)))
        self.assertEqual(kinds, ["aborted", "missed", "ok"])
        # the stub owns its rows and the next attempt's gripper-open rows; the missed attempt starts at its approach
        self.assertAlmostEqual(out["t_first"][1] * FPS, 20)

    def test_give_up(self):
        kinds, _ = _kinds(_command(_attempt(10, 90, turn=False) + _attempt(10, 90, turn=False)))
        self.assertEqual(kinds, ["give_up", "give_up"])

    def test_partial(self):
        kinds, _ = _kinds(_command(_attempt(10, 40) + _attempt(40, 90)))
        self.assertEqual(kinds, ["partial", "ok"])

    def test_unparsed_args_kept(self):
        rows = _command(_attempt(10, 90, turn=False))
        for r in rows:
            r["action.high_level_args"] = '["robot", "block_a"]'
        _, out = _kinds(rows)
        self.assertEqual(len(out["kind"]), 0)
        self.assertEqual(out["counts"].tolist(), [1, 1, 0])


class StricterRulesTest(unittest.TestCase):
    """min_rotation / straighten_max_short (off by default) on top of the target-aware classification."""

    @staticmethod
    def _kinds(rows, **rules):
        out = classify_rotate_substeps(_rows_to_arrays(rows), **rules)
        return [SUBSTEP_KINDS[k] for k in out["kind"]], out

    def test_defaults_keep_small_straighten(self):
        kinds, _ = self._kinds(_command(_attempt(-7, 0) + _substep(0, 90)))
        self.assertEqual(kinds, ["ok", "ok"])

    def test_min_rotation_drops_small_straighten_only(self):
        kinds, out = self._kinds(_command(_attempt(-7, 0) + _substep(0, 90)), min_rotation=10.0)
        self.assertEqual(kinds, ["small_rotation", "ok"])
        # the dropped straighten's rows are a bad span, the turn's are not
        spans = bad_rotate_spans_by_episode(out)
        self.assertEqual(len(spans[0]), 1)
        self.assertAlmostEqual(spans[0][0][0], out["t_first"][0])

    def test_min_rotation_keeps_larger_straighten(self):
        kinds, _ = self._kinds(_command(_attempt(-12, 0) + _substep(0, 90)), min_rotation=10.0)
        self.assertEqual(kinds, ["ok", "ok"])

    def test_min_rotation_cw(self):
        kinds, _ = self._kinds(_command(_attempt(7, 0) + _substep(0, -90), direction="cw", ori2="o2"),
                               min_rotation=10.0)
        self.assertEqual(kinds, ["small_rotation", "ok"])

    def test_short_straighten(self):
        rows = _command(_attempt(-20, -8) + _substep(-8, 0) + _substep(0, 90))
        self.assertEqual(self._kinds(rows)[0], ["ok", "ok", "ok"])
        self.assertEqual(self._kinds(rows, straighten_max_short=5.0)[0], ["short_straighten", "ok", "ok"])
        self.assertEqual(self._kinds(rows, min_rotation=10.0, straighten_max_short=5.0)[0],
                         ["short_straighten", "small_rotation", "ok"])

    def test_straighten_overshoot_is_not_short(self):
        kinds, _ = self._kinds(_command(_attempt(-20, 4) + _substep(4, 90)), straighten_max_short=5.0)
        self.assertEqual(kinds, ["ok", "ok"])


class ScanTest(unittest.TestCase):
    def test_command_split_across_files(self):
        rows = _command(_attempt(10, 90, turn=False) + _attempt(10, 90), episode=3)
        old = os.environ.get("FRANKA_EPISODE_CACHE")
        os.environ["FRANKA_EPISODE_CACHE"] = "0"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cut = 70                                                  # inside the second attempt
                files = []
                for i, part in enumerate((rows[:cut], rows[cut:])):
                    p = Path(tmp) / f"file-{i:03d}.parquet"
                    pq.write_table(pa.Table.from_pylist(part), p)
                    files.append(str(p))
                out = scan_rotate_substeps([(files, 100)])
        finally:
            if old is None:
                os.environ.pop("FRANKA_EPISODE_CACHE", None)
            else:
                os.environ["FRANKA_EPISODE_CACHE"] = old
        self.assertEqual([SUBSTEP_KINDS[k] for k in out["kind"]], ["missed", "ok"])
        spans = bad_rotate_spans_by_episode(out)
        self.assertEqual(list(spans), [103])                             # episode id offset per source
        self.assertEqual(len(spans[103]), 1)
        self.assertAlmostEqual(spans[103][0][0], 0.0)
        self.assertAlmostEqual(spans[103][0][1] * FPS, 61)               # last row of the missed attempt


class StartMaskTest(unittest.TestCase):
    ts = np.arange(30) / FPS
    span = [(10 / FPS, 20 / FPS)]

    def test_full_horizon_lookback(self):
        m = bad_rotate_start_mask(self.ts, self.span, horizon=5)
        self.assertEqual(np.flatnonzero(m).tolist(), list(range(6, 21)))

    def test_lookback_stops_after_previous_completion(self):
        m = bad_rotate_start_mask(self.ts, self.span, horizon=5, switches=np.array([8, 25]))
        self.assertEqual(np.flatnonzero(m).tolist(), list(range(9, 21)))

    def test_completion_far_before(self):
        m = bad_rotate_start_mask(self.ts, self.span, horizon=5, switches=np.array([2]))
        self.assertEqual(np.flatnonzero(m).tolist(), list(range(6, 21)))

    def test_span_not_in_episode(self):
        m = bad_rotate_start_mask(self.ts, [(100.0, 101.0)], horizon=5)
        self.assertFalse(m.any())


if __name__ == "__main__":
    unittest.main()
