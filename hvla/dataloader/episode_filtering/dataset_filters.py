import json
import os
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Sequence, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from hvla.dataloader.data_loading_utils import column_to_numpy, _cache_prefix, _exclusive, _job_id
from hvla.dataloader.episode_filtering.stl_lite import always, eventually, conj

DEFAULT_SPATIAL_BOUNDS = (0.45, 0.65, -0.1, 0.1)  # (x_lo, x_hi, y_lo, y_hi)
DEFAULT_SPATIAL_OBJECT_COL = "observation.state.object_pose.block_r"
DEFAULT_SPATIAL_BOUNDS_MARGIN = 0.03

DEFAULT_FILTER_MODULE = __name__


class DatasetFilter:
    # True when train and val use opposite settings of this filter, so their episode populations are disjoint.
    val_is_complement: bool = False

    def __init__(self, **kwargs):
        self.apply_to_datasets = kwargs.pop("apply_to_datasets", None)
        self.kwargs = kwargs

    @property
    def required_cols(self) -> list[str]:
        raise NotImplementedError

    @property
    def binary_parameters(self) -> dict[str, tuple]:
        raise NotImplementedError

    def bind_sources(self, sources: list[tuple[list[str], int]]) -> None:
        """Parquet files and episode-index offset per dataset root, for filters that read parquet directly."""

    def apply(self, episode_groups: dict) -> tuple[set[int], set[int], set[int]]:
        """
        Returns (inlier_eps, outlier_eps, straddler_eps):
          - inlier_eps: object(s) always within filter constraints (all frames satisfy bounds)
          - outlier_eps: object(s) never within filter constraints (no frame satisfies bounds)
          - straddler_eps: object(s) cross the boundary (dropped for clean split)
        """
        raise NotImplementedError

    def __repr__(self):
        kw = getattr(self, "kwargs", None) or {}
        return f"{self.__class__.__name__}(**{kw})"

    @staticmethod
    def prepare_kwargs_for_super(locals_dict):
        return {k: v for k, v in locals_dict.items() if k not in ["self", "kwargs"] and not k.startswith("__")}

    def get_complement(self, param: str):
        if param not in self.binary_parameters:
            raise ValueError(f"Given {param!r} is not defined as a binary setting")

        cur_value = getattr(self, param)
        possible_values = self.binary_parameters[param]

        if cur_value == possible_values[0]:
            return possible_values[1]

        if cur_value == possible_values[1]:
            return possible_values[0]

        raise ValueError(f"Found {param}={cur_value!r} instead of one of {possible_values!r}")


class ClassifyEpisodesSpatial(DatasetFilter):
    _valid_spatial_regions = ("outside", "inside")

    def __init__(self,
        spatial_region: Literal["inside", "outside"],
        object_col: str = DEFAULT_SPATIAL_OBJECT_COL,
        bounds: Sequence[float] = DEFAULT_SPATIAL_BOUNDS,
        inside_outside_margin : float = DEFAULT_SPATIAL_BOUNDS_MARGIN,
        **kwargs: Any,
    ):
        """

        Args:
            spatial_region: inside or outside
            object_col: must exist in dataset entries
            bounds: (x_lo, x_hi, y_lo, y_hi)
            inside_outside_margin: shift bounds by half this margin in a direction according to spatial_region
        """
        super().__init__(**self.prepare_kwargs_for_super(locals()))

        self._required_cols = [object_col]

        if inside_outside_margin < 0:
            raise ValueError(f"inside_outside_margin must be >= 0 (got {inside_outside_margin})")
        self.margin = inside_outside_margin / 2

        if spatial_region not in self._valid_spatial_regions:
            raise ValueError(f"Given {spatial_region!r} is not among valid options {self._valid_spatial_regions}")
        self.spatial_region = spatial_region

        if len(bounds) != 4:
            raise ValueError(f"Got bounds of length {len(bounds)} instead of expected 4 (x_lo, x_hi, y_lo, y_hi)")
        self.bounds = (
            bounds[0] + self.margin, bounds[1] - self.margin, bounds[2] + self.margin, bounds[3] - self.margin
        ) if spatial_region == "inside" else (
            bounds[0] - self.margin, bounds[1] + self.margin, bounds[2] - self.margin, bounds[3] + self.margin
        )

        self._binary_parameters = {"spatial_region": self._valid_spatial_regions}

    @property
    def required_cols(self) -> list[str]:
        return self._required_cols

    @property
    def binary_parameters(self) -> dict[str, Any]:
        return self._binary_parameters

    def apply(self,
        episode_groups: dict,
    ) -> tuple[set[int], set[int], set[int]]:
        """Classify episodes by whether the tracked object stays inside/outside a box.

        Extracts XY from ``object_col`` (first 2 elements of the pose vector) and checks
        against ``bounds`` = (x_lo, x_hi, y_lo, y_hi).
        """
        x_lo, x_hi, y_lo, y_hi = self.bounds
        inside_eps: set[int] = set()
        outside_eps: set[int] = set()
        straddler_eps: set[int] = set()

        object_col = self.required_cols[0]

        for ep, table in episode_groups.items():
            poses = column_to_numpy(table[object_col])
            x, y = poses[:, 0], poses[:, 1]
            rho_box = conj(x - x_lo, x_hi - x, y - y_lo, y_hi - y)

            if always(rho_box)[0] >= 0:
                inside_eps.add(ep)
            elif eventually(rho_box)[0] < 0:
                outside_eps.add(ep)
            else:
                straddler_eps.add(ep)

        if self.spatial_region == "inside":
            return inside_eps, outside_eps, straddler_eps
        else:
            return outside_eps, inside_eps, straddler_eps


class DropJointJumpEpisodes(DatasetFilter):
    """Drop episodes where any joint changes by more than ``max_joint_delta`` rad between consecutive frames.

    These are resets/teleports without a recorded trajectory (mostly between rotate retries). The commanded
    actions jump too, so any action chunk spanning one would teach a teleport.
    """

    def __init__(self,
        max_joint_delta: float = 0.5,
        joint_col: str = "observation.state.joint_position",
        **kwargs: Any,
    ):
        super().__init__(**self.prepare_kwargs_for_super(locals()))
        self.max_joint_delta = float(max_joint_delta)
        self.joint_col = joint_col

    @property
    def required_cols(self) -> list[str]:
        return [self.joint_col, "frame_index"]

    @property
    def binary_parameters(self) -> dict[str, tuple]:
        return {}

    def apply(self, episode_groups: dict) -> tuple[set[int], set[int], set[int]]:
        inliers: set[int] = set()
        outliers: set[int] = set()
        for ep, table in episode_groups.items():
            joints = column_to_numpy(table[self.joint_col], np.float32)
            if "frame_index" in table.column_names:
                frames = column_to_numpy(table["frame_index"])
            else:
                frames = np.arange(len(joints))
            order = np.argsort(frames, kind="stable")
            joints, frames = joints[order], frames[order]
            # Rows dropped earlier (skip_actions, empty goals) leave gaps that are not jumps.
            consecutive = np.diff(frames) == 1
            step = np.abs(np.diff(joints, axis=0)).max(axis=1) if len(joints) > 1 else np.zeros(0)
            if np.any(step[consecutive] > self.max_joint_delta):
                outliers.add(ep)
            else:
                inliers.add(ep)
        return inliers, outliers, set()


_OBJECT_POSE_PREFIX = "observation.state.object_pose."
_ROTATE_SCAN_COLS = ["episode_index", "frame_index", "goal.action", "action.high_level_action",
                     "action.high_level_args", "action.low_level_action"]
_ROTATE_CYCLE_MEMO: dict = {}


def _quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def z_rotation_deg(q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Signed rotation about world z (CCW positive) from quaternions ``q0`` to ``q1``, both (w, x, y, z)."""
    r = _quat_wxyz_to_mat(q1) @ np.swapaxes(_quat_wxyz_to_mat(q0), -1, -2)
    return np.degrees(np.arctan2(r[..., 1, 0] - r[..., 0, 1], r[..., 0, 0] + r[..., 1, 1]))


def _rotated_block(high_level_args: str) -> str | None:
    try:
        return json.loads(high_level_args)[1]
    except (ValueError, TypeError, IndexError):
        return None


def _stable_hash(strings: list[str]) -> np.ndarray:
    return np.array([zlib.crc32(s.encode()) for s in strings], dtype=np.int64)


def _rotate_rows(fpath: str) -> dict[str, np.ndarray] | None:
    """Rows of one parquet inside a high-level rotate, with the rotated block's (w, x, y, z) quaternion."""
    names = pq.read_schema(fpath).names
    required = ("episode_index", "frame_index", "action.high_level_action",
                "action.high_level_args", "action.low_level_action")
    if any(c not in names for c in required):
        return None
    cols = [c for c in _ROTATE_SCAN_COLS if c in names]
    table = pq.read_table(fpath, columns=cols, use_threads=False, memory_map=True)
    is_rotate = column_to_numpy(pc.fill_null(pc.equal(table["action.high_level_action"], "rotate"), False))
    rows = np.flatnonzero(is_rotate)
    if not len(rows):
        return None
    table = table.take(pa.array(rows))

    args = pc.fill_null(table["action.high_level_args"], "")
    seg_key = args
    if "goal.action" in cols:
        seg_key = pc.binary_join_element_wise(pc.fill_null(table["goal.action"], ""), args, "|")
    key_enc = seg_key.combine_chunks().dictionary_encode()
    args_enc = args.combine_chunks().dictionary_encode()
    blocks = np.array([_rotated_block(s) for s in args_enc.dictionary.to_pylist()], dtype=object)
    row_block = blocks[args_enc.indices.to_numpy()]

    quat = np.full((len(rows), 4), np.nan)
    pose_cols = {b: f"{_OBJECT_POSE_PREFIX}{b}" for b in set(blocks.tolist())
                 if b and f"{_OBJECT_POSE_PREFIX}{b}" in names}
    if pose_cols:
        poses = pq.read_table(fpath, columns=list(pose_cols.values()), use_threads=False, memory_map=True)
        for block, col_name in pose_cols.items():
            sel = np.flatnonzero(row_block == block)
            col = poses[col_name].take(pa.array(rows[sel]))
            valid = column_to_numpy(pc.is_valid(col))
            if valid.any():
                quat[sel[valid]] = column_to_numpy(col.filter(pa.array(valid)), np.float64)[:, 3:7]

    return {
        "episode": column_to_numpy(table["episode_index"]).astype(np.int64),
        "frame": column_to_numpy(table["frame_index"]).astype(np.int64),
        "key": _stable_hash(key_enc.dictionary.to_pylist())[key_enc.indices.to_numpy()],
        "start": column_to_numpy(pc.fill_null(
            pc.equal(table["action.low_level_action"], "rotate_start_traj"), False)).astype(bool),
        "quat": quat,
    }


def rotate_cycles_from_rows(rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-cycle block yaw from rotate rows of any number of parquets.

    A rotate segment is a run of consecutive frames with the same (goal.action, high_level_args). Within it a
    cycle starts at each switch into ``rotate_start_traj`` and ends the frame before the next one (or at the
    segment end); frames before the first start are not part of a cycle. A segment with no start is one cycle.
    """
    empty = {"episode": np.zeros(0, np.int64), "start_frame": np.zeros(0, np.int64),
             "end_frame": np.zeros(0, np.int64), "yaw_deg": np.zeros(0)}
    if not len(rows["episode"]):
        return empty
    order = np.lexsort((rows["frame"], rows["episode"]))
    ep, frame, key, start, quat = (rows[k][order] for k in ("episode", "frame", "key", "start", "quat"))

    new_seg = np.ones(len(ep), dtype=bool)
    new_seg[1:] = (ep[1:] != ep[:-1]) | (key[1:] != key[:-1]) | (frame[1:] != frame[:-1] + 1)
    rise = start & ~(np.r_[False, start[:-1]] & ~new_seg)
    seg = np.cumsum(new_seg) - 1
    cum = np.cumsum(rise)
    seg_first = np.flatnonzero(new_seg)
    cycle_in_seg = cum - (cum[seg_first] - rise[seg_first])[seg]
    seg_has_start = np.zeros(len(seg_first), dtype=bool)
    seg_has_start[seg[rise]] = True

    idx = np.flatnonzero((cycle_in_seg > 0) | ~seg_has_start[seg])
    s, c = seg[idx], cycle_in_seg[idx]
    new_cycle = np.r_[True, (s[1:] != s[:-1]) | (c[1:] != c[:-1])]
    first = idx[new_cycle]
    last = idx[np.r_[new_cycle[1:], True]]
    return {"episode": ep[first], "start_frame": frame[first], "end_frame": frame[last],
            "yaw_deg": z_rotation_deg(quat[first], quat[last])}


def scan_rotate_cycles(sources: list[tuple[list[str], int]]) -> dict[str, np.ndarray]:
    """Rotate cycles over all parquet sources. Episode ids are offset per source like the dataset's.

    Shares the episode loader's /tmp cache and lock, so one rank scans and the rest read the result.
    """
    memo_key = tuple((tuple(files), int(offset)) for files, offset in sources)
    if memo_key in _ROTATE_CYCLE_MEMO:
        return _ROTATE_CYCLE_MEMO[memo_key]
    t0 = time.time()
    n_files = sum(len(files) for files, _ in sources)
    n_workers = max(1, min(int(os.environ.get("FRANKA_EPISODE_READ_WORKERS", "32")), n_files or 1))

    def scan():
        parts = []
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for files, offset in sources:
                for part in pool.map(_rotate_rows, files):
                    if part is not None:
                        part["episode"] = part["episode"] + offset
                        parts.append(part)
        if not parts:
            return rotate_cycles_from_rows({"episode": np.zeros(0, np.int64)})
        return rotate_cycles_from_rows({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})

    use_cache = os.environ.get("FRANKA_EPISODE_CACHE", "1") not in ("0", "false", "False") and n_files > 0
    if not use_cache:
        cycles, src = scan(), f"{n_files} files"
    else:
        cache_dir = Path(os.environ.get("FRANKA_EPISODE_CACHE_DIR", "/tmp/franka_episode_groups"))
        all_files = [f for files, _ in sources for f in files]
        prefix = _cache_prefix(all_files, ["rotate_cycles", [o for _, o in sources]], set(), "rotate_cycles")
        cache_path = cache_dir / f"{prefix}.npz"
        with _exclusive(cache_dir / f"{prefix}.lock"):
            exists = cache_path.exists() and cache_path.stat().st_size
            if exists and (_job_id() or cache_path.stat().st_mtime >= t0):
                with np.load(cache_path) as cached:
                    cycles, src = {k: cached[k] for k in cached.files}, f"cache {cache_path.name}"
            else:
                cycles, src = scan(), f"{n_files} files"
                tmp = f"{cache_path}.tmp"
                with open(tmp, "wb") as fh:
                    np.savez(fh, **cycles)
                os.replace(tmp, cache_path)

    print(f"[FrankaDataset] rotate scan: {len(cycles['episode'])} cycles in "
          f"{len(np.unique(cycles['episode']))} episodes from {src} in {time.time() - t0:.1f}s")
    _ROTATE_CYCLE_MEMO[memo_key] = cycles
    return cycles


# --------------------------------------------------------------------------------------------
# Target-aware rotate sub-steps (--target_aware_strict_rotates)
# --------------------------------------------------------------------------------------------

_S = 0.5 ** 0.5
# ToyBlocks src/toyblocks/vecgen/symbolic/predicates.py ORI_QUATERNIONS: canonical o1..o24, (w, x, y, z), in the
# robot-base frame like observation.state.object_pose.*. A rotate's high_level_args name its source and target.
_ORI_QUATERNIONS = np.array([
    [1, 0, 0, 0], [_S, 0, 0, -_S], [0, 0, 0, -1], [_S, 0, 0, _S], [_S, 0, -_S, 0], [0.5, -0.5, -0.5, -0.5],
    [0, _S, 0, _S], [0.5, 0.5, -0.5, 0.5], [0, 0, 1, 0], [0, _S, _S, 0], [0, -1, 0, 0], [0, -_S, _S, 0],
    [_S, 0, _S, 0], [0.5, 0.5, 0.5, -0.5], [0, -_S, 0, _S], [0.5, -0.5, 0.5, 0.5], [0.5, 0.5, -0.5, -0.5],
    [0, 0, _S, _S], [0.5, 0.5, 0.5, 0.5], [_S, _S, 0, 0], [0.5, -0.5, 0.5, -0.5], [0, 0, _S, -_S],
    [0.5, -0.5, -0.5, 0.5], [_S, -_S, 0, 0],
], dtype=np.float64)
_ROTATE_DIRS = {"ccw": 1, "cw": -1}
# ToyBlocks src/toyblocks/vecgen/skills/rotate.py VERIFY_YAW_TOL_DEG: the expert's own "rotate done" yaw tolerance.
ROTATE_TARGET_TOL_DEG = 15.0
# The expert straightens onto C[ori] first when the block starts at least this far behind it (ToyBlocks
# vecgen/skills/rotate_trajectory.py ROTATE_SPLIT_TOLERANCE_DEG / ROTATE_MIN_CORRECTION_DEG: needed turn
# > 95 deg and correction >= 5 deg).
_STRAIGHTEN_BEHIND_DEG = 5.0
_RELEASE_SETTLE_FRAMES = 8  # frames after the last release before the block's end pose is read
_GRIP_CLOSED = 0.5

# small_rotation / short_straighten are only produced when their thresholds are set (classify_rotate_substeps).
SUBSTEP_KINDS = ("ok", "aborted", "missed", "partial", "wrong_target", "no_completion", "give_up",
                 "small_rotation", "short_straighten")
_ROTATE_SUBSTEP_COLS = ["episode_index", "frame_index", "timestamp", "goal.action", "action.high_level_action",
                        "action.high_level_args", "action.low_level_action", "action.gripper_position"]
_ROTATE_SUBSTEP_MEMO: dict = {}


def parse_rotate_args(high_level_args: str) -> tuple[str, int, int, int] | None:
    """``(block, direction, ori, ori2)`` from ``["robot", block, "cw"|"ccw", "oN", "oM", ...]``; 0-based ori indices,
    direction +1 = ccw. None when the args do not have that layout."""
    try:
        a = json.loads(high_level_args)
    except (ValueError, TypeError):
        return None
    if not isinstance(a, list) or len(a) < 5 or not all(isinstance(x, str) for x in a[1:5]):
        return None
    block, d, o1, o2 = a[1], a[2], a[3], a[4]
    m1, m2 = re.fullmatch(r"o(\d+)", o1), re.fullmatch(r"o(\d+)", o2)
    if d not in _ROTATE_DIRS or not m1 or not m2:
        return None
    i1, i2 = int(m1.group(1)) - 1, int(m2.group(1)) - 1
    if not (0 <= i1 < len(_ORI_QUATERNIONS) and 0 <= i2 < len(_ORI_QUATERNIONS)):
        return None
    return block, _ROTATE_DIRS[d], i1, i2


def _first_element(col) -> np.ndarray:
    """First element per row of a scalar or list column, as float64."""
    vals = column_to_numpy(col, np.float64)
    return vals.reshape(len(col), -1)[:, 0] if vals.size else np.zeros(len(col))


def _rotate_substep_rows(fpath: str) -> dict[str, np.ndarray] | None:
    """Rows of one parquet inside a high-level rotate: timestamps, labels, gripper command, parsed args and the
    rotated block's (w, x, y, z) quaternion."""
    names = pq.read_schema(fpath).names
    required = ("episode_index", "frame_index", "timestamp", "action.high_level_action",
                "action.high_level_args", "action.low_level_action", "action.gripper_position")
    if any(c not in names for c in required):
        return None
    cols = [c for c in _ROTATE_SUBSTEP_COLS if c in names]
    table = pq.read_table(fpath, columns=cols, use_threads=False, memory_map=True)
    is_rotate = column_to_numpy(pc.fill_null(pc.equal(table["action.high_level_action"], "rotate"), False))
    rows = np.flatnonzero(is_rotate)
    if not len(rows):
        return None
    table = table.take(pa.array(rows))

    args = pc.fill_null(table["action.high_level_args"], "")
    seg_key = args
    if "goal.action" in cols:
        seg_key = pc.binary_join_element_wise(pc.fill_null(table["goal.action"], ""), args, "|")
    key_enc = seg_key.combine_chunks().dictionary_encode()
    args_enc = args.combine_chunks().dictionary_encode()
    parsed = [parse_rotate_args(s) for s in args_enc.dictionary.to_pylist()]
    ai = args_enc.indices.to_numpy()
    row_block = np.array([p[0] if p else "" for p in parsed], dtype=object)[ai]
    direction = np.array([p[1] if p else 0 for p in parsed], dtype=np.int8)[ai]
    ori = np.array([p[2] if p else -1 for p in parsed], dtype=np.int16)[ai]
    ori2 = np.array([p[3] if p else -1 for p in parsed], dtype=np.int16)[ai]

    quat = np.full((len(rows), 4), np.nan)
    pose_cols = {b: f"{_OBJECT_POSE_PREFIX}{b}" for b in set(row_block.tolist())
                 if b and f"{_OBJECT_POSE_PREFIX}{b}" in names}
    if pose_cols:
        poses = pq.read_table(fpath, columns=list(pose_cols.values()), use_threads=False, memory_map=True)
        for block, col_name in pose_cols.items():
            sel = np.flatnonzero(row_block == block)
            col = poses[col_name].take(pa.array(rows[sel]))
            valid = column_to_numpy(pc.is_valid(col))
            if valid.any():
                quat[sel[valid]] = column_to_numpy(col.filter(pa.array(valid)), np.float64)[:, 3:7]

    lows = pc.fill_null(table["action.low_level_action"], "")
    return {
        "episode": column_to_numpy(table["episode_index"]).astype(np.int64),
        "frame": column_to_numpy(table["frame_index"]).astype(np.int64),
        "timestamp": column_to_numpy(table["timestamp"]).astype(np.float64),
        "key": _stable_hash(key_enc.dictionary.to_pylist())[key_enc.indices.to_numpy()],
        "start": column_to_numpy(pc.equal(lows, "rotate_start_traj")).astype(bool),
        "retract": column_to_numpy(pc.equal(lows, "rotate_retract_traj")).astype(bool),
        "grip": _first_element(table["action.gripper_position"]),
        "direction": direction, "ori": ori, "ori2": ori2, "quat": quat,
    }


def _yaw(q0: np.ndarray, q1: np.ndarray) -> float:
    return float(z_rotation_deg(np.asarray(q0, np.float64), np.asarray(q1, np.float64)))


def _classify_command(q: np.ndarray, grip: np.ndarray, start: np.ndarray, retract: np.ndarray,
                      direction: int, ori: int, ori2: int, tol: float, min_rotation: float | None = None,
                      straighten_max_short: float | None = None) -> tuple[list[tuple[int, int]], list[int], bool]:
    """Sub-steps of one rotate command as (first, last) local rows, their kind codes, and whether it gave up.

    Sub-steps end at each completion (last row of a ``rotate_retract_traj`` run, the frame ``--pause_on_attempt``
    labels -1) and also start at each switch into ``rotate_start_traj`` (an aborted approach has no completion).
    A sub-step should turn the block to the next alignment in the commanded direction: C[ori] when it starts at
    least _STRAIGHTEN_BEHIND_DEG behind it (the expert's straighten step), else C[ori2].

    Stricter rules for a memoryless policy, each off when its threshold is None, turn an otherwise ok sub-step into:
    ``small_rotation`` when the block turned less than ``min_rotation`` deg in the commanded direction (a tiny twist
    looks like doing nothing, and the straightenings it removes sit right next to the straighten / turn boundary);
    ``short_straighten`` when a straighten ends more than ``straighten_max_short`` deg short of C[ori] (its end pose
    would still ask for another straighten).
    """
    n = len(q)
    completion = retract & ~np.r_[retract[1:], False]
    rise = start & ~np.r_[False, start[:-1]]
    # A rise opens a new sub-step only when the current one already had its own (the earlier approach was aborted);
    # the gripper-open rows before a sub-step's first approach belong to it.
    bounds, seen_rise = [0], False
    for i in np.flatnonzero(rise | completion).tolist():
        if rise[i]:
            if seen_rise and bounds[-1] != i:
                bounds.append(i)
            seen_rise = True
        if completion[i] and i + 1 < n:
            bounds.append(i + 1)
            seen_rise = False
    spans = [(a, b - 1) for a, b in zip(bounds, bounds[1:] + [n])]
    c1, c2 = _ORI_QUATERNIONS[ori], _ORI_QUATERNIONS[ori2]
    give_up = abs(_yaw(q[-1], c2)) > tol
    closed = grip >= _GRIP_CLOSED
    kinds = []
    for a, b in spans:
        if give_up:
            kinds.append(SUBSTEP_KINDS.index("give_up"))
            continue
        shut = np.flatnonzero(closed[a:b + 1])
        if not len(shut):
            kinds.append(SUBSTEP_KINDS.index("aborted"))
            continue
        if not completion[b]:
            kinds.append(SUBSTEP_KINDS.index("no_completion"))
            continue
        psi = _yaw(c1, q[a]) * direction                  # + = already ahead of C[ori] in the commanded direction
        straighten = psi <= -_STRAIGHTEN_BEHIND_DEG
        sub = c1 if straighten else c2
        read = min(a + int(shut[-1]) + 1 + _RELEASE_SETTLE_FRAMES, b)
        intended, turn, resid = abs(_yaw(q[a], sub)), abs(_yaw(q[a], q[read])), abs(_yaw(q[read], sub))
        if resid <= tol and (intended < _STRAIGHTEN_BEHIND_DEG or turn >= 0.5 * intended):
            kind = "ok"
            if min_rotation is not None and _yaw(q[a], q[read]) * direction < min_rotation:
                kind = "small_rotation"
            elif straighten_max_short is not None and straighten and \
                    _yaw(sub, q[read]) * direction < -straighten_max_short:
                kind = "short_straighten"
        elif straighten and abs(_yaw(q[read], c2)) <= tol:
            kind = "wrong_target"                         # started behind but went straight to C[ori2]
        elif turn < _STRAIGHTEN_BEHIND_DEG:
            kind = "missed"
        else:
            kind = "partial"
        kinds.append(SUBSTEP_KINDS.index(kind))
    return spans, kinds, give_up


def classify_rotate_substeps(rows: dict[str, np.ndarray], tol: float = ROTATE_TARGET_TOL_DEG,
                             min_rotation: float | None = None,
                             straighten_max_short: float | None = None) -> dict[str, np.ndarray]:
    """Per rotate sub-step: episode, first / last timestamp, kind code (index into SUBSTEP_KINDS).

    Commands are runs of consecutive frames with the same (goal.action, high_level_args), stitched across files as in
    :func:`rotate_cycles_from_rows`. Commands whose args do not name ``ori`` / ``ori2`` or whose block pose is missing
    are not classified (counted in ``n_unparsed``) and keep all their rows.
    """
    out = {"episode": [], "t_first": [], "t_last": [], "kind": []}
    n_cmd = n_unparsed = n_give_up = 0
    if len(rows.get("episode", ())):
        order = np.lexsort((rows["frame"], rows["episode"]))
        r = {k: v[order] for k, v in rows.items()}
        ep, frame, key = r["episode"], r["frame"], r["key"]
        new_seg = np.ones(len(ep), dtype=bool)
        new_seg[1:] = (ep[1:] != ep[:-1]) | (key[1:] != key[:-1]) | (frame[1:] != frame[:-1] + 1)
        firsts = np.flatnonzero(new_seg)
        for a, b in zip(firsts, np.r_[firsts[1:], len(ep)]):
            n_cmd += 1
            sl = slice(a, b)
            q = r["quat"][sl]
            if r["direction"][a] == 0 or r["ori"][a] < 0 or not np.isfinite(q).all():
                n_unparsed += 1
                continue
            spans, kinds, give_up = _classify_command(q, r["grip"][sl], r["start"][sl], r["retract"][sl],
                                                      int(r["direction"][a]), int(r["ori"][a]), int(r["ori2"][a]), tol,
                                                      min_rotation, straighten_max_short)
            n_give_up += give_up
            for (s, e), k in zip(spans, kinds):
                out["episode"].append(int(ep[a]))
                out["t_first"].append(float(r["timestamp"][a + s]))
                out["t_last"].append(float(r["timestamp"][a + e]))
                out["kind"].append(k)
    return {"episode": np.asarray(out["episode"], dtype=np.int64),
            "t_first": np.asarray(out["t_first"], dtype=np.float64),
            "t_last": np.asarray(out["t_last"], dtype=np.float64),
            "kind": np.asarray(out["kind"], dtype=np.int8),
            "counts": np.array([n_cmd, n_unparsed, n_give_up], dtype=np.int64)}


def scan_rotate_substeps(sources: list[tuple[list[str], int]], tol: float = ROTATE_TARGET_TOL_DEG,
                         min_rotation: float | None = None,
                         straighten_max_short: float | None = None) -> dict[str, np.ndarray]:
    """Rotate sub-steps over all parquet sources (episode ids offset per source like the dataset's), cached like
    :func:`scan_rotate_cycles`. ``min_rotation`` / ``straighten_max_short``: see :func:`_classify_command`."""
    rules = (None if min_rotation is None else float(min_rotation),
             None if straighten_max_short is None else float(straighten_max_short))
    memo_key = (tuple((tuple(files), int(offset)) for files, offset in sources), float(tol), rules)
    if memo_key in _ROTATE_SUBSTEP_MEMO:
        return _ROTATE_SUBSTEP_MEMO[memo_key]
    t0 = time.time()
    n_files = sum(len(files) for files, _ in sources)
    n_workers = max(1, min(int(os.environ.get("FRANKA_EPISODE_READ_WORKERS", "32")), n_files or 1))

    def scan():
        parts = []
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for files, offset in sources:
                for part in pool.map(_rotate_substep_rows, files):
                    if part is not None:
                        part["episode"] = part["episode"] + offset
                        parts.append(part)
        if not parts:
            return classify_rotate_substeps({}, tol, *rules)
        return classify_rotate_substeps({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, tol, *rules)

    use_cache = os.environ.get("FRANKA_EPISODE_CACHE", "1") not in ("0", "false", "False") and n_files > 0
    if not use_cache:
        substeps, src = scan(), f"{n_files} files"
    else:
        cache_dir = Path(os.environ.get("FRANKA_EPISODE_CACHE_DIR", "/tmp/franka_episode_groups"))
        all_files = [f for files, _ in sources for f in files]
        prefix = _cache_prefix(all_files, ["rotate_substeps", float(tol), [o for _, o in sources], list(rules)], set(),
                               "rotate_substeps")
        cache_path = cache_dir / f"{prefix}.npz"
        with _exclusive(cache_dir / f"{prefix}.lock"):
            exists = cache_path.exists() and cache_path.stat().st_size
            if exists and (_job_id() or cache_path.stat().st_mtime >= t0):
                with np.load(cache_path) as cached:
                    substeps, src = {k: cached[k] for k in cached.files}, f"cache {cache_path.name}"
            else:
                substeps, src = scan(), f"{n_files} files"
                tmp = f"{cache_path}.tmp"
                with open(tmp, "wb") as fh:
                    np.savez(fh, **substeps)
                os.replace(tmp, cache_path)

    n_cmd, n_unparsed, n_give_up = (int(x) for x in substeps["counts"])
    kinds = np.bincount(substeps["kind"], minlength=len(SUBSTEP_KINDS)) if len(substeps["kind"]) else \
        np.zeros(len(SUBSTEP_KINDS), int)
    print(f"[FrankaDataset] rotate sub-step scan: {n_cmd} rotate commands ({n_unparsed} without ori/ori2 or block pose,"
          f" kept; {n_give_up} give-ups), {len(substeps['kind'])} sub-steps: "
          + ", ".join(f"{k}={int(c)}" for k, c in zip(SUBSTEP_KINDS, kinds) if c)
          + f" from {src} in {time.time() - t0:.1f}s")
    _ROTATE_SUBSTEP_MEMO[memo_key] = substeps
    return substeps


def bad_rotate_spans_by_episode(substeps: dict[str, np.ndarray]) -> dict[int, list[tuple[float, float]]]:
    """``{episode: [(t_first, t_last), ...]}`` of every sub-step whose kind is not ``ok``."""
    spans: dict[int, list[tuple[float, float]]] = {}
    bad = np.flatnonzero(substeps["kind"] != SUBSTEP_KINDS.index("ok"))
    for i in bad.tolist():
        spans.setdefault(int(substeps["episode"][i]), []).append(
            (float(substeps["t_first"][i]), float(substeps["t_last"][i])))
    return spans


def bad_rotate_start_mask(timestamps: np.ndarray, spans: list[tuple[float, float]], horizon: int,
                          switches: np.ndarray | None = None) -> np.ndarray:
    """Rows of one episode that must not start a training window: the bad sub-steps' rows, plus earlier starts whose
    ``horizon``-long action chunk would reach into them.

    With ``switches`` (``--pause_on_attempt`` completion rows, where every chunk is frozen) a chunk never crosses a
    switch, so the look-back stops after the last switch before the span.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    mask = np.zeros(len(ts), dtype=bool)
    sw = np.sort(np.asarray(switches, dtype=np.int64)) if switches is not None and len(switches) else None
    for t_first, t_last in spans:
        rows = np.flatnonzero((ts >= t_first - 1e-6) & (ts <= t_last + 1e-6))
        if not len(rows):
            continue
        first, last = int(rows[0]), int(rows[-1])
        lo = first - horizon + 1
        if sw is not None:
            k = int(np.searchsorted(sw, first, side="left")) - 1
            if k >= 0:
                lo = max(lo, int(sw[k]) + 1)
        mask[max(0, lo): last + 1] = True
    return mask


class DropSmallRotateEpisodes(DatasetFilter):
    """Drop episodes with any rotate cycle that turns the rotated block less than ``min_rotate_deg`` about world z.

    These are failed attempts (gripper goes through the motion, block does not turn) followed by retries.
    Reads parquet directly rather than through ``required_cols``: only the rotated block's pose is needed per
    rotate, and loading every ``object_pose`` column into the episode tables would cost tens of GB.
    """

    def __init__(self, min_rotate_deg: float = 10.0, **kwargs: Any):
        super().__init__(**self.prepare_kwargs_for_super(locals()))
        self.min_rotate_deg = float(min_rotate_deg)
        self._sources: list[tuple[list[str], int]] | None = None

    @property
    def required_cols(self) -> list[str]:
        return []

    @property
    def binary_parameters(self) -> dict[str, tuple]:
        return {}

    def bind_sources(self, sources: list[tuple[list[str], int]]) -> None:
        self._sources = sources

    def apply(self, episode_groups: dict) -> tuple[set[int], set[int], set[int]]:
        if self._sources is None:
            raise RuntimeError(f"{self!r}: bind_sources() must be called before apply()")
        cycles = scan_rotate_cycles(self._sources)
        small = np.abs(cycles["yaw_deg"]) < self.min_rotate_deg
        bad = set(cycles["episode"][small].tolist())
        outliers = {ep for ep in episode_groups if ep in bad}
        return set(episode_groups) - outliers, outliers, set()


if __name__ == "__main__":
    import os
    from contextlib import redirect_stdout, redirect_stderr

    import rtamt

    def run_silently(fn, *args, **kwargs):
        with open(os.devnull, "w") as devnull:
            with (redirect_stdout(devnull), redirect_stderr(devnull)):
                return fn(*args, **kwargs)

    def classify_episodes_xy_box_over_time(
            episode_groups: dict,
            object_col: str,
            bounds: tuple[float, float, float, float],
    ) -> tuple[set[int], set[int], set[int]]:
        """Classify episodes by whether the tracked object stays inside/outside a box.

        Extracts XY from ``object_col`` (first 2 elements of the pose vector) and checks
        against ``bounds`` = (x_lo, x_hi, y_lo, y_hi).

        Returns (inside_eps, outside_eps, straddler_eps):
          - inside_eps: object always within box (all frames satisfy bounds)
          - outside_eps: object never within box (no frame satisfies bounds)
          - straddler_eps: object crosses the boundary (dropped for clean split)
        """
        x_lo, x_hi, y_lo, y_hi = bounds
        inside_eps: set[int] = set()
        outside_eps: set[int] = set()
        straddler_eps: set[int] = set()

        for ep, ep_df in episode_groups.items():
            x = ep_df[f"{object_col}.x"].to_numpy(dtype='float32')
            y = ep_df[f"{object_col}.y"].to_numpy(dtype='float32')
            rho_box = conj(x - x_lo, x_hi - x, y - y_lo, y_hi - y)

            if always(rho_box)[0] >= 0:
                inside_eps.add(ep)
            elif eventually(rho_box)[0] < 0:
                outside_eps.add(ep)
            else:
                straddler_eps.add(ep)

        return inside_eps, outside_eps, straddler_eps

    def classify_episodes_xy_box_over_time_rtamt(
            episode_groups: dict,
            object_col: str,
            bounds: tuple[float, float, float, float],
    ) -> tuple[set[int], set[int], set[int]]:
        x_lo, x_hi, y_lo, y_hi = bounds
        inside_eps: set[int] = set()
        outside_eps: set[int] = set()
        straddler_eps: set[int] = set()

        spec = rtamt.STLDiscreteTimeSpecification()
        spec.declare_var('x', 'float')
        spec.declare_var('y', 'float')
        spec.declare_const('x_lo', 'float', x_lo)
        spec.declare_const('x_hi', 'float', x_hi)
        spec.declare_const('y_lo', 'float', y_lo)
        spec.declare_const('y_hi', 'float', y_hi)
        spec.spec = '(x >= x_lo) and (x <= x_hi) and (y >= y_lo) and (y <= y_hi)'
        spec.parse()

        for ep, ep_df in episode_groups.items():
            x = ep_df[f"{object_col}.x"].to_numpy(dtype='float32')
            y = ep_df[f"{object_col}.y"].to_numpy(dtype='float32')

            spec.reset()
            in_box = np.array(spec.evaluate({"time": list(range(len(x))), "x": x, "y": y}))[:, 1] >= 0

            if in_box.all():
                inside_eps.add(ep)
            elif not in_box.any():
                outside_eps.add(ep)
            else:
                straddler_eps.add(ep)

        return inside_eps, outside_eps, straddler_eps


    def compare(bounds=(-1.,1.,-.5,.5)):
        import time
        import cProfile
        import pstats

        import pandas as pd
        import pyarrow as pa

        profiler = cProfile.Profile()

        groups = {}
        for r in np.linspace(min(bounds[1], bounds[2]) / 2.0, max(bounds[1], bounds[2]) * 2.0, 100, endpoint=True):
            x = r * np.cos(np.linspace(0, 2 * np.pi, 360), dtype=np.float32)
            y = r / 2 * np.sin(np.linspace(0, 2 * np.pi, 360), dtype=np.float32)
            z = np.array([0.1] * 360, dtype=np.float32)
            groups[r] = pd.DataFrame({f"block.{x}": ar for x, ar in zip("xyz", [x, y, z])})

        object_col = "block"

        table_groups = {ep: pa.Table.from_pandas(group) for ep, group in groups.items()}
        for ep, table in table_groups.items():
            xy = np.stack([table[f"{object_col}.x"].to_numpy(), table[f"{object_col}.y"].to_numpy()], axis=-1)
            table_groups[ep] = table.add_column(0, object_col, pa.FixedShapeTensorArray.from_numpy_ndarray(xy))

        dfilter = ClassifyEpisodesSpatial(
            spatial_region="inside", object_col=object_col, bounds=bounds, inside_outside_margin=0.0
        )

        def wrap_filter(episode_groups, *args, **kwargs):
            return dfilter.apply(episode_groups)

        for method_name, method in zip(["simple", "filter", "rtamt"], [classify_episodes_xy_box_over_time, wrap_filter, classify_episodes_xy_box_over_time_rtamt]):
            print(f"Benchmarking {method_name}...")

            stime = time.time()
            inside, outside, straddler = None, None, None

            def to_silence():
                nonlocal stime, inside, outside, straddler
                # print(f"Warming up {method_name}...")
                cur_groups = groups if method_name not in ["filter"] else table_groups
                inside, outside, straddler = method(cur_groups, object_col=object_col, bounds=bounds)
                stime = time.time()
                if method_name == "filter":
                    profiler.enable()
                for _ in range(5):
                    inside, outside, straddler = method(cur_groups, object_col=object_col, bounds=bounds)
                if method_name == "filter":
                    profiler.disable()

            run_silently(to_silence)

            print(f"{method_name} completed in {time.time() - stime:.2} s")
            for name, bucket in zip(["inside", "outside", "straddler"], [inside, outside, straddler]):
                print(f"  {name}: {len(bucket)} [{min(bucket):.2}, {max(bucket):.2}]")

        print("\nPROFILER:")
        stats = pstats.Stats(profiler).sort_stats("cumtime")
        stats.print_stats(50)

    compare()
