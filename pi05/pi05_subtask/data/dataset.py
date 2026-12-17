"""Torch dataset over one or more ToyBlocks caches (see ``data/cache.py``).

Each item is the raw dict consumed by ``policy.ToyBlocksInputs``::

    {
        "image":       (360, 640, 3) uint8   # front camera (full res)
        "wrist_image": (360, 640, 3) uint8   # gripper camera (full res)
        "state":       (8,)  float32         # 7 joint positions + gripper
        "actions":     (H, 9) float32        # 7 joint targets + gripper + pd_mode
        "prompt":      str                   # high-level task, e.g. "Stack D 3 S" (D on 3 on S)
        "subtask":     str                   # goal.action [+ " at x, y"], or "done"
    }

The object only holds file paths plus small per-dataset metadata; the per-frame
arrays are opened lazily with ``mmap_mode="r"`` inside each worker, so pickling it
into openpi's ``spawn`` dataloader workers is cheap.
"""

from __future__ import annotations

import concurrent.futures as cf
import dataclasses
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from pi05_subtask.data.cache import stack_task_text
from pi05_subtask.data.video import decode_frame as _decode_frame

log = logging.getLogger(__name__)

FRONT_CAMERA = "observation.images.camera:front_camera"
GRIPPER_CAMERA = "observation.images.camera:gripper_camera"
FRONT_CAMERA_224 = "observation.images.camera:front_camera_224"
GRIPPER_CAMERA_224 = "observation.images.camera:gripper_camera_224"

DONE_SUBTASK = "done"

# Per-process thread pool: the two camera files are read/decoded concurrently. Cold
# reads from network storage are latency-bound (~0.5 s/file), so this roughly halves item time.
_DECODE_POOL: cf.ThreadPoolExecutor | None = None


def _decode_pool() -> cf.ThreadPoolExecutor:
    global _DECODE_POOL
    if _DECODE_POOL is None:
        _DECODE_POOL = cf.ThreadPoolExecutor(max_workers=2)
    return _DECODE_POOL


@dataclasses.dataclass(frozen=True)
class ToyBlocksDatasetConfig:
    # One cache dir per source dataset (built by ``cache.build_cache``).
    cache_dirs: tuple[str, ...]
    action_horizon: int = 50
    # (base, wrist) cameras, full resolution (640x360); resizing / the table crop
    # happen in ``policy.ToyBlocksInputs``. Must be indexed in the cache.
    camera_keys: tuple[str, str] = (FRONT_CAMERA, GRIPPER_CAMERA)
    # Append " at x, y" (goal.position, image pixel coords) to the subtask text.
    include_goal_position: bool = True
    # Keep the relabelled trailing "done" frames (subtask "done") so the model learns to stop.
    include_done: bool = True
    # Order of the blocks in the "Stack ..." task prompt.
    stack_order: str = "top_to_bottom"
    # Held-out split: the first ``holdout_frac`` of each dataset's episodes (in episode order) are
    # "val"; training uses "train" (the rest). "all" ignores the holdout.
    split: str = "train"
    holdout_frac: float = 0.05


class _CacheView:
    """Lazy per-process view of one cache dir."""

    def __init__(self, cache_dir: str, cfg: ToyBlocksDatasetConfig):
        self.cache_dir = Path(cache_dir)
        meta = json.loads((self.cache_dir / "meta.json").read_text())
        self.source_root = Path(meta["source_root"])
        self.subtask_vocab: list[str] = meta["subtask_vocab"]
        self.tasks: list[str] = [
            stack_task_text(t["pddl_goal"], t["block_variable_map"], order=cfg.stack_order) for t in meta["episode_tasks"]
        ]
        eps = np.load(self.cache_dir / "episodes.npz")
        self.ep_to = eps["to"]
        cam_keys = [str(k) for k in eps["camera_keys"]]
        self.cams = []
        for key in cfg.camera_keys:
            if key not in cam_keys:
                raise KeyError(f"Camera {key!r} not indexed in {cache_dir} (have {cam_keys})")
            ci = cam_keys.index(key)
            self.cams.append((key, eps[f"cam{ci}_chunk"], eps[f"cam{ci}_file"], eps[f"cam{ci}_from_ts"]))
        samples = np.load(_samples_path(self.cache_dir, cfg), mmap_mode="r")
        lo, hi = split_bounds(self.cache_dir, cfg, samples)
        self.samples = samples[lo:hi]
        self._arrays: dict[str, np.ndarray] = {}

    def arr(self, name: str) -> np.ndarray:
        a = self._arrays.get(name)
        if a is None:
            a = np.load(self.cache_dir / f"{name}.npy", mmap_mode="r")
            self._arrays[name] = a
        return a

    def video_path(self, cam: int, ep: int) -> tuple[Path, float]:
        key, chunk, file, from_ts = self.cams[cam]
        path = self.source_root / "videos" / key / f"chunk-{int(chunk[ep]):03d}" / f"file-{int(file[ep]):03d}.mp4"
        return path, float(from_ts[ep])


def _sample_options_key(cfg: ToyBlocksDatasetConfig) -> str:
    opts = {"include_done": cfg.include_done, "stack_order": cfg.stack_order, "v": 1}
    return hashlib.sha1(json.dumps(opts, sort_keys=True).encode()).hexdigest()[:10]


def _samples_path(cache_dir: Path, cfg: ToyBlocksDatasetConfig) -> Path:
    return cache_dir / f"samples_{_sample_options_key(cfg)}.npy"


def split_bounds(cache_dir: str | os.PathLike, cfg: ToyBlocksDatasetConfig, samples: np.ndarray) -> tuple[int, int]:
    """[lo, hi) slice of the (sorted) sample rows that belongs to ``cfg.split``.

    Rows are stored episode by episode in episode order, so the first ``holdout_frac`` of episodes
    is a prefix of the rows: everything before the first row of episode ``n_holdout``.
    """
    if cfg.split == "all" or cfg.holdout_frac <= 0:
        return 0, int(samples.shape[0])
    if cfg.split not in ("train", "val"):
        raise ValueError(f"split must be 'train', 'val' or 'all', got {cfg.split!r}")
    ep_from = np.load(Path(cache_dir) / "episodes.npz")["from"]
    n_holdout = min(len(ep_from), int(np.ceil(cfg.holdout_frac * len(ep_from))))
    boundary_row = int(ep_from[n_holdout]) if n_holdout < len(ep_from) else np.iinfo(np.int64).max
    cut = int(np.searchsorted(samples, boundary_row, side="left"))
    return (cut, int(samples.shape[0])) if cfg.split == "train" else (0, cut)


def build_sample_index(cache_dir: str | os.PathLike, cfg: ToyBlocksDatasetConfig) -> Path:
    """Rows usable as a window start: valid action, non-empty subtask, parsable task."""
    cache_dir = Path(cache_dir)
    out = _samples_path(cache_dir, cfg)
    if out.exists():
        return out
    meta = json.loads((cache_dir / "meta.json").read_text())
    vocab = meta["subtask_vocab"]
    bad_code = np.array([(not s.strip()) or (s.strip().lower() == DONE_SUBTASK and not cfg.include_done) for s in vocab])
    ep_ok = np.array(
        [bool(stack_task_text(t["pddl_goal"], t["block_variable_map"], order=cfg.stack_order)) for t in meta["episode_tasks"]]
    )
    code = np.load(cache_dir / "subtask_code.npy", mmap_mode="r")
    valid = np.load(cache_dir / "is_valid.npy", mmap_mode="r")
    ep_pos = np.load(cache_dir / "episode_pos.npy", mmap_mode="r")
    keep = np.asarray(valid) & ~bad_code[np.asarray(code)] & ep_ok[np.asarray(ep_pos)]
    rows = np.flatnonzero(keep).astype(np.int64 if keep.size >= 2**31 else np.int32)
    tmp = out.with_suffix(f".tmp{os.getpid()}.npy")
    np.save(tmp, rows)
    os.replace(tmp, out)
    log.info("%s: %d / %d rows usable (%s)", cache_dir.name, rows.size, keep.size, out.name)
    return out


class ToyBlocksSubtaskDataset:
    """Random access over all usable frames of several ToyBlocks caches."""

    def __init__(self, cfg: ToyBlocksDatasetConfig):
        self.cfg = cfg
        for d in cfg.cache_dirs:
            build_sample_index(d, cfg)
        counts = []
        for d in cfg.cache_dirs:
            lo, hi = split_bounds(d, cfg, np.load(_samples_path(Path(d), cfg), mmap_mode="r"))
            counts.append(hi - lo)
        self._offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        self._views: list[_CacheView] | None = None
        log.info(
            "ToyBlocksSubtaskDataset[%s, holdout %.0f%%]: %s windows from %s",
            cfg.split, 100 * cfg.holdout_frac, counts, [Path(d).name for d in cfg.cache_dirs],
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_views"] = None  # re-opened lazily in each worker
        return state

    def _get_views(self) -> list[_CacheView]:
        if self._views is None:
            self._views = [_CacheView(d, self.cfg) for d in self.cfg.cache_dirs]
        return self._views

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def locate(self, idx: int) -> tuple[int, int]:
        if idx < 0:
            idx += len(self)
        d = int(np.searchsorted(self._offsets, idx, side="right") - 1)
        row = int(self._get_views()[d].samples[idx - self._offsets[d]])
        return d, row

    def subtask_text(self, view: _CacheView, row: int) -> str:
        text = view.subtask_vocab[int(view.arr("subtask_code")[row])].strip()
        if text.lower() == DONE_SUBTASK:
            return DONE_SUBTASK
        if self.cfg.include_goal_position:
            pos = view.arr("goal_pos")[row]
            if np.all(np.isfinite(pos)):
                text = f"{text} at {int(pos[0])}, {int(pos[1])}"
        return text

    def __getitem__(self, idx: int) -> dict[str, Any]:
        d, row = self.locate(int(idx))
        view = self._get_views()[d]
        ep = int(view.arr("episode_pos")[row])
        ep_end = int(view.ep_to[ep])

        # Action chunk; past the episode end we repeat the final action (the robot holds).
        rows = np.minimum(np.arange(row, row + self.cfg.action_horizon), ep_end - 1)
        actions = np.asarray(view.arr("actions")[rows], dtype=np.float32)
        state = np.asarray(view.arr("state")[row], dtype=np.float32)

        ts = float(view.arr("timestamp")[row])
        futures = []
        for cam in range(2):
            path, from_ts = view.video_path(cam, ep)
            futures.append(_decode_pool().submit(_decode_frame, path, from_ts + ts))
        images = [f.result() for f in futures]

        return {
            "image": images[0],
            "wrist_image": images[1],
            "state": state,
            "actions": actions,
            "prompt": view.tasks[ep],
            "subtask": self.subtask_text(view, row),
        }
