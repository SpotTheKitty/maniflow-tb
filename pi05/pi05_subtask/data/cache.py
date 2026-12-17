"""Build a compact, memory-mappable cache of a ToyBlocks LeRobot v3.0 dataset.

The ToyBlocks stack datasets are large (tens of millions of frames each, ~100
columns per frame). openpi's torch DataLoader uses ``spawn`` workers, so the
dataset object is pickled into every worker: holding per-frame arrays in Python
memory would copy GBs into each worker.

Instead we read the handful of columns we need once and write them to ``.npy``
files that every worker opens with ``mmap_mode="r"`` (shared through the page
cache). The cache directory for one dataset looks like::

    <cache_dir>/
        meta.json          # source root, counts, subtask vocab, per-episode task text
        state.npy          # (N, 8)  f32  joint_position(7) + gripper_position(1)
        actions.npy        # (N, 9)  f32  joint_target(7) + gripper_position(1) + pd_mode(1)
        timestamp.npy      # (N,)    f32  seconds since episode start
        goal_pos.npy       # (N, 2)  f32  goal.position (image pixel coords, NaN if absent)
        subtask_code.npy   # (N,)    i32  index into meta.json["subtask_vocab"] (goal.action)
        is_valid.npy       # (N,)    bool action.is_valid
        episode_pos.npy    # (N,)    i32  row -> position in the episodes table
        episodes.npz       # per-episode: index, from/to rows, video chunk/file/from_ts per camera

Usage (run once per dataset; ~minutes with many processes)::

    python -m pi05_subtask.data.cache \
        --dataset-roots /data/stack3_a /data/stack3_b \
        --cache-base-dir ./openpi_cache
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import fcntl
import glob
import json
import logging
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

CACHE_VERSION = 1

# Camera videos we index (the 224x224 variants are what we train on by default; the
# full-res keys are indexed too so switching cameras does not need a cache rebuild).
CAMERA_KEYS = (
    "observation.images.camera:front_camera_224",
    "observation.images.camera:gripper_camera_224",
    "observation.images.camera:front_camera",
    "observation.images.camera:gripper_camera",
)

_FLOAT_COLUMNS = {
    # name in cache -> list of (parquet column, dim)
    "state": [("observation.state.joint_position", 7), ("observation.state.gripper_position", 1)],
    "actions": [("action.joint_target", 7), ("action.gripper_position", 1), ("action.pd_mode", 1)],
    "goal_pos": [("goal.position", 2)],
}
_SUBTASK_COLUMN = "goal.action"
_EPISODE_TEXT_COLUMNS = ("pddl_goal", "block_variable_map")


def default_cache_dir(cache_base_dir: str | os.PathLike, dataset_root: str | os.PathLike) -> Path:
    return Path(cache_base_dir) / Path(dataset_root).name


# ----------------------------------------------------------------------------
# High-level task text from the PDDL goal
# ----------------------------------------------------------------------------
_ON_TABLE_RE = re.compile(r"\(\s*on_table\s+([^\s()]+)\s+[^\s()]+\s*\)")
_ON_RE = re.compile(r"\(\s*on\s+([^\s()]+)\s+([^\s()]+)\s*\)")


def parse_stack_order(pddl_goal: str) -> list[str]:
    """Return the goal tower as PDDL variable names, bottom -> top.

    ``(on_table b0 table) (on b1 b0) (on b2 b1)`` -> ``[b0, b1, b2]``. If several
    towers are present the tallest one is returned.
    """
    on_pairs = _ON_RE.findall(pddl_goal or "")
    above: dict[str, str] = {}
    for top, below in on_pairs:
        above[below] = top
    bases = _ON_TABLE_RE.findall(pddl_goal or "")
    if not bases:
        # No explicit on_table: bottoms are blocks that never appear on top of another.
        tops = {t for t, _ in on_pairs}
        bases = [b for _, b in on_pairs if b not in tops]
    best: list[str] = []
    for base in bases:
        chain = [base]
        seen = {base}
        while chain[-1] in above and above[chain[-1]] not in seen:
            nxt = above[chain[-1]]
            chain.append(nxt)
            seen.add(nxt)
        if len(chain) > len(best):
            best = chain
    return best


def block_label(var: str, block_variable_map: dict) -> str:
    """Human-visible label of a PDDL block variable: its glyph, else its color."""
    info = block_variable_map.get(var) or {}
    if info.get("glyph"):
        return str(info["glyph"])
    if info.get("color"):
        return str(info["color"])
    return var.removeprefix("block_")


def stack_task_text(pddl_goal: str, block_variable_map_json: str, *, order: str = "top_to_bottom") -> str:
    """``"Stack S 3 D"`` (bottom -> top by default). Empty string if unparsable."""
    chain = parse_stack_order(pddl_goal)
    if len(chain) < 2:
        return ""
    try:
        bvm = json.loads(block_variable_map_json) if block_variable_map_json else {}
    except json.JSONDecodeError:
        bvm = {}
    labels = [block_label(v, bvm) for v in chain]
    if order == "top_to_bottom":
        labels = labels[::-1]
    elif order != "bottom_to_top":
        raise ValueError(f"Unknown stack order {order!r}")
    return "Stack " + " ".join(labels)


# ----------------------------------------------------------------------------
# Column helpers
# ----------------------------------------------------------------------------
def _list_column_to_array(column, dim: int) -> np.ndarray:
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    n = len(arr)
    if pa.types.is_floating(arr.type) or pa.types.is_integer(arr.type) or pa.types.is_boolean(arr.type):
        return arr.to_numpy(zero_copy_only=False).astype(np.float32).reshape(n, 1)
    if arr.null_count == 0:
        values = arr.values.to_numpy(zero_copy_only=False).astype(np.float32)
        if values.shape[0] == n * dim:
            return values.reshape(n, dim)
    out = np.full((n, dim), np.nan, dtype=np.float32)
    for i, v in enumerate(arr.to_pylist()):
        if v is None:
            continue
        flat = np.asarray(v, dtype=np.float32).reshape(-1)
        out[i, : min(dim, flat.shape[0])] = flat[:dim]
    return out


def _scalar(column) -> np.ndarray:
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if pa.types.is_list(arr.type) or pa.types.is_fixed_size_list(arr.type):
        arr = arr.flatten()
    return arr.to_numpy(zero_copy_only=False)


def _string_codes(column) -> tuple[np.ndarray, list[str]]:
    """Dictionary-encode a (possibly list-wrapped) string column -> (codes, local vocab)."""
    arr = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if pa.types.is_list(arr.type) or pa.types.is_fixed_size_list(arr.type):
        arr = arr.flatten()
    if not pa.types.is_dictionary(arr.type):
        arr = arr.dictionary_encode()
    vocab = ["" if v is None else str(v) for v in arr.dictionary.to_pylist()]
    idx = arr.indices
    codes = idx.fill_null(-1).to_numpy(zero_copy_only=False).astype(np.int64) if idx.null_count else (
        idx.to_numpy(zero_copy_only=False).astype(np.int64)
    )
    return codes, vocab


# ----------------------------------------------------------------------------
# Per-file worker
# ----------------------------------------------------------------------------
def _process_data_file(path: str, tmp_dir: str, num_rows: int) -> dict:
    float_cols = [c for comps in _FLOAT_COLUMNS.values() for c, _ in comps]
    columns = ["index", "episode_index", "timestamp", "action.is_valid", _SUBTASK_COLUMN, *float_cols]
    schema_names = set(pq.read_schema(path).names)
    ep_text_cols = [c for c in _EPISODE_TEXT_COLUMNS if c in schema_names]
    table = pq.read_table(
        path,
        columns=columns + ep_text_cols,
        read_dictionary=[_SUBTASK_COLUMN, *ep_text_cols],
    )
    rows = _scalar(table["index"]).astype(np.int64)
    if rows.size and (rows.min() < 0 or rows.max() >= num_rows):
        raise ValueError(f"{path}: index out of range [0, {num_rows})")

    def _open(name):
        return np.load(os.path.join(tmp_dir, f"{name}.npy"), mmap_mode="r+")

    for name, comps in _FLOAT_COLUMNS.items():
        arr = np.concatenate([_list_column_to_array(table[c], d) for c, d in comps], axis=1)
        mm = _open(name)
        mm[rows] = arr
        mm.flush()
        del mm
    mm = _open("timestamp")
    mm[rows] = _scalar(table["timestamp"]).astype(np.float32)
    mm.flush()
    mm = _open("is_valid")
    mm[rows] = _scalar(table["action.is_valid"]).astype(bool)
    mm.flush()
    del mm

    sub_codes, sub_vocab = _string_codes(table[_SUBTASK_COLUMN])

    # First occurrence of each episode in this file -> its PDDL goal / block map.
    episodes = _scalar(table["episode_index"]).astype(np.int64)
    uniq, first = np.unique(episodes, return_index=True)
    ep_text: dict[int, dict[str, str]] = {}
    text_cols = {c: _string_codes(table[c]) for c in ep_text_cols}
    for ep, i in zip(uniq.tolist(), first.tolist()):
        ep_text[int(ep)] = {c: (vocab[codes[i]] if codes[i] >= 0 else "") for c, (codes, vocab) in text_cols.items()}

    return {
        "rows": rows,
        "sub_codes": sub_codes,
        "sub_vocab": sub_vocab,
        "ep_text": ep_text,
        # Sparse (row, episode_index) sample used to verify the row -> episode mapping.
        "check": (rows[::997], episodes[::997]),
    }


# ----------------------------------------------------------------------------
# Builder
# ----------------------------------------------------------------------------
def _read_episodes_table(root: Path) -> dict[str, np.ndarray]:
    files = sorted(glob.glob(str(root / "meta" / "episodes" / "chunk-*" / "file-*.parquet")))
    if not files:
        raise FileNotFoundError(f"No meta/episodes parquet files under {root}")
    schema_names = set(pq.read_schema(files[0]).names)
    cols = ["episode_index", "length", "dataset_from_index", "dataset_to_index"]
    cams = [k for k in CAMERA_KEYS if f"videos/{k}/file_index" in schema_names]
    for k in cams:
        cols += [f"videos/{k}/chunk_index", f"videos/{k}/file_index", f"videos/{k}/from_timestamp"]
    tables = [pq.read_table(f, columns=cols) for f in files]
    table = pa.concat_tables(tables)
    out = {
        "episode_index": _scalar(table["episode_index"]).astype(np.int64),
        "from": _scalar(table["dataset_from_index"]).astype(np.int64),
        "to": _scalar(table["dataset_to_index"]).astype(np.int64),
    }
    for ci, k in enumerate(cams):
        out[f"cam{ci}_chunk"] = _scalar(table[f"videos/{k}/chunk_index"]).astype(np.int32)
        out[f"cam{ci}_file"] = _scalar(table[f"videos/{k}/file_index"]).astype(np.int32)
        out[f"cam{ci}_from_ts"] = _scalar(table[f"videos/{k}/from_timestamp"]).astype(np.float64)
    order = np.argsort(out["from"], kind="stable")
    out = {k: v[order] for k, v in out.items()}
    out["camera_keys"] = np.asarray(cams)
    return out


def build_cache(dataset_root: str, cache_dir: str | os.PathLike, *, num_procs: int = 32, overwrite: bool = False) -> Path:
    root = Path(dataset_root)
    cache_dir = Path(cache_dir)
    if (cache_dir / "meta.json").exists() and not overwrite:
        log.info("Cache already exists at %s", cache_dir)
        return cache_dir

    t0 = time.time()
    info = json.loads((root / "meta" / "info.json").read_text())
    num_rows = int(info["total_frames"])
    episodes = _read_episodes_table(root)
    if int(episodes["to"].max()) != num_rows:
        raise ValueError(f"episodes table covers {episodes['to'].max()} rows, info.json says {num_rows}")

    tmp_dir = cache_dir.parent / f".{cache_dir.name}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    shapes = {
        "state": ((num_rows, 8), np.float32),
        "actions": ((num_rows, 9), np.float32),
        "goal_pos": ((num_rows, 2), np.float32),
        "timestamp": ((num_rows,), np.float32),
        "is_valid": ((num_rows,), bool),
    }
    for name, (shape, dtype) in shapes.items():
        mm = np.lib.format.open_memmap(tmp_dir / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
        if np.issubdtype(dtype, np.floating):
            mm[:] = np.nan
        del mm

    # Row -> episode position (rows are contiguous per episode, in order).
    if episodes["from"][0] != 0 or not np.array_equal(episodes["from"][1:], episodes["to"][:-1]):
        raise ValueError("meta/episodes rows are not contiguous; cannot build row -> episode map")
    lengths = (episodes["to"] - episodes["from"]).astype(np.int64)
    episode_pos = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    np.save(tmp_dir / "episode_pos.npy", episode_pos)

    data_files = sorted(glob.glob(str(root / "data" / "chunk-*" / "file-*.parquet")))
    log.info("Building cache for %s: %d rows, %d episodes, %d data files", root, num_rows, len(lengths), len(data_files))

    subtask_vocab: list[str] = [""]
    subtask_lookup: dict[str, int] = {"": 0}
    subtask_code = np.full(num_rows, -1, dtype=np.int32)
    ep_text: dict[int, dict[str, str]] = {}
    seen = np.zeros(num_rows, dtype=bool)

    with cf.ProcessPoolExecutor(max_workers=num_procs) as ex:
        futures = {ex.submit(_process_data_file, f, str(tmp_dir), num_rows): f for f in data_files}
        for n_done, fut in enumerate(cf.as_completed(futures), 1):
            res = fut.result()
            local_to_global = np.empty(len(res["sub_vocab"]), dtype=np.int32)
            for li, s in enumerate(res["sub_vocab"]):
                s = s.strip()
                gi = subtask_lookup.get(s)
                if gi is None:
                    gi = len(subtask_vocab)
                    subtask_vocab.append(s)
                    subtask_lookup[s] = gi
                local_to_global[li] = gi
            codes = np.where(res["sub_codes"] >= 0, local_to_global[np.maximum(res["sub_codes"], 0)], 0)
            subtask_code[res["rows"]] = codes
            seen[res["rows"]] = True
            chk_rows, chk_eps = res["check"]
            if not np.array_equal(episodes["episode_index"][episode_pos[chk_rows]], chk_eps):
                raise ValueError(f"{futures[fut]}: row -> episode mapping disagrees with episode_index column")
            for ep, txt in res["ep_text"].items():
                ep_text.setdefault(ep, txt)
            if n_done % 25 == 0 or n_done == len(data_files):
                log.info("  %d/%d files (%.0fs)", n_done, len(data_files), time.time() - t0)

    if not seen.all():
        raise ValueError(f"{(~seen).sum()} rows were not covered by any data file")
    np.save(tmp_dir / "subtask_code.npy", subtask_code)
    np.savez(tmp_dir / "episodes.npz", **episodes)

    tasks, n_bad = [], 0
    for ep in episodes["episode_index"].tolist():
        txt = ep_text.get(int(ep), {})
        tasks.append({"pddl_goal": txt.get("pddl_goal", ""), "block_variable_map": txt.get("block_variable_map", "")})
        if len(parse_stack_order(tasks[-1]["pddl_goal"])) < 2:
            n_bad += 1
    if n_bad:
        log.warning("%d/%d episodes have no parsable stack goal", n_bad, len(tasks))

    meta = {
        "cache_version": CACHE_VERSION,
        "source_root": str(root),
        "num_rows": num_rows,
        "num_episodes": int(len(lengths)),
        "fps": float(info.get("fps", 25)),
        "subtask_vocab": subtask_vocab,
        "episode_tasks": tasks,
    }
    (tmp_dir / "meta.json").write_text(json.dumps(meta))

    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    os.replace(tmp_dir, cache_dir)
    log.info("Wrote cache %s in %.0fs (subtask vocab: %s)", cache_dir, time.time() - t0, subtask_vocab)
    return cache_dir


def ensure_cache(dataset_root: str, cache_dir: str | os.PathLike, *, num_procs: int = 32) -> Path:
    """Build the cache if missing; safe to call from many processes at once (file lock)."""
    cache_dir = Path(cache_dir)
    if (cache_dir / "meta.json").exists():
        return cache_dir
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir.parent / f".{cache_dir.name}.lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if not (cache_dir / "meta.json").exists():
                build_cache(dataset_root, cache_dir, num_procs=num_procs)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return cache_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-roots", nargs="+", required=True)
    p.add_argument("--cache-base-dir", required=True)
    p.add_argument("--num-procs", type=int, default=32)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for root in args.dataset_roots:
        build_cache(root, default_cache_dir(args.cache_base_dir, root), num_procs=args.num_procs, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
