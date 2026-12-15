"""Per-row calibration check (FrankaMultiModalDataset._check_row_intrinsics)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

from hvla.dataloader.franka_dataset import FrankaMultiModalDataset

COL = "observation.camera_intrinsics.front_camera"
K = [400.0, 0.0, 320.0, 0.0, 400.0, 180.0, 0.0, 0.0, 1.0]


def _check(tables: dict[int, pa.Table]) -> None:
    fake = SimpleNamespace(
        _episode_groups=tables,
        _intrinsics_cols={"front_camera": COL},
        _episode_root={},
        root=Path("/data"),
        split="train",
    )
    FrankaMultiModalDataset._check_row_intrinsics(fake)


def test_valid_rows_pass():
    _check({0: pa.table({COL: [K, K]}), 1: pa.table({COL: pa.array([K], pa.list_(pa.float32(), 9))})})


@pytest.mark.parametrize("table, reason", [
    (pa.table({"timestamp": [0.0]}), "no observation.camera_intrinsics"),
    (pa.table({COL: [K, None]}), "null"),
    (pa.table({COL: [K, K[:4]]}), "without 9 values"),
    (pa.table({COL: [K, [0.0] * 9]}), "invalid"),
    (pa.table({COL: [[float("nan")] + K[1:]]}), "invalid"),
])
def test_any_bad_row_fails(table, reason):
    with pytest.raises(ValueError, match=reason):
        _check({0: pa.table({COL: [K]}), 7: table})
