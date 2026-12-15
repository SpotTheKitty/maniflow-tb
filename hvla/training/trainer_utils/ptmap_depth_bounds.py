"""Per-camera depth Z validity from ``framework.per_camera_ptmap_bounds``.

Used by ``datasets.vla_data.mask_depth_outside_ptmap_bounds`` (on with ``--ptmap_noise``): depth whose
Z lies outside the bounds the obs encoder normalizes with is set to 0 (no measurement), which is what
the ToyBlocks policy server does with eval depth.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

# Matches the bounds scripts/train_maniflow.py sets with ``--per_cam_norm`` (auto-on for depth).
DEFAULT_FRANKA_PER_CAMERA_PTMAP_BOUNDS: dict[str, dict[str, list[float]]] = {
    "front_depth": {"min": [-0.6, -0.4, 0.4], "max": [0.6, 0.3, 1.0]},
    "gripper_depth": {"min": [-0.5, -0.4, 0.1], "max": [0.5, 0.4, 0.8]},
}

_CAM_TO_DEPTH_KEY = {
    "front_camera": "front_depth",
    "gripper_camera": "gripper_depth",
}


def depth_key_for_cam(cam_name: str) -> str:
    if cam_name not in _CAM_TO_DEPTH_KEY:
        raise KeyError(f"unknown camera {cam_name!r}; expected one of {sorted(_CAM_TO_DEPTH_KEY)}")
    return _CAM_TO_DEPTH_KEY[cam_name]


def z_bounds_for_depth_key(
    depth_key: str,
    bounds_dict: Mapping[str, Mapping[str, list[float]]],
    *,
    ptmap_min: list[float] | None = None,
    ptmap_max: list[float] | None = None,
) -> tuple[float, float]:
    if depth_key in bounds_dict:
        b = bounds_dict[depth_key]
        return float(b["min"][2]), float(b["max"][2])
    if ptmap_min is not None and ptmap_max is not None:
        return float(ptmap_min[2]), float(ptmap_max[2])
    raise KeyError(
        f"no ptmap bounds for depth key {depth_key!r} and no global ptmap_min/ptmap_max fallback"
    )


def z_bounds_for_cam(
    cam_name: str,
    bounds_dict: Mapping[str, Mapping[str, list[float]]],
    *,
    ptmap_min: list[float] | None = None,
    ptmap_max: list[float] | None = None,
) -> tuple[float, float]:
    return z_bounds_for_depth_key(
        depth_key_for_cam(cam_name),
        bounds_dict,
        ptmap_min=ptmap_min,
        ptmap_max=ptmap_max,
    )


def mask_depth_m_by_z_bounds(depth_m: np.ndarray, z_min: float, z_max: float) -> np.ndarray:
    """Invalidate (zero) depths outside ``[z_min, z_max]``; in-range values are never changed."""
    out = depth_m.astype(np.float32, copy=True)
    out[~(out > 0) | (out < z_min) | (out > z_max)] = 0.0
    return out


def mask_depth_m_for_cam(
    depth_m: np.ndarray,
    cam_name: str,
    bounds_dict: Mapping[str, Mapping[str, list[float]]],
    *,
    ptmap_min: list[float] | None = None,
    ptmap_max: list[float] | None = None,
) -> np.ndarray:
    z_min, z_max = z_bounds_for_cam(
        cam_name,
        bounds_dict,
        ptmap_min=ptmap_min,
        ptmap_max=ptmap_max,
    )
    return mask_depth_m_by_z_bounds(depth_m, z_min, z_max)
