"""Tests for per-camera ptmap Z depth invalidation."""

from __future__ import annotations

import unittest

import numpy as np

from hvla.training.trainer_utils.ptmap_depth_bounds import (
    DEFAULT_FRANKA_PER_CAMERA_PTMAP_BOUNDS,
    mask_depth_m_by_z_bounds,
    mask_depth_m_for_cam,
    z_bounds_for_cam,
)


class PtmapDepthBoundsTest(unittest.TestCase):
    def test_front_gripper_z_bounds_differ(self):
        fz = z_bounds_for_cam("front_camera", DEFAULT_FRANKA_PER_CAMERA_PTMAP_BOUNDS)
        gz = z_bounds_for_cam("gripper_camera", DEFAULT_FRANKA_PER_CAMERA_PTMAP_BOUNDS)
        self.assertEqual(fz, (0.4, 1.0))
        self.assertEqual(gz, (0.1, 0.8))

    def test_invalidate_not_clamp(self):
        out = mask_depth_m_by_z_bounds(
            np.array([0.35, 0.5, 1.5], dtype=np.float32),
            z_min=0.4,
            z_max=1.0,
        )
        np.testing.assert_allclose(out, [0.0, 0.5, 0.0])

    def test_per_cam_mask(self):
        front = mask_depth_m_for_cam(
            np.array([[1.5, 0.5]], dtype=np.float32),
            "front_camera",
            DEFAULT_FRANKA_PER_CAMERA_PTMAP_BOUNDS,
        )
        np.testing.assert_allclose(front, [[0.0, 0.5]])


if __name__ == "__main__":
    unittest.main()
