"""JointImageAugment point-map noise (--ptmap_noise): off by default, exact K for the crop when on."""
from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from hvla.dataloader.franka_dataset import JointImageAugment

CAMS = ["front_camera", "gripper_camera"]
K = (110.0, 190.0, 112.3, 111.7)  # fx, fy, cx, cy at 224


def test_defaults_replay_the_shared_draw():
    """Without the new options, sample_cameras draws exactly what sample() draws (same RNG use)."""
    aug = JointImageAugment()
    random.seed(0)
    ref = [aug.sample() for _ in range(64)]
    tail_ref = random.random()
    random.seed(0)
    got = [aug.sample_cameras(CAMS) for _ in range(64)]
    assert random.random() == tail_ref
    for r, g in zip(ref, got):
        for cam in CAMS:
            assert g[cam]["geom"] == r
            assert g[cam]["drop_depth"] is False
            assert aug.apply_k(K, g[cam]) == K


def test_default_crop_sizes_unchanged():
    aug = JointImageAugment(min_crop_ratio=0.95)
    random.seed(1)
    sizes = {aug.sample()[2] for _ in range(2000)}
    assert min(sizes) >= int(224 * 0.95) and max(sizes) <= 223


def test_full_frame_crop_includes_224():
    aug = JointImageAugment(min_crop_ratio=0.95, rotation_degrees=0.0, full_frame_crop=True)
    random.seed(2)
    sizes = {aug.sample()[2] for _ in range(2000)}
    assert sizes == set(range(213, 225))


def test_correct_k_matches_the_crop_warp():
    """A point's pixel under the crop-corrected K equals its source pixel mapped through the crop."""
    aug = JointImageAugment(rotation_degrees=0.0, per_camera=True, correct_k=True)
    random.seed(3)
    params = aug.sample_cameras(CAMS)
    xyz = np.array([[0.1, -0.05, 0.7], [-0.2, 0.1, 0.9]])
    for cam in CAMS:
        fx, fy, cx, cy = aug.apply_k(K, params[cam])
        src = np.stack([K[0] * xyz[:, 0] / xyz[:, 2] + K[2], K[1] * xyz[:, 1] / xyz[:, 2] + K[3],
                        np.ones(len(xyz))])
        H = torch.linalg.inv(aug.obtain_warping_matrix(params[cam]["geom"]).double()).numpy()
        dst = H @ src
        np.testing.assert_allclose(fx * xyz[:, 0] / xyz[:, 2] + cx, dst[0] / dst[2], atol=1e-4)
        np.testing.assert_allclose(fy * xyz[:, 1] / xyz[:, 2] + cy, dst[1] / dst[2], atol=1e-4)


def test_k_noise_and_depth_dropout_are_per_camera():
    aug = JointImageAugment(rotation_degrees=0.0, per_camera=True, correct_k=True, k_noise=0.01,
                            depth_dropout=0.5)
    random.seed(4)
    draws = [aug.sample_cameras(CAMS) for _ in range(400)]
    for cam in CAMS:
        eps = np.array([d[cam]["k_eps"] for d in draws])
        assert np.abs(eps).max() <= 0.01 and np.abs(eps).min() > 0
        assert 0.4 < np.mean([d[cam]["drop_depth"] for d in draws]) < 0.6
    assert any(d["front_camera"]["geom"] != d["gripper_camera"]["geom"] for d in draws)


@pytest.mark.parametrize("kwargs", [dict(correct_k=True), dict(per_camera=True, correct_k=False,
                                                                rotation_degrees=0.0)])
def test_invalid_combinations_fail(kwargs):
    with pytest.raises(ValueError):
        JointImageAugment(**kwargs)
