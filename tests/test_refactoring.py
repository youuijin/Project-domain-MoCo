"""Focused regressions for moved functions and the shared Poisson replay path."""

import unittest

import numpy as np

from configuration import config
from motion import KeyframedMotion, MotionKeyframe, RigidPose, motion_integration_edges, transform_endpoints
from preprocessing import group_bins
from simulation import poisson_view_blocks, scale_for_expected_counts


class RefactoringTests(unittest.TestCase):
    def test_config_override_keeps_common_defaults(self):
        original = config("scanner")
        edited = config("scanner", overrides={"inner_radius_mm": 415})
        self.assertEqual(edited, original | {"inner_radius_mm": 415})
        self.assertEqual(config("scanner"), original)

    def test_poisson_view_blocks_keep_seed_and_view_layout(self):
        projection = np.arange(90, dtype=np.float32).reshape(10, 3, 3)
        scale = scale_for_expected_counts(projection, 3000)
        seed = 873
        reference = np.random.default_rng(seed)
        sampled = []
        for views, mean, counts in poisson_view_blocks(projection, scale, seed):
            np.testing.assert_array_equal(mean, projection[views].astype(np.float64) * scale)
            np.testing.assert_array_equal(counts, reference.poisson(mean))
            sampled.append(counts)
        full = np.concatenate(sampled)
        self.assertEqual(full.shape, projection.shape)
        self.assertEqual(group_bins(full, 4).sum(), full.sum())

    def test_endpoint_transform_uses_same_rigid_pose_as_image_geometry(self):
        pose = RigidPose(translation_mm=(2, -3, 4), rotation_deg=(0, 0, 90), center_mm=(2, 0, 0))
        points = np.array([[3, 0, 0], [2, 1, 0]], dtype=np.float32)
        moved = transform_endpoints(points, pose.matrix())
        np.testing.assert_allclose(moved, [[4, -2, 4], [3, -3, 4]], atol=1e-6)
        np.testing.assert_allclose(transform_endpoints(moved, np.linalg.inv(pose.matrix())), points, atol=1e-6)

    def test_motion_integration_splits_an_acquisition_frame_at_a_hard_step(self):
        path = KeyframedMotion([
            MotionKeyframe(0),
            MotionKeyframe(.47, translation_mm=(8, 0, 0), interpolation="step"),
            MotionKeyframe(1, translation_mm=(8, 0, 0)),
        ])
        edges = motion_integration_edges(path, [0, 1], .1)
        np.testing.assert_array_equal(edges, [0, .47, 1])
        self.assertEqual(path(np.nextafter(.47, 0)).translation_mm, (0, 0, 0))
        self.assertEqual(path(.47).translation_mm, (8, 0, 0))

    def test_motion_integration_subdivides_gradual_motion_without_moving_frame_edges(self):
        path = KeyframedMotion([MotionKeyframe(0), MotionKeyframe(1, rotation_deg=(6, 0, 0))])
        edges = motion_integration_edges(path, [.13, .51, .83], .1)
        self.assertIn(.51, edges)
        self.assertLessEqual(np.diff(edges).max(), .1)
        self.assertEqual((edges[0], edges[-1]), (.13, .83))
