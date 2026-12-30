"""Check count conservation and zero categories for a sparsity validation draw."""

import unittest

import numpy as np

from simulation_environment.count_validation import BinStatistics, sample_representations


class CountValidationTests(unittest.TestCase):
    def test_zero_categories_are_disjoint(self):
        stats = BinStatistics()
        stats.add(np.array([0., 0., 2., 4.]), np.array([0, 0, 0, 5]),
                  np.array([False, True, True, True]))
        row = stats.row()
        self.assertEqual(row["structural_zero_bins"], 1)
        self.assertEqual(row["phantom_support_zero_bins"], 1)
        self.assertEqual(row["poisson_zero_bins"], 1)
        self.assertEqual(row["occupied_bin_fraction"], 0.25)
        self.assertAlmostEqual(row["expected_relative_l2_noise"], np.sqrt(6. / 20.))

    def test_pooling_and_axial_sum_conserve_partial_edge_blocks(self):
        projection = np.zeros((9, 7, 3), dtype=np.float32)
        projection[1:8, 1:6] = np.arange(1, 4)
        valid = np.ones(projection.shape[:2], dtype=bool)
        valid[:, 0] = False
        stats, _, observed, plane_counts, *_ = sample_representations(
            projection, valid, (0, 2), 3., 591, 4, slice(1, 6)
        )
        original = stats["original_vrp"]
        self.assertEqual(original.observed, stats["pooled_4x4_vrp"].observed)
        self.assertEqual(original.observed, stats["axially_summed"].observed)
        self.assertEqual(original.observed, int(plane_counts.sum()))
        self.assertEqual(stats["pooled_4x4_vrp"].bins, 3 * 2 * 3)
        self.assertEqual(int(observed["pooled_oblique"].sum()), int(plane_counts[2]))


if __name__ == "__main__":
    unittest.main()
