"""CPU checks for this branch's six-primary, ten-target frozen protocol."""
import unittest
import numpy as np
from selection_protocol import make_plan, trajectory, secondary, fps_numpy


class SelectionProtocol(unittest.TestCase):
    def positions(self):
        t = np.linspace(0, 4 * np.pi, 120)
        return np.column_stack((np.cos(t), np.sin(t), t / 10))

    def test_reproducibility_and_all_condition_exclusion(self):
        a = make_plan(self.positions(), np.arange(6), seed=2026)
        self.assertEqual(a, make_plan(self.positions(), np.arange(6), seed=2026))
        method = a['methods']['trajectory']
        inputs = method['primary'] + np.asarray(method['secondary']).ravel().tolist()
        self.assertEqual(len(set(inputs)), 18)
        self.assertEqual(len(set(a['target_indices'])), 10)
        self.assertTrue(set(a['target_indices']).isdisjoint(inputs + list(range(6))))

    def test_input_path_subset_maps_to_full_scene(self):
        rows = np.arange(30, 100)
        a = make_plan(self.positions(), np.arange(6), input_indices=rows)
        method = a['methods']['trajectory']
        inputs = method['primary'] + np.asarray(method['secondary']).ravel().tolist()
        self.assertTrue(set(inputs).issubset(rows))
        self.assertEqual(a['input_trajectory_indices'], rows.tolist())

    def test_invalid_baseline_rejected(self):
        for baseline in ([0, 0], [-1], [120], [0.5], []):
            with self.subTest(baseline=baseline), self.assertRaises(ValueError):
                make_plan(self.positions(), baseline)

    def test_fixed_counts_enforced(self):
        for kwargs in ({'count': 12}, {'target_count': 8}):
            with self.assertRaises(ValueError):
                make_plan(self.positions(), np.arange(6), **kwargs)

    def test_insufficient_targets_rejected(self):
        with self.assertRaises(ValueError):
            make_plan(self.positions()[:20], np.arange(6))

    def test_stationary_trajectory_rejected(self):
        with self.assertRaises(ValueError):
            make_plan(np.zeros((100, 3)), np.arange(6))

    def test_original_fps_initialization(self):
        xyz = np.array([[0,0,0],[1,0,0],[3,0,0],[10,0,0]], dtype=np.float32)
        self.assertEqual(fps_numpy(xyz, 2).tolist(), [0,3])

    def test_path_preserved_when_frames_excluded(self):
        xyz = np.array([[0,0,0],[0,10,0],[0,0,0],[1,0,0],[2,0,0]])
        self.assertEqual(trajectory(xyz, 3, eligible_indices=np.array([0,2,3,4])).tolist(), [0,2,4])

    def test_endpoint_supports_point_inward(self):
        xyz = np.column_stack((np.arange(100), np.zeros((100, 2))))
        p = trajectory(xyz, 6)
        s = secondary(xyz, p)
        self.assertTrue(np.all(s[0] > p[0]))
        self.assertTrue(np.all(s[-1] < p[-1]))


if __name__ == '__main__':
    unittest.main()
