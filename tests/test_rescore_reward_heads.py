import unittest

import numpy as np

from experiments.visual_audit.rescore_reward_heads import prefix_only


class PrefixTest(unittest.TestCase):
    def test_no_online_label_leaks_into_static_baseline(self):
        archive = dict(seed=251, cutoff=0, radius=0.1,
                       ver_40_labels=np.array([1, 1, 0, 1, 1]),
                       ver_40_audited=np.array([False, False, True, True, True]),
                       ver_40_features=np.eye(5))
        result = prefix_only(archive, 40, 2, 2)
        self.assertEqual(result["ver_40_labels"].tolist(), [1, 1, 0, 1])
        self.assertEqual(len(result["ver_40_features"]), 4)
        self.assertEqual(len(archive["ver_40_labels"]), 5)
        with self.assertRaises(ValueError):
            prefix_only(archive, 40, 3, 1)
