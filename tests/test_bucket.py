import unittest
import numpy as np
from spire1.async_pair import bucket_plan, bucket_tags, SMALL, SHORT, WIDE, LARGE


class BucketTests(unittest.TestCase):
    def test_no_truncation(self):
        sizes = np.array([48, 49, 64, 65, 96, 97, 128, 129, 1, 1, 1, 1])
        acts = np.array([1] * 8 + [16, 17, 41, 81])
        np.testing.assert_array_equal(bucket_tags(sizes, acts), [0, 1, 1, 2, 2, 3, 3, 4, 0, 2, 3, 4])
        with self.assertRaises(ValueError):
            bucket_tags(sizes, acts * 0)

    def test_reordering_and_denominators(self):
        rng = np.random.default_rng(113)
        for micro in (256, 384, 512):
            for n in (1, 63, 64, 128, 4096, 3840, 8192):
                for share in (0, 25, 35, 40):
                    for lim in (40, 90, 156):
                        x = rng.integers(2, lim, size=n)
                        a = rng.integers(1, 18, size=n)
                        order = rng.permutation(n)
                        groups, h, tail = bucket_plan(order, bucket_tags(x, a), micro, share)
                        cat = np.concatenate([v.ravel() for v in [*groups, h, tail]])
                        np.testing.assert_array_equal(np.sort(cat), np.arange(n))
                        self.assertLessEqual(h.size, n * share // 100)
                        for block, (ent, act), width in zip(
                            [*groups, h],
                            (SMALL, SHORT, WIDE, LARGE, SHORT),
                            (micro, micro, 128, 64, micro),
                        ):
                            self.assertEqual(block.shape[1], width)
                            self.assertTrue((x[block] <= ent).all() and (a[block] <= act).all())
                        if lim <= 90 and n % 64 == 0:
                            self.assertEqual(tail.size, 0)
                        if lim == 40 and n == 8192 and share:
                            self.assertGreater(h.size, 0)
