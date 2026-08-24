import unittest

from subset_sequential_sampler import BalancedSampler


class TestBalancedSampler(unittest.TestCase):
    def test_len_before_iter_is_nonzero(self):
        supervised = list(range(5))
        unsupervised = list(range(10, 25))
        ratio = 2
        sampler = BalancedSampler(
            indices=[], supervised=supervised, unsupervised=unsupervised, ratio=ratio
        )
        expected_len = len(supervised) * (1 + ratio)
        self.assertEqual(len(sampler), expected_len)

        samples = list(sampler)
        self.assertEqual(len(samples), expected_len)

        supervised_count = sum(1 for s in samples if s in supervised)
        self.assertEqual(supervised_count, len(supervised))

        for i, s in enumerate(samples):
            if i % (1 + ratio) == 0:
                self.assertIn(s, supervised)
            else:
                self.assertIn(s, unsupervised)

    def test_len_with_ratio_zero(self):
        supervised = list(range(3))
        unsupervised = list(range(10, 20))
        sampler = BalancedSampler(
            indices=[], supervised=supervised, unsupervised=unsupervised, ratio=0
        )
        self.assertEqual(len(sampler), len(supervised))
        self.assertEqual(len(list(sampler)), len(supervised))
