import unittest

from src.data.bucketing import LengthBatchSampler


class BucketingTests(unittest.TestCase):
    def test_coverage_and_resume(self):
        lengths = [3, 5, 17, 200, 900] * 100
        sampler = LengthBatchSampler(lengths, 16, 36)
        sampler.set_epoch(2)
        batches = list(sampler)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(len(lengths))))
        for batch in batches:
            length = max(lengths[i] for i in batch)
            self.assertLessEqual(len(batch), max(1, min(16, 4096 // length, 524288 // length**2)))
        resumed = LengthBatchSampler(lengths, 16, 36)
        resumed.set_epoch(2, skip=3)
        self.assertEqual(list(resumed), batches[3:])
        with self.assertRaises(ValueError):
            resumed.set_epoch(2, skip=len(batches) + 1)
