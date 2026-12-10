import unittest

from stats import mean, median


class TestMedian(unittest.TestCase):
    def test_odd_length(self):
        self.assertEqual(median([3, 1, 2]), 2)

    def test_even_length(self):
        self.assertEqual(median([4, 1, 3, 2]), 2.5)

    def test_empty(self):
        self.assertIsNone(median([]))


class TestMean(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(mean([1, 2, 3]), 2)

    def test_empty(self):
        self.assertIsNone(mean([]))


if __name__ == "__main__":
    unittest.main()
