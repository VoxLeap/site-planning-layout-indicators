"""Check the published Dover extract without accessing any private files."""

import unittest

from examples.dover.check import check


class DoverTests(unittest.TestCase):
    def test_dover_classification(self):
        counts, stability = check()
        self.assertEqual(sum(counts.values()), 17)
        self.assertEqual(counts["Insufficient Evidence / Unclear"], 1)
        self.assertEqual(dict(stability), {-0.10: 13, -0.05: 13, 0: 17, 0.05: 13, 0.10: 12})
