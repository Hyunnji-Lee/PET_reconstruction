import unittest
from scripts.evaluation.metrics import empirical_crps

class CoreWeightingTests(unittest.TestCase):

    def test_crps_known_ensemble(self):
        (empirical, fair) = empirical_crps([0.0, 2.0], 1.0)
        self.assertEqual(empirical, 0.5)
        self.assertEqual(fair, 0.0)
        self.assertEqual(empirical_crps([1.0, 1.0], 3.0), (2.0, 2.0))

if __name__=='__main__':unittest.main()
