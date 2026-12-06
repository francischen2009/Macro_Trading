import unittest

from nfp_prediction import (
    economists_consensus,
    expected_cumulative_revision,
    expected_first_revision,
    forecast_nfp,
)


class NFPPredictionTests(unittest.TestCase):
    def test_complete_report(self):
        report = forecast_nfp(
            predicted_initial_nfp=180,
            consensus=[175, 180, 185],
            contributing_factors={"hiring": 25, "strikes": -18},
            standard_error=20,
        )

        self.assertEqual(report.economists_consensus, 180)
        self.assertEqual(report.predicted_nfp_surprise, 0)
        self.assertLess(report.confidence_interval[0], 180)
        self.assertGreater(report.confidence_interval[1], 180)
        self.assertEqual(report.positive_factors[0].name, "hiring")
        self.assertEqual(report.negative_factors[0].name, "strikes")

    def test_historical_revisions(self):
        data = [
            {"initial_nfp": 100, "first_revision_nfp": 108, "final_nfp": 112},
            {"initial_nfp": 120, "first_revision_nfp": 124, "final_nfp": 128},
        ]
        self.assertEqual(expected_first_revision(data), 6)
        self.assertEqual(expected_cumulative_revision(data), 10)

    def test_consensus_requires_source(self):
        with self.assertRaises(ValueError):
            economists_consensus(None)


if __name__ == "__main__":
    unittest.main()
