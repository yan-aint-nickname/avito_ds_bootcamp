"""Check query-level ranking metrics against hand calculations and the baseline."""

import unittest

import numpy as np
import pandas as pd

import baseline as b
from ensemble_metrics import paired_comparison, per_query_metrics


class PerQueryMetricsTest(unittest.TestCase):
    def test_uses_ranked_order_and_full_target_population(self):
        ranked = pd.DataFrame(
            {
                "qid": [4, 7, 1, 4, 1],
                b.ITEM: [11, 8, 11, 12, 12],
                "candidate_rank": [2, 1, 2, 1, 1],
                "label": [1, 1, 0, 0, 1],
            },
            index=[0, 1, 0, 1, 2],
        )
        # Query 7 has no targets, query 3 has no candidates.
        targets = pd.DataFrame({"qid": [4, 1, 3, 4], b.ITEM: [12, 11, 4, 23]})
        discount = 1 / np.log2(3)
        expected = pd.DataFrame(
            {
                "ndcg@10": [1.0, 0.0, discount / (1 + discount)],
                "recall@100": [1.0, 0.0, 0.5],
                "hit@100": [1.0, 0.0, 1.0],
            },
            index=pd.Index([1, 3, 4], name="qid"),
        )
        pd.testing.assert_frame_equal(per_query_metrics(ranked, targets), expected)

    def test_cutoffs_match_baseline_even_with_more_than_ten_targets(self):
        ranked = pd.DataFrame({"qid": 1, b.ITEM: np.arange(1, 103)})
        relevant = {10, 11, 100, 101, *range(200, 210)}
        targets = pd.DataFrame({"qid": 1, b.ITEM: sorted(relevant)})
        scores = per_query_metrics(ranked, targets).loc[1]
        ndcg, recall = b.metrics(ranked[b.ITEM].tolist(), relevant)
        self.assertAlmostEqual(scores["ndcg@10"], ndcg)
        self.assertAlmostEqual(scores["recall@100"], recall)
        self.assertAlmostEqual(scores["recall@100"], 3 / len(relevant))
        self.assertEqual(scores["hit@100"], 1)
        beyond_limit = targets.loc[targets[b.ITEM] > 100]
        self.assertTrue(per_query_metrics(ranked, beyond_limit).eq(0).all().all())

    def test_empty_rankings_score_zero_for_every_target_query(self):
        targets = pd.DataFrame({"qid": [8, 2], b.ITEM: [10, 10]})
        result = per_query_metrics(targets.iloc[:0], targets)
        self.assertEqual(result.index.tolist(), [2, 8])
        self.assertTrue(result.eq(0).all().all())

    def test_duplicate_pairs_are_rejected_even_beyond_the_cutoff(self):
        unique = pd.DataFrame({"qid": 1, b.ITEM: np.arange(100)})
        duplicate = pd.concat([unique, unique.iloc[:1]], ignore_index=True)
        with self.assertRaises(ValueError):
            per_query_metrics(duplicate, unique)
        with self.assertRaises(ValueError):
            per_query_metrics(unique, duplicate)


class PairedComparisonTest(unittest.TestCase):
    def test_aligns_by_qid_and_is_reproducible(self):
        baseline = pd.DataFrame({"ndcg@10": [0.5, 0.0, 1.0]}, index=[1, 2, 3])
        ensemble = pd.DataFrame({"ndcg@10": [0.75, 0.5, 1.0]}, index=[3, 1, 2])
        result = paired_comparison(baseline, ensemble)
        self.assertEqual(result, paired_comparison(baseline.iloc[::-1], ensemble))
        self.assertAlmostEqual(result["delta_ndcg@10"], 0.25)
        self.assertEqual(result["queries"], 3)
        self.assertEqual((result["wins"], result["ties"], result["losses"]), (1, 1, 1))
        self.assertEqual(result["ci95_low"], -0.25)
        self.assertEqual(result["ci95_high"], 1.0)

    def test_bootstrap_resamples_the_differences_of_matched_queries(self):
        baseline = pd.DataFrame({"ndcg@10": [0.0, 0.25, 0.5, 0.75]})
        result = paired_comparison(baseline, baseline + 0.25)
        self.assertEqual(result["ci95_low"], 0.25)
        self.assertEqual(result["ci95_high"], 0.25)

    def test_requires_one_finite_score_per_query_on_both_sides(self):
        scores = pd.DataFrame({"ndcg@10": [0.0, 1.0]}, index=[1, 2])
        for other in (scores.iloc[:1], scores.iloc[[0, 0]], scores * np.nan):
            with self.assertRaises(ValueError):
                paired_comparison(scores, other)
        with self.assertRaises(ValueError):
            paired_comparison(scores.iloc[:0], scores.iloc[:0])
