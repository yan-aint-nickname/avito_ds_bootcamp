import unittest

import numpy as np
import pandas as pd

import baseline as b
from history_features import add_history_features


class HistoryFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.cutoff = -b.DAY
        self.queries = pd.DataFrame(
            {
                b.ANCHOR: [7, 4, 8],
                b.ANCHOR_VIEW_TIME: [
                    self.cutoff - b.HOUR,
                    self.cutoff - 2 * b.HOUR,
                    self.cutoff - 3 * b.HOUR,
                ],
            },
            index=[3, 7, 9],
        )
        self.rows = pd.DataFrame(
            {
                "qid": [7, 3, 3, 9, 3],
                b.ITEM: [-9, -9, 0, -9, 11],
                "candidate_rank": np.array([1, 1, 2, 1, 3], dtype="float32"),
            },
            index=[5, 2, 2, 8, 0],
        )
        events = [
            (3, -9, 20 * b.DAY, b.VIEW),
            (3, 7, b.HOUR, b.VIEW),
            (3, 0, b.HOUR, b.VIEW),
            (3, -9, b.HOUR // 2, b.FAV),
            (3, -9, 3 * b.HOUR // 2, b.VIEW),
            (3, 7, 3 * b.HOUR, b.VIEW),
            (3, -9, b.DAY + 1, b.VIEW),
            (3, -9, b.DAY, b.VIEW),
            (3, 15, 7 * b.DAY, b.VIEW),
            (3, 15, 7 * b.DAY, b.TEXT),
            (3, 15, 6 * b.DAY, b.TEXT),
            (7, -9, 3 * b.DAY, b.FAV),
        ]
        self.history = pd.DataFrame(events, columns=["qid", b.ITEM, "age_us", "kind"])
        self.history[b.EVENT_TIME] = self.cutoff - self.history.pop("age_us")

    def test_full_history_and_anchor_sequence(self):
        enriched = add_history_features(
            self.rows, self.history, self.queries, self.cutoff
        )
        candidate = enriched.iloc[1]
        self.assertEqual(candidate.hist_views, 4)
        self.assertEqual(candidate.hist_view_days, 3)
        self.assertEqual(candidate.hist_views_24h, 2)
        self.assertEqual(candidate.hist_view_share, 0.5)
        self.assertEqual(candidate.hist_action_age_hours, 0.5)
        self.assertEqual(candidate.hist_favorites, 1)
        self.assertEqual(candidate.hist_favorite_age_hours, 0.5)
        self.assertEqual(candidate.hist_favorite_after_anchor, 1)
        self.assertEqual(candidate.hist_anchor_gap_minutes, 30)
        self.assertEqual(candidate.hist_view_position, 2)
        self.assertAlmostEqual(candidate.hist_anchor_interest, 2.5)
        self.assertEqual(candidate.hist_group_views, 8)
        self.assertEqual(candidate.hist_group_items, 4)
        self.assertEqual(candidate.hist_group_views_24h, 5)
        self.assertEqual(candidate.hist_group_favorites, 1)
        self.assertEqual(candidate.hist_group_contacts, 1)
        self.assertEqual(candidate.hist_anchor_views, 2)
        simultaneous = enriched.iloc[2]
        self.assertEqual(simultaneous.hist_anchor_gap_minutes, 0)
        self.assertEqual(simultaneous.hist_view_position, 1)
        self.assertEqual(simultaneous.hist_favorite_age_hours, -1)

    def test_missing_pairs_and_same_item_in_different_queries(self):
        enriched = add_history_features(
            self.rows, self.history, self.queries, self.cutoff
        )
        favorite_only = enriched.iloc[0]
        self.assertEqual(favorite_only.hist_views, 0)
        self.assertEqual(favorite_only.hist_favorite_age_hours, 72)
        self.assertEqual(favorite_only.hist_favorite_after_anchor, 0)
        self.assertEqual(favorite_only.hist_anchor_gap_minutes, -1)
        self.assertEqual(favorite_only.hist_view_share, 0)
        self.assertEqual(enriched.iloc[3].hist_group_items, 0)
        unseen = enriched.iloc[4]
        self.assertEqual(unseen.hist_views, 0)
        self.assertEqual(unseen.hist_action_age_hours, -1)
        self.assertEqual(unseen.hist_group_views, 8)
        self.assertEqual(unseen.hist_view_position, 0)
        self.assertTrue(np.isfinite(enriched.to_numpy()).all())

    def test_input_order_dtypes_and_no_mutations(self):
        inputs = (self.rows, self.history, self.queries)
        originals = [frame.copy() for frame in inputs]
        enriched = add_history_features(*inputs, self.cutoff)
        for frame, original in zip(inputs, originals):
            pd.testing.assert_frame_equal(frame, original)
        pd.testing.assert_frame_equal(enriched[self.rows.columns], self.rows)
        new_columns = enriched.columns[len(self.rows.columns) :]
        self.assertEqual(len(new_columns), 17)
        self.assertTrue(enriched[new_columns].dtypes.eq("float32").all())
        shuffled = add_history_features(
            self.rows, self.history.iloc[::-1], self.queries.iloc[::-1], self.cutoff
        )
        pd.testing.assert_frame_equal(enriched, shuffled)

    def test_no_history_keeps_schema_and_all_candidates(self):
        empty = self.history.iloc[:0]
        result = add_history_features(self.rows, empty, self.queries, self.cutoff)
        self.assertEqual(len(result), len(self.rows))
        self.assertTrue(result.hist_group_views.eq(0).all())
        self.assertTrue(result.hist_action_age_hours.eq(-1).all())
        self.assertTrue(np.isfinite(result.to_numpy()).all())

    def test_contacts_only_and_empty_candidates(self):
        contacts = self.history.loc[self.history.kind.eq(b.TEXT)]
        result = add_history_features(self.rows, contacts, self.queries, self.cutoff)
        self.assertEqual(result.hist_group_contacts.tolist(), [0, 1, 1, 0, 1])
        self.assertTrue(result.hist_group_items.eq(0).all())
        empty = add_history_features(
            self.rows.iloc[:0], contacts, self.queries, self.cutoff
        )
        pd.testing.assert_frame_equal(empty, result.iloc[:0])

    def test_rejects_history_or_anchor_at_cutoff(self):
        for age in (0, -1):
            self.history.loc[0, b.EVENT_TIME] = self.cutoff - age
            with self.assertRaises(ValueError):
                add_history_features(self.rows, self.history, self.queries, self.cutoff)
        self.queries.loc[3, b.ANCHOR_VIEW_TIME] = self.cutoff
        with self.assertRaises(ValueError):
            add_history_features(
                self.rows, self.history.iloc[1:], self.queries, self.cutoff
            )
