import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

import baseline as b
from ranker import evaluate_ranking, experiment, fit_model, top_ten
from retrieval import build_retriever, pair_keys
from run_ranking import pool_sizes, pool_summary


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        catalog = b.make_catalog(
            pd.DataFrame(
                {
                    b.ITEM: [-5, -2, 0, 1, 2, 3, 4, 5],
                    "microcat_id": [2, 1, 1, 1, 1, 1, 2, 1],
                    "region_id": [1, 1, 1, 1, 1, 1, 1, 2],
                    "location_id": [7, 7, 8, 7, 7, 8, 7, 7],
                }
            )
        )
        records = [
            (2, -5, -1, b.VIEW),
            (3, -2, -2, b.VIEW),
            (3, 0, -3, b.FAV),
            (3, 1, -4, b.VIEW),
            (8, 3, -b.DAY, b.VIEW),
        ]
        events = b.attach_group(
            pd.DataFrame(records, columns=[b.USER, b.ITEM, b.EVENT_TIME, "kind"]),
            catalog,
        )
        self.fold = b.FoldData(
            events=events,
            catalog=catalog,
            queries=b.make_queries(events, 0),
            previous_contacts=pd.DataFrame({b.USER: [3, 3], b.ITEM: [1, -2]}),
            targets_by_query=None,
            cutoff_us=0,
        )

    def test_rejects_queries_with_reordered_index(self):
        reordered = self.fold.queries.iloc[::-1]
        with self.assertRaisesRegex(ValueError, "индекс"):
            build_retriever(replace(self.fold, queries=reordered), [1])

    def test_rejects_float_index_even_when_labels_equal_positions(self):
        queries = self.fold.queries.set_axis([0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "индекс"):
            build_retriever(replace(self.fold, queries=queries), [0])

    def test_rejects_duplicate_user_group_before_selecting_queries(self):
        duplicate = self.fold.queries.iloc[[0, 0]].reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "покупателю и группе"):
            build_retriever(replace(self.fold, queries=duplicate), [0])

    def test_cold_start_and_filters(self):
        fold = self.fold
        retriever = build_retriever(fold, [0, 1])
        rows = pd.concat(retriever.batches([0, 1], "hybrid", batch_size=1))
        self.assertEqual(rows.loc[rows.qid == 0, b.ITEM].tolist(), [4])
        mine = rows.loc[rows.qid == 1]
        self.assertEqual(mine[b.ITEM].tolist(), [0, 2, 3])
        self.assertEqual(mine.same_location.tolist(), [0, 1, 0])
        self.assertEqual(mine.user_favorites.tolist(), [1, 0, 0])
        self.assertTrue(np.isfinite(rows.values).all())
        summary = pool_summary(
            pool_sizes(fold.catalog, fold.queries, fold.previous_contacts)
        )
        self.assertEqual(summary["eligible_pairs"], 4)
        self.assertEqual(summary["under_10"], 2)

    def test_subset_and_batching_do_not_change_features(self):
        all_queries = build_retriever(self.fold, [0, 1])
        selected = build_retriever(self.fold, [1])
        for source in ("hybrid", "baseline"):
            with self.subTest(source=source):
                rows = next(all_queries.batches([0, 1], source))
                single = next(selected.batches([1], source))
                self.assertTrue(single.qid.eq(1).all())
                pd.testing.assert_frame_equal(
                    rows.loc[rows.qid == 1].reset_index(drop=True), single
                )

    def test_baseline_candidates_match_personal_i2i(self):
        # A co-view pushes item 2 ahead of the more popular item 3.
        views = pd.DataFrame(
            [(9, -2, -2 * b.DAY, b.VIEW), (9, 2, -2 * b.DAY + 1, b.VIEW)],
            columns=[b.USER, b.ITEM, b.EVENT_TIME, "kind"],
        )
        events = pd.concat([self.fold.events, b.attach_group(views, self.fold.catalog)])
        fold = replace(self.fold, events=events)
        model = b.fit(
            events, fold.catalog, fold.queries, fold.previous_contacts, fold.cutoff_us
        )
        expected = model.recommend(1, 3, -2, 1, "personal_i2i", 100)
        self.assertEqual(expected, [0, 2, 3])
        retriever = build_retriever(fold, [1])
        rows = next(retriever.batches([1], "baseline"))
        self.assertEqual(rows[b.ITEM].tolist(), expected)

    def test_baseline_features_do_not_require_hybrid_indices(self):
        full = build_retriever(self.fold, [1])
        baseline_only = build_retriever(self.fold, [1], include_hybrid=False)
        rows = next(full.batches([1], "baseline"))
        pd.testing.assert_frame_equal(
            rows, next(baseline_only.batches([1], "baseline"))
        )
        # Keep the names and training order of all 20 features from the original model.
        expected_features = [
            "views",
            "favs",
            "contacts",
            "recent",
            "last_hours",
            "pop",
            "hot",
            "user_score",
            "user_interactions",
            "user_favorites",
            "user_age",
            "user_span",
            "co_score",
            "same_location",
            "anchor_views",
            "anchor_age",
            "co_norm",
            "conversion",
            "trend",
            "candidate_rank",
        ]
        self.assertEqual(rows.columns.tolist(), ["qid", b.ITEM, *expected_features])

    def test_test_fold_uses_entire_contact_history_and_main_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            self.fold.catalog.reset_index().drop(columns="group").to_parquet(
                data / "catalog.parquet"
            )
            records = [
                (3, -2, "view", -1),
                (3, 0, "first_text_message", -20 * b.DAY),
                (3, 0, "first_text_message", -10 * b.DAY),
                (3, 2, "first_text_message", 0),
            ]
            pd.DataFrame(
                records, columns=[b.USER, b.ITEM, "event_type", b.EVENT_TIME]
            ).to_parquet(data / "history.parquet", index=False)
            self.fold.queries.iloc[[1]].drop(columns="group").assign(
                request_id="a"
            ).to_parquet(data / "requests.parquet", index=False)
            fold = b.load_fold(data, 0, main_only=True)
            self.assertIsNone(fold.targets_by_query)
            self.assertEqual(fold.previous_contacts[b.ITEM].tolist(), [0])
            self.assertEqual(len(fold.events), 1)
            self.assertEqual(fold.queries.index.tolist(), [0])
            self.assertEqual(fold.queries.request_id.tolist(), ["a"])
            retriever = build_retriever(fold, [0], include_hybrid=False)
            self.assertCountEqual(
                next(retriever.batches([0], "baseline"))[b.ITEM], [1, 2, 3]
            )

    def test_future_cannot_change_predictors(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            original = [
                (1, 1, "view", -b.DAY - 1, 1, 1, 1),
                (1, 2, "view", -b.DAY - 2, 1, 1, 1),
            ]

            def run(extra):
                pd.DataFrame(
                    original + extra,
                    columns=[
                        b.USER,
                        b.ITEM,
                        "event_type",
                        b.EVENT_TIME,
                        *b.GROUP,
                        "location_id",
                    ],
                ).to_parquet(data / "history.parquet")
                fold = b.load_fold(data, -b.DAY)
                retriever = build_retriever(fold, [0])
                return next(retriever.batches([0], "hybrid")), fold.targets_by_query

            first, empty = run([])
            second, targets_by_query = run(
                [
                    (1, 2, "first_text_message", -b.DAY, 5, 5, 5),
                    (1, 99, "view", -1, 1, 1, 1),
                ]
            )
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(empty, {})
            self.assertEqual(targets_by_query, {0: {2}})

    def test_boundary_and_key_collisions(self):
        with self.assertRaises(ValueError):
            build_retriever(replace(self.fold, cutoff_us=-1), [0])
        ids = [-(2**31), -1, 0, 2**31 - 1]
        self.assertEqual(len(set(pair_keys(np.repeat(ids, 4), np.tile(ids, 4)))), 16)


class RankingTest(unittest.TestCase):
    def test_reranked_metrics_include_queries_without_candidates(self):
        class Scores:
            def feature_name(self):
                return ["signal"]

            def predict(self, features, **kwargs):
                return features[:, 0]

        rows = pd.DataFrame(
            {
                "qid": [1, 1, 1],
                b.ITEM: [3, 4, 5],
                "signal": [0.0, 1.0, 1.0],
                "candidate_rank": [1, 2, 3],
                "label": [1, 1, 0],
            },
            index=[0, 0, 1],
        )
        targets = pd.DataFrame(
            {"qid": [1] * 12 + [7], b.ITEM: [3, 4] + list(range(10, 20)) + [9]}
        )
        score = evaluate_ranking(rows, targets, Scores())
        ndcg, recall = b.metrics([4, 5, 3], set(targets.loc[targets.qid == 1, b.ITEM]))
        self.assertAlmostEqual(score["ndcg@10"], ndcg / 2)
        self.assertAlmostEqual(score["recall@100"], recall / 2)
        self.assertEqual(score["queries"], 2)

    def test_misses_stay_in_denominator(self):
        rows = pd.DataFrame(
            {
                "qid": [0, 0, 1],
                b.ITEM: [4, 9, 4],
                "candidate_rank": [1, 2, 1],
                "label": [0, 1, 0],
            }
        )
        targets = pd.DataFrame({"qid": [0, 0, 1], b.ITEM: [9, 10, 5]})
        metrics = evaluate_ranking(rows, targets)
        self.assertAlmostEqual(metrics["recall@100"], 0.25)
        # Query 0 hits only at rank two. Query 1 contributes zero to the mean.
        second_position = 1 / np.log2(3)
        first_query_ndcg = second_position / (1 + second_position)
        self.assertAlmostEqual(b.metrics([4, 9], {9, 10})[0], first_query_ndcg)
        self.assertAlmostEqual(metrics["ndcg@10"], first_query_ndcg / 2)

    def test_training_must_precede_evaluation(self):
        with self.assertRaises(ValueError):
            experiment(None, 2, [3, 2], [], [1])

    def test_model_keeps_groups_and_ignores_ids(self):
        rows = pd.DataFrame(
            {
                "qid": np.repeat(np.arange(250), 2),
                b.ITEM: np.tile([1, -2], 250),
                "candidate_rank": np.tile([1, 2], 250),
                "signal": np.tile([0.0, 1.0], 250),
                "label": np.tile([0, 1], 250),
            }
        )
        model = fit_model([rows, rows], 5)
        self.assertEqual(set(model.feature_name()), {"candidate_rank", "signal"})
        result = top_ten(rows.drop(columns="label"), model)
        self.assertTrue(result.groupby("qid")[b.ITEM].first().eq(-2).all())
