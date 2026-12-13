import hashlib
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

import baseline as b
from ensemble import Blend, ensemble_order, native_rows, reciprocal_ranks, train_models
from ensemble_data import MISSING_RANK, buyer_history, candidate_pool, location_interest
from retrieval import build_retriever
from run_ensemble import OUT, compare, publish


def make_fold(size):
    catalog = b.make_catalog(
        pd.DataFrame(
            {b.ITEM: range(size), "microcat_id": 1, "region_id": 2, "location_id": 3}
        )
    )
    events = b.attach_group(
        pd.DataFrame(
            [(7, 0, -1, b.VIEW)], columns=[b.USER, b.ITEM, b.EVENT_TIME, "kind"]
        ),
        catalog,
    )
    return b.FoldData(
        events=events,
        catalog=catalog,
        queries=b.make_queries(events, 0).assign(request_id="q"),
        previous_contacts=pd.DataFrame({b.USER: [7], b.ITEM: [2]}),
        targets_by_query=None,
        cutoff_us=0,
    )


class EnsembleTest(unittest.TestCase):
    def test_extra_candidates_use_only_eligible_past_interactions(self):
        fold = make_fold(106)
        retriever = build_retriever(fold, [0])
        events = pd.DataFrame(
            [
                (7, 0, -1, "view"),
                (7, 105, -24 * b.DAY, "favorite"),
                (7, 105, -24 * b.DAY, "favorite"),
                (7, 104, -24 * b.DAY - 1, "view"),
                (7, 103, 0, "view"),
                (7, 102, b.HOUR, "view"),
                (7, 2, -9 * b.DAY, "view"),
                (8, 101, -9 * b.DAY, "view"),
                (7, 999, -9 * b.DAY, "view"),
            ],
            columns=[b.USER, b.ITEM, b.EVENT_TIME, "event_type"],
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.parquet"
            events.to_parquet(path)
            history = buyer_history(path, retriever, [0])
        self.assertCountEqual(history[b.ITEM], [0, 2, 105])
        pool = candidate_pool(retriever, [0], history)
        self.assertEqual(len(pool), 101)
        self.assertFalse(pool[b.ITEM].isin([0, 2]).any())
        self.assertEqual(pool.loc[pool[b.ITEM].eq(105), "history_rank"].item(), 1)
        pool["location_interest"] = location_interest(pool, history, fold.catalog)
        self.assertTrue(pool.location_interest.eq(1).all())
        for source in ("baseline", "hybrid"):
            original = next(retriever.batches([0], source))
            restored = native_rows(pool, source).reset_index(drop=True)
            pd.testing.assert_frame_equal(restored, original, check_exact=True)

    def test_rank_fusion_resets_per_query_and_skips_absent_items(self):
        pool = pd.DataFrame(
            {
                "qid": [0, 0, 1],
                b.ITEM: [1, 2, 3],
                "candidate_rank": [1, MISSING_RANK, 1],
                "hybrid_rank": [2, 1, 1],
            }
        )
        scores = {
            "baseline": np.array([1.0, 4.0, 2.0]),
            "hybrid": np.array([1.0, 3.0, 0.0]),
            "history": np.array([1.0, 2.0, 0.0]),
        }
        ranks = reciprocal_ranks(pool, scores)
        np.testing.assert_allclose(ranks["baseline"], [1 / 6, 0, 1 / 6])
        np.testing.assert_allclose(ranks["hybrid"], [1 / 7, 1 / 6, 1 / 6])
        self.assertEqual(
            ensemble_order(pool, scores, Blend("rrf", 1, 1, 1)).tolist(), [0, 1, 2]
        )
        self.assertEqual(
            ensemble_order(pool, scores, Blend("score", 1, 1, 1)).tolist(), [1, 0, 2]
        )

    def test_validation_cannot_choose_weights_or_train_on_its_own_targets(self):
        with self.assertRaises(ValueError):
            compare(1, [4, 3, 2])
        with self.assertRaises(ValueError):
            train_models([4, 3, 2], score_day=2)

    def test_valid_ensemble_output_stays_separate_from_main_answers(self):
        fold = make_fold(3)
        with (
            tempfile.TemporaryDirectory() as folder,
            chdir(folder),
            redirect_stdout(StringIO()),
        ):
            main = Path("answer.csv")
            extra = Path("answer_extra.csv")
            main.write_text("request_id,item_ids\nq,42\n")
            extra.write_bytes(b"untouched")
            old = main.read_bytes()
            for delta, prediction in [(0, "1"), (-0.1, "1"), (0.1, "2")]:
                with self.assertRaises(ValueError):
                    publish(
                        fold.queries,
                        fold.catalog,
                        fold.previous_contacts,
                        [prediction],
                        {"delta_ndcg@10": delta},
                    )
                self.assertEqual(main.read_bytes(), old)
                self.assertFalse((OUT / "answer.csv").exists())
            publish(
                fold.queries,
                fold.catalog,
                fold.previous_contacts,
                ["1"],
                {"delta_ndcg@10": 0.1},
            )
            candidate = OUT / "answer.csv"
            self.assertEqual(candidate.read_text(), "request_id,item_ids\nq,1\n")
            report = json.loads((OUT / "test_main.json").read_text())
            self.assertEqual(
                report["sha256"], hashlib.sha256(candidate.read_bytes()).hexdigest()
            )
            self.assertEqual(main.read_bytes(), old)
            self.assertEqual(extra.read_bytes(), b"untouched")
