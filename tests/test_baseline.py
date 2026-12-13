"""Small end-to-end regression tests without access to competition labels."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import baseline as b
from run_baseline import check_file, save_answers


class BaselineTest(unittest.TestCase):
    def setUp(self):
        self.items = b.make_catalog(
            pd.DataFrame(
                {
                    b.ITEM: [-9, -4, 0, 3, 4, 5, 6, 7],
                    "microcat_id": [1, 1, 1, 1, 2, 1, 1, 1],
                    "region_id": [1, 1, 1, 1, 1, 2, None, 1],
                }
            )
        )
        self.events = b.attach_group(
            pd.DataFrame(
                [
                    (1, -9, -5, b.VIEW),
                    (1, -4, -10, b.VIEW),
                    (1, 3, -15, b.FAV),
                    (1, 0, -30, b.VIEW),
                    (2, -9, -7, b.VIEW),
                    (2, 0, -8, b.VIEW),
                    (3, 5, -b.DAY, b.VIEW),
                    (3, 4, -b.DAY, b.VIEW),
                ],
                columns=[b.USER, b.ITEM, b.EVENT_TIME, "kind"],
            ),
            self.items,
        )
        self.q = b.make_queries(self.events, 0).assign(request_id=["a", "b"])
        self.blocked = pd.DataFrame({b.USER: [1], b.ITEM: [3]})

    def test_filters_fallback_and_determinism(self):
        model = b.fit(self.events, self.items, self.q, self.blocked, 0)
        for mode in b.MODES:
            candidate_ids = model.recommend(0, 1, -9, 0, mode, 10)
            self.assertCountEqual(candidate_ids, [-4, 0, 7])
            self.assertEqual(
                candidate_ids, model.recommend(0, 1, -9, 0, mode, 100)[:10]
            )
        self.assertEqual(model.neighbors[-9][0], 0)
        self.assertEqual(model.recommend(0, 1, -9, 0, "personal_i2i", 1), [-4])

    def test_contact_window_and_item_eligibility(self):
        contacts = pd.DataFrame(
            [
                (1, 3, -20 * b.DAY),
                (1, 3, 1),
                (1, -9, 2),
                (1, -4, 0),
                (1, 0, b.DAY - 1),
                (1, 7, b.DAY),
                (1, 5, 1),
                (1, 4, 1),
                (1, 6, 1),
                (1, 123, 1),
            ],
            columns=[b.USER, b.ITEM, b.EVENT_TIME],
        )
        before, future = b.split_contacts(contacts, 0)
        self.assertEqual(before[b.ITEM].tolist(), [3])
        self.assertEqual(b.targets(self.q, future, self.items), {0: {-4, 0}})

    def test_cutoff_and_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.parquet"
            df = pd.DataFrame(
                [
                    (1, -9, "view", -b.DAY - 6 * b.HOUR, 1, 3),
                    (1, -9, "view", -b.DAY - 1, 1, 1),
                    (1, 0, "view", -b.DAY - 1, 1, 1),
                    (1, 4, "first_text_message", -15 * b.DAY, 1, 1),
                    (1, -9, "view", -b.DAY, 2, 2),
                    (1, 9, "first_text_message", -b.DAY + 1, 2, 2),
                ],
                columns=[b.USER, b.ITEM, "event_type", b.EVENT_TIME, *b.GROUP],
            )
            df.to_parquet(path, index=False)
            past, contacts = b.load_history(path, -b.DAY)
            items = b.make_catalog(b.historical_catalog(past))
            self.assertEqual(items.loc[-9, "region_id"], 1)
            self.assertNotIn(9, items.index)
            q = b.make_queries(b.attach_group(past, items), -b.DAY)
            self.assertEqual(q[b.ANCHOR].tolist(), [-9])
            self.assertEqual(
                b.split_contacts(contacts, -b.DAY)[0][b.ITEM].tolist(), [4]
            )
        with self.assertRaises(ValueError):
            b.fit(self.events, self.items, self.q, self.blocked, -b.HOUR)

    def test_metrics(self):
        value, recall = b.metrics([1, 2, 3], {2, 3, 4})
        self.assertAlmostEqual(
            value, (1 / np.log2(3) + 0.5) / (1 + 1 / np.log2(3) + 0.5)
        )
        self.assertAlmostEqual(recall, 2 / 3)
        self.assertEqual(b.metrics(list(range(101)), {10, 100}), (0, 0.5))
        self.assertEqual(b.metrics([], {9}), (0, 0))

    def test_neighbors_count_buyers_and_respect_time(self):
        # Repeated visits by one buyer must not outweigh two distinct buyers.
        rows = [(1, -9 if idx % 2 else -4, -idx, b.VIEW) for idx in range(1, 11)]
        rows += [
            (u, item, time, b.VIEW)
            for u in (2, 3)
            for item, time in [(-9, -2), (0, -1)]
        ]
        rows += [
            (4, -9, -b.HOUR, b.VIEW),
            (4, 3, -1, b.VIEW),
            (5, -9, -3, b.VIEW),
            (5, 5, -2, b.VIEW),
            (6, -9, -4 * b.DAY, b.VIEW),
            (6, 7, -4 * b.DAY + 1, b.VIEW),
        ]
        events = b.attach_group(
            pd.DataFrame(rows, columns=[b.USER, b.ITEM, b.EVENT_TIME, "kind"]),
            self.items,
        )
        self.assertEqual(b.covisitation(events, [-9], 0), {-9: [0, -4]})

    def test_user_pairs_count_only_favorites_and_ignore_messages(self):
        events = pd.DataFrame(
            [
                (1, -4, -5, b.VIEW),
                (1, -4, -4, b.FAV),
                (1, -4, -3, b.VIEW),
                (1, -4, -2, b.FAV),
                (1, -4, -1, b.TEXT),
            ],
            columns=[b.USER, b.ITEM, b.EVENT_TIME, "kind"],
        )
        pairs = b.user_pairs(b.attach_group(events, self.items), self.q, 0)
        self.assertEqual(pairs.interactions.tolist(), [4])
        self.assertEqual(pairs.favorites.tolist(), [2])

    def test_quota_counts_only_eligible_items(self):
        sources = [([-9, -4, -4, 3, 0, 7], 2), ([0, 7, 8], 4)]
        blocked = {3}
        self.assertEqual(b.merge_candidates(sources, blocked, -9, 3), [-4, 0, 7])
        self.assertEqual(blocked, {3})

    def test_main_only_preserves_extra_and_validates_before_replace(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            extra = out / "answer_extra.csv"
            extra.write_bytes(b"untouched")
            q = self.q.iloc[:1]
            result = save_answers(
                q, ["0 -4 7"], self.items, self.blocked, out, main_only=True
            )
            self.assertEqual(list(result), ["answer.csv"])
            with self.assertRaises(ValueError):
                save_answers(
                    q, ["0 -4 3"], self.items, self.blocked, out, main_only=True
                )
            self.assertEqual(
                (out / "answer.csv").read_text(), "request_id,item_ids\na,0 -4 7\n"
            )
            self.assertEqual(extra.read_bytes(), b"untouched")

    def test_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            q = self.q.iloc[:1]
            for line in [
                "-9 0 7",
                "3 -4 7",
                "-4 -4 7",
                "-4 0 5",
                "-4 0 4",
                "7 0",
                "",
                "-4 0 6",
            ]:
                path.write_text(f"request_id,item_ids\na,{line}\n")
                with self.assertRaises(ValueError, msg=line):
                    check_file(path, q, self.items, self.blocked)
            path.write_text("request_id,item_ids\na,-4 0 7\n")
            self.assertEqual(check_file(path, q, self.items, self.blocked)["short"], 1)
