"""Exercise the training and prediction stages on small, isolated files."""

import io
import json
import tempfile
import unittest
from contextlib import chdir, redirect_stdout
from pathlib import Path

import pandas as pd

import baseline as b
import run_ranking as pipeline


class PipelineTest(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(chdir(folder))
        self.enterContext(redirect_stdout(io.StringIO()))
        pipeline.CACHE.mkdir(parents=True)

    def test_only_experiments_choose_config_from_metrics(self):
        # Hybrid ranks the sole target first. No model can improve on that order.
        targets = pd.DataFrame({"qid": [0], b.ITEM: [2]})
        for day in pipeline.FOLD_DAYS:
            targets.to_parquet(pipeline.CACHE / f"targets_{day}.parquet")
            for source, candidates in [("baseline", [1, 2]), ("hybrid", [2, 1])]:
                rows = pd.DataFrame(
                    {"qid": [0, 0], b.ITEM: candidates, "candidate_rank": [1, 2]}
                )
                rows["label"] = rows[b.ITEM].eq(2).astype("int8")
                rows.to_parquet(pipeline.CACHE / f"{source}_{day}.parquet")
            pipeline.save_json(f"fold_{day}.json", {"hybrid_s": 0})

        selection = pipeline.OUT / "selection.json"
        pipeline.train()
        self.assertEqual(
            json.loads(selection.read_text()), {"source": "baseline", "trees": 60}
        )
        pipeline.train(experiments=True)
        self.assertEqual(
            json.loads(selection.read_text()), {"source": "hybrid", "trees": 0}
        )

    def test_near_ties_prefer_fewer_trees_then_higher_recall(self):
        development = pd.DataFrame(
            [
                ("baseline", 60, 0.2100, 0.45),
                ("baseline", 20, 0.2099, 0.43),
                ("hybrid", 20, 0.2096, 0.44),
                ("hybrid", 0, 0.2094, 0.44),
            ],
            columns=["source", "trees", "ndcg@10", "recall@100"],
        )
        self.assertEqual(
            pipeline.choose_best_config(development), {"source": "hybrid", "trees": 20}
        )

    def test_diagnostics_preserve_empty_and_short_predictions(self):
        data = pipeline.DATA
        data.mkdir()
        catalog = pd.DataFrame(
            {
                b.ITEM: [1, 2, 3],
                "microcat_id": [1, 2, 2],
                "region_id": [1, 1, 1],
                "location_id": [1, 1, 1],
            }
        )
        catalog.to_parquet(data / "catalog.parquet")
        requests = pd.DataFrame(
            {
                "request_id": ["empty", "short"],
                b.USER: [7, 8],
                b.ANCHOR: [1, 2],
                b.ANCHOR_VIEW_TIME: [-2, -1],
            }
        )
        requests.to_parquet(data / "requests_extra.parquet")
        requests.iloc[1:].to_parquet(data / "requests.parquet", index=False)
        history = requests.rename(
            columns={b.ANCHOR: b.ITEM, b.ANCHOR_VIEW_TIME: b.EVENT_TIME}
        )
        history.assign(event_type="view").to_parquet(data / "history.parquet")

        config = {"source": "baseline", "trees": 0}
        pipeline.predict(config, model=None, diagnostics=True)
        report = json.loads((pipeline.OUT / "test.json").read_text())
        self.assertEqual(report["test"]["queries"], 1)
        self.assertEqual(report["extra"]["queries"], 2)
        self.assertEqual(report["unique_candidates"], 1)
        self.assertEqual(report["unique_top10"], 1)
        main = Path("answer.csv")
        extra = Path("answer_extra.csv")
        self.assertEqual(main.read_text(), "request_id,item_ids\nshort,3\n")
        self.assertEqual(extra.read_text(), "request_id,item_ids\nempty,\nshort,3\n")

        original = main.read_bytes(), extra.read_bytes()
        pipeline.predict(config, model=None)
        self.assertEqual((main.read_bytes(), extra.read_bytes()), original)
        self.assertNotIn(
            "unique_candidates", json.loads((pipeline.OUT / "test.json").read_text())
        )
