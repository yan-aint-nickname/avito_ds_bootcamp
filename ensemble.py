"""Train three LambdaRank models on preceding folds and combine their predictions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

import baseline as b
from ensemble_data import CACHE, KEY, MISSING_RANK
from ensemble_metrics import per_query_metrics
from history_features import add_history_features
from ranker import fit_model

COMPONENTS = ("baseline", "hybrid", "history")
TREES = 60
RANK_COLUMNS = {"baseline": "candidate_rank", "hybrid": "hybrid_rank"}


def native_rows(pool, source):
    """Restore each seven-day model's original candidates, feature order and ranks."""
    rank = RANK_COLUMNS[source]
    rows = pool.loc[pool[rank] < MISSING_RANK].sort_values(["qid", rank])
    return rows.assign(candidate_rank=rows[rank]).drop(
        columns=["hybrid_rank", "history_rank", "location_interest"]
    )


def training_rows(day, source):
    pool = pd.read_parquet(CACHE / f"pool_{day}.parquet")
    if source == "history":
        history = pd.read_parquet(CACHE / f"history_{day}.parquet")
        queries = pd.read_parquet(CACHE / f"queries_{day}.parquet")
        rows = add_history_features(pool, history, queries, -day * b.DAY)
    else:
        rows = native_rows(pool, source)
    targets = pd.read_parquet(CACHE / f"targets_{day}.parquet")
    pairs = pd.MultiIndex.from_frame(rows[KEY])
    rows["label"] = pairs.isin(pd.MultiIndex.from_frame(targets[KEY])).astype("int8")
    return rows


def train_models(train_days, *, score_day):
    if not train_days or min(train_days) <= score_day:
        raise ValueError("Разметка обучения пересекается с проверкой")
    models = {}
    for source in COMPONENTS:
        frames = (training_rows(day, source) for day in train_days)
        models[source] = fit_model(frames, TREES)
    return models


def score_pool(models, pool, history, queries, cutoff_us):
    """Score the same items with all models, using rank 101 outside a source's list."""
    scores = {}
    for source, model in models.items():
        if source == "history":
            features = add_history_features(pool, history, queries, cutoff_us)
        else:
            features = pool.assign(candidate_rank=pool[RANK_COLUMNS[source]])
        matrix = features[model.feature_name()].to_numpy(dtype="float32", copy=False)
        scores[source] = model.predict(matrix, num_threads=4)
    return scores


def ranked_indices(pool, scores, source=None):
    """Original model comparisons use only the source's own candidates."""
    rank = pool[RANK_COLUMNS.get(source, "candidate_rank")].to_numpy()
    order = np.lexsort((pool[b.ITEM].to_numpy(), rank, -scores, pool.qid.to_numpy()))
    if source in RANK_COLUMNS:
        order = order[rank[order] < MISSING_RANK]
    return order


def reciprocal_ranks(pool, scores):
    """For each model use 1 / (5 + position) on its own list, zero for missing items."""
    values = {}
    for source, prediction in scores.items():
        order = ranked_indices(pool, prediction, source)
        qids = pool.qid.take(order)
        positions = qids.groupby(qids, sort=False).cumcount().to_numpy() + 1
        ranks = np.zeros(len(pool))
        ranks[order] = 1 / (5 + positions)
        values[source] = ranks
    return values


@dataclass(frozen=True)
class Blend:
    method: str
    baseline: int
    hybrid: int
    history: int

    def combine(self, values):
        return (
            self.baseline * values["baseline"]
            + self.hybrid * values["hybrid"]
            + self.history * values["history"]
        ) / (self.baseline + self.hybrid + self.history)


def ensemble_order(pool, scores, blend):
    values = reciprocal_ranks(pool, scores) if blend.method == "rrf" else scores
    return ranked_indices(pool, blend.combine(values))


def tune(pool, scores, targets):
    """Compare fixed, positive weight ratios on the development day only."""
    weights = [
        (1, 1, 1),
        (2, 1, 1),
        (1, 2, 1),
        (1, 1, 2),
        (2, 1, 3),
        (1, 2, 3),
        (1, 1, 4),
        (1, 1, 8),
    ]
    results = []
    pairs = pool[KEY]
    for method, values in (("score", scores), ("rrf", reciprocal_ranks(pool, scores))):
        for ratio in weights:
            blend = Blend(method, *ratio)
            order = ranked_indices(pool, blend.combine(values))
            metrics = per_query_metrics(pairs.take(order), targets)
            results.append((blend, metrics.mean().to_dict()))
    best, _ = max(results, key=lambda entry: entry[1]["ndcg@10"])
    return best, results
