"""LambdaRank training and query-level metrics. The target never enters the features."""

from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

import baseline as b

NON_FEATURE_COLUMNS = ["qid", b.ITEM, "label"]


def fit_model(frames, rounds):
    """Separate query blocks per fold, even if integer query IDs coincide."""
    data, groups, labels = [], [], []
    for rows in frames:
        if not rows.qid.is_monotonic_increasing:
            raise ValueError("Строки одного запроса должны быть рядом")
        # All-zero groups provide no ranking gradients. They still count in evaluation.
        query_has_hit = rows.groupby("qid", sort=False).label.transform("max").eq(1)
        subset = rows.loc[query_has_hit]
        groups.extend(subset.groupby("qid", sort=False).size().tolist())
        data.append(subset.drop(columns=NON_FEATURE_COLUMNS))
        labels.append(subset.label.to_numpy())
    if not groups:
        raise ValueError("Нет положительных пар в обучении")
    train = lgb.Dataset(
        pd.concat(data, ignore_index=True), label=np.concatenate(labels), group=groups
    )
    params = {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [10],
        "lambdarank_truncation_level": 13,
        "learning_rate": 0.07,
        "num_leaves": 15,
        "min_data_in_leaf": 100,
        "lambda_l2": 3.0,
        "max_bin": 63,
        "num_threads": 4,
        "seed": 42,
        "deterministic": True,
        "force_col_wise": True,
        "verbosity": -1,
    }
    return lgb.train(params, train, num_boost_round=rounds)


def top_ten(rows, model=None, rounds=None):
    """Preserve input indices so each ranked item still points to its candidate row."""
    if model is None:
        return rows.loc[rows.candidate_rank <= 10, ["qid", b.ITEM]]
    features = rows[model.feature_name()].to_numpy(dtype=np.float32, copy=False)
    scores = model.predict(features, num_iteration=rounds, num_threads=4)
    # Within each query, break score ties by the original candidate order.
    order = np.lexsort((rows.candidate_rank.to_numpy(), -scores, rows.qid.to_numpy()))
    ranked = rows[["qid", b.ITEM]].take(order)
    return ranked.groupby("qid", sort=False).head(10)


def evaluate_ranking(rows, targets, model=None, rounds=None):
    """Measure retrieval on all candidates and NDCG on the ordered top ten."""
    # Batch indices may repeat. Make top.index a position in this table.
    rows = rows.reset_index(drop=True)
    start = monotonic()
    top = top_ten(rows, model, rounds)
    elapsed_seconds = monotonic() - start
    # Use all eligible targets, including those missed by retrieval.
    counts = targets.groupby("qid").size()
    hits = rows.groupby("qid").label.sum().reindex(counts.index, fill_value=0)
    relevance = rows.label.to_numpy()[top.index]
    discount = b.DISCOUNTS[top.groupby("qid", sort=False).cumcount().to_numpy()]
    dcg = (
        pd.Series(relevance * discount, index=top.qid.to_numpy()).groupby(level=0).sum()
    )
    ideal = b.IDEAL[counts.clip(upper=10).to_numpy() - 1]
    ndcg = dcg.reindex(counts.index, fill_value=0) / ideal
    return {
        "ndcg@10": float(ndcg.mean()),
        "recall@100": float((hits / counts).mean()),
        "hit@100": float((hits > 0).mean()),
        "full@10": float((top.groupby("qid").size() == 10).sum() / len(counts)),
        "unique@10": top[b.ITEM].nunique(),
        "queries": len(counts),
        "rank_s": round(elapsed_seconds, 3),
    }


def experiment(cache, day, train_days, sources, iterations):
    # Increasing day numbers refer to older data. Label windows must end by the scoring cutoff.
    if not train_days or min(train_days) <= day:
        raise ValueError("Пересечение обучения с периодом проверки")
    targets = pd.read_parquet(cache / f"targets_{day}.parquet")
    result = []
    for source in sources:
        rows = pd.read_parquet(cache / f"{source}_{day}.parquet")
        start = monotonic()
        frames = (pd.read_parquet(cache / f"{source}_{d}.parquet") for d in train_days)
        model = fit_model(frames, max(iterations))
        training_seconds = monotonic() - start
        # Zero trees reports the original retrieval order.
        for trees in [0, *iterations]:
            metrics = evaluate_ranking(rows, targets, model if trees else None, trees)
            result.append(
                dict(
                    day=day,
                    source=source,
                    trees=trees,
                    train_s=round(training_seconds, 3) if trees else 0,
                    **metrics,
                )
            )
    return pd.DataFrame(result)
