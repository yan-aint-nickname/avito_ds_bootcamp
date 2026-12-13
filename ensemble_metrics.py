"""Evaluate ordered candidate lists and compare models on the same queries."""

import numpy as np
import pandas as pd

import baseline as b

PAIR = ["qid", b.ITEM]
BOOTSTRAP_SAMPLES = 5_000
BOOTSTRAP_SEED = 42


def per_query_metrics(ranked: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """Score every query with a target, including queries with no retrieved items.

    Within a query, row order defines rank. Relevance comes solely from targets.
    """
    candidates = ranked[PAIR]
    relevant = targets[PAIR]
    if candidates.isna().any().any() or relevant.isna().any().any():
        raise ValueError("В парах запрос–объявление есть пропуски")
    if relevant.empty:
        raise ValueError("Нет запросов с релевантными объявлениями")

    # Rank before intersecting the two sets so misses still occupy their positions.
    positions = candidates.groupby("qid", sort=False).cumcount()
    matches = candidates.assign(position=positions).merge(
        relevant, on=PAIR, how="inner", validate="one_to_one"
    )
    matches = matches.loc[matches.position < 100]
    target_counts = relevant.groupby("qid", sort=True, observed=True).size()
    query_ids = target_counts.index
    # Map sparse qids to dense result rows. minlength keeps queries with zero hits.
    query_rows = query_ids.get_indexer(matches.qid)
    hits = np.bincount(query_rows, minlength=len(query_ids))
    positions = matches.position.to_numpy()
    top_ten = positions < 10
    dcg = np.bincount(
        query_rows[top_ten],
        weights=b.DISCOUNTS[positions[top_ten]],
        minlength=len(query_ids),
    )
    counts = target_counts.to_numpy()
    ideal = b.IDEAL[np.minimum(counts, 10) - 1]
    return pd.DataFrame(
        {
            "ndcg@10": dcg / ideal,
            "recall@100": hits / counts,
            "hit@100": (hits > 0).astype(float),
        },
        index=query_ids,
    )


def paired_comparison(baseline: pd.DataFrame, ensemble: pd.DataFrame) -> dict:
    """Return ensemble minus baseline NDCG@10 and its paired 95% percentile interval."""
    reference = baseline["ndcg@10"].sort_index()
    challenger = ensemble["ndcg@10"].sort_index()
    if (
        reference.empty
        or not reference.index.is_unique
        or not reference.index.equals(challenger.index)
    ):
        raise ValueError("Для сравнения нужен одинаковый непустой набор уникальных qid")
    differences = (challenger - reference).to_numpy(dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError("Для каждого запроса требуется конечное значение NDCG@10")

    # Each sampled difference represents both models on one query. Batch the
    # resamples to avoid storing a full samples-by-queries matrix.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_SAMPLES)
    batch_size = 128
    for start in range(0, BOOTSTRAP_SAMPLES, batch_size):
        batch = means[start : start + batch_size]
        samples = rng.choice(differences, size=(len(batch), len(differences)))
        batch[:] = samples.mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return {
        "queries": len(differences),
        "delta_ndcg@10": float(differences.mean()),
        "ci95_low": float(lower),
        "ci95_high": float(upper),
        "wins": int((differences > 0).sum()),
        "ties": int((differences == 0).sum()),
        "losses": int((differences < 0).sum()),
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "seed": BOOTSTRAP_SEED,
    }
