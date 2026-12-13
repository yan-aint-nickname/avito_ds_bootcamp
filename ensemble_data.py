"""Common candidate pool for the two original rankers and a third, history-aware one."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import baseline as b
from retrieval import CANDIDATE_LIMIT, LOCATION, build_retriever
from run_baseline import DATA

OUT = Path("reports/ensemble")
CACHE = OUT / "cache"
HISTORY_DAYS = 24  # The earliest cutoff has 24 days of observable history.
KEY = ["qid", b.ITEM]
MISSING_RANK = CANDIDATE_LIMIT + 1


def buyer_history(path, retriever, query_ids):
    """Read only selected buyers and keep the original fold's catalog and groups."""
    keys = retriever.queries.loc[query_ids, [b.USER, "group"]].reset_index(names="qid")
    users = keys[b.USER].unique()
    cutoff_us = retriever.cutoff_us
    columns = [b.USER, b.ITEM, b.EVENT_TIME, "event_type"]
    parts = []
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1_000_000, columns=columns
    ):
        events = batch.to_pandas()
        in_window = events[b.EVENT_TIME].between(
            cutoff_us - HISTORY_DAYS * b.DAY, cutoff_us, inclusive="left"
        )
        parts.append(events.loc[in_window & events[b.USER].isin(users)])

    history = pd.concat(parts, ignore_index=True).drop_duplicates()
    history["kind"] = history.pop("event_type").map(b.KINDS).astype("int8")
    history = b.attach_group(history, retriever.catalog)
    history = history.merge(keys, on=[b.USER, "group"], validate="many_to_one")
    return history[["qid", b.ITEM, b.EVENT_TIME, "kind"]]


def history_candidates(history, retriever):
    """Rank previously viewed and saved items by interest with a seven-day half-life."""
    pairs = history.loc[history.kind != b.TEXT].copy()
    pairs["score"] = np.where(pairs.kind == b.FAV, 4.0, 1.0) * np.exp2(
        (pairs[b.EVENT_TIME] - retriever.cutoff_us) / (7 * b.DAY)
    )
    scores = pairs.groupby(KEY, as_index=False, sort=False).score.sum()
    ranked = b.ranked_lists(scores, "qid")
    candidates = []
    for qid, item_ids in ranked.items():
        query = retriever.queries.loc[qid]
        allowed = b.merge_candidates(
            [(item_ids, CANDIDATE_LIMIT)],
            retriever.excluded.get(query[b.USER], ()),
            query[b.ANCHOR],
            CANDIDATE_LIMIT,
        )
        candidates.extend((qid, item, rank) for rank, item in enumerate(allowed, 1))
    return pd.DataFrame(candidates, columns=[*KEY, "history_rank"]).astype(
        {"qid": "int64", b.ITEM: "int32", "history_rank": "float32"}
    )


def candidate_pool(retriever, query_ids, history):
    """Keep native ranks for each source. Recompute common features once on the union."""
    ranks = []
    for source, name in (("baseline", "candidate_rank"), ("hybrid", "hybrid_rank")):
        batches = (
            rows[[*KEY, "candidate_rank"]]
            for rows in retriever.batches(query_ids, source)
        )
        source_ranks = pd.concat(batches, ignore_index=True).rename(
            columns={"candidate_rank": name}
        )
        ranks.append(source_ranks.set_index(KEY))
    ranks.append(history_candidates(history, retriever).set_index(KEY))
    pool = pd.concat(ranks, axis=1).fillna(MISSING_RANK).sort_index().reset_index()
    rows = retriever.features(
        pool.qid.to_numpy(),
        pool[b.ITEM].to_numpy(dtype="int32"),
        pool.candidate_rank.to_numpy(),
    )
    rows["hybrid_rank"] = pool.hybrid_rank
    rows["history_rank"] = pool.history_rank
    return rows


def location_interest(rows, history, catalog):
    """Fraction of distinct items the buyer explored in the candidate's locality."""
    interactions = history.loc[history.kind != b.TEXT, KEY].drop_duplicates()
    interactions[LOCATION] = interactions[b.ITEM].map(catalog[LOCATION])
    counts = interactions.groupby(["qid", LOCATION]).size()
    shares = counts / counts.groupby(level="qid").transform("sum")
    lookup = pd.MultiIndex.from_arrays([rows.qid, rows[b.ITEM].map(catalog[LOCATION])])
    return shares.reindex(lookup, fill_value=0).to_numpy(dtype="float32")


def build_pool(retriever, query_ids):
    history = buyer_history(DATA / "history.parquet", retriever, query_ids)
    rows = candidate_pool(retriever, query_ids, history)
    rows["location_interest"] = location_interest(rows, history, retriever.catalog)
    return rows, history


def prepare(day):
    """Reconstruct a historical fold, keeping labels separate from the features."""
    if day not in (4, 3, 2, 1):
        raise ValueError("Для разметки доступны срезы за 1–4 дня до теста")
    CACHE.mkdir(parents=True, exist_ok=True)
    fold = b.load_fold(DATA, -day * b.DAY)
    targets = (
        pd.Series(fold.targets_by_query)
        .explode()
        .rename(b.ITEM)
        .rename_axis("qid")
        .reset_index()
    )
    targets[b.ITEM] = targets[b.ITEM].astype("int32")
    query_ids = np.array(sorted(fold.targets_by_query))
    print(f"T=-{day}d, queries with targets: {len(query_ids)}", flush=True)
    retriever = build_retriever(fold, query_ids, include_hybrid=True)
    del fold
    rows, history = build_pool(retriever, query_ids)
    retriever.queries.to_parquet(CACHE / f"queries_{day}.parquet")
    history.to_parquet(CACHE / f"history_{day}.parquet", index=False)
    targets.to_parquet(CACHE / f"targets_{day}.parquet", index=False)
    rows.to_parquet(CACHE / f"pool_{day}.parquet", index=False)
    print(f"T=-{day}d, pool: {len(rows)}, interactions: {len(history)}", flush=True)
