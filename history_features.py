"""Additional ranking signals from the buyer's entire history in the query group."""

import numpy as np
import pandas as pd

import baseline as b


def _pair_features(history, queries, cutoff_us):
    # Contacts describe the buyer's activity in the group, but never interest
    # in a candidate. Contacted items are excluded by the candidate generator.
    actions = history.loc[
        history.kind.isin([b.VIEW, b.FAV]), ["qid", b.ITEM, b.EVENT_TIME, "kind"]
    ].reset_index(drop=True)
    times = actions[b.EVENT_TIME]
    age_us = cutoff_us - times
    anchor_gap_us = actions.qid.map(queries[b.ANCHOR_VIEW_TIME]) - times
    is_view = actions.kind.eq(b.VIEW)
    is_favorite = actions.kind.eq(b.FAV)

    # Windows are [T - 24h, T), [T - 48h, T - 24h), etc.
    actions["view"] = is_view
    actions["favorite"] = is_favorite
    actions["age_hours"] = age_us / b.HOUR
    actions["favorite_age_hours"] = actions.age_hours.where(is_favorite)
    actions["view_day"] = ((age_us - 1) // b.DAY).where(is_view)
    actions["view_24h"] = is_view & (age_us <= b.DAY)
    actions["favorite_after_anchor"] = is_favorite & (anchor_gap_us < 0)
    actions["view_gap_minutes"] = anchor_gap_us.abs().where(is_view) / (b.HOUR // 60)

    # Rank alternate views backwards from the anchor. Simultaneous views tie.
    alternate_view = (
        is_view
        & (anchor_gap_us >= 0)
        & actions[b.ITEM].ne(actions.qid.map(queries[b.ANCHOR]))
    )
    actions["position"] = (
        times.where(alternate_view)
        .groupby(actions.qid, sort=False)
        .rank(method="min", ascending=False)
    )
    # Use the baseline favorite weight and halve the contribution every 30
    # minutes away from the anchor, including favorites between the anchor and T.
    actions["anchor_interest"] = np.where(is_favorite, 4.0, 1.0) * np.exp2(
        -anchor_gap_us.abs() / (b.HOUR // 2)
    )
    pairs = actions.groupby(["qid", b.ITEM], sort=False).agg(
        hist_views=("view", "sum"),
        hist_favorites=("favorite", "sum"),
        hist_action_age_hours=("age_hours", "min"),
        hist_favorite_age_hours=("favorite_age_hours", "min"),
        hist_view_days=("view_day", "nunique"),
        hist_views_24h=("view_24h", "sum"),
        hist_favorite_after_anchor=("favorite_after_anchor", "max"),
        hist_anchor_gap_minutes=("view_gap_minutes", "min"),
        hist_view_position=("position", "min"),
        hist_anchor_interest=("anchor_interest", "sum"),
    )
    total_views = pairs.hist_views.groupby(level="qid", sort=False).transform("sum")
    pairs["hist_view_share"] = pairs.hist_views / total_views.clip(lower=1)
    return pairs


def _group_features(history, queries, pairs, query_ids):
    # Include the anchor and contacted items even when the candidate list is short.
    groups = (
        pairs.groupby(level="qid", sort=False)
        .agg(
            hist_group_views=("hist_views", "sum"),
            hist_group_items=("hist_views", "size"),
            hist_group_views_24h=("hist_views_24h", "sum"),
            hist_group_favorites=("hist_favorites", "sum"),
        )
        .reindex(query_ids)
    )
    contacts = history.loc[history.kind.eq(b.TEXT), ["qid", b.ITEM]]
    contact_counts = contacts.groupby("qid", sort=False)[b.ITEM].nunique()
    groups["hist_group_contacts"] = contact_counts.reindex(query_ids)
    anchors = pd.MultiIndex.from_arrays([query_ids, queries.loc[query_ids, b.ANCHOR]])
    groups["hist_anchor_views"] = pairs.hist_views.reindex(anchors).to_numpy()
    return groups


def _append_features(result, source, keys):
    # Index once per table and gather one float32 column at a time. Unknown
    # pairs map to the appended default through get_indexer's -1 sentinel.
    positions = source.index.get_indexer(keys)
    for name, values in source.items():
        default = -1 if name.endswith(("_hours", "_minutes")) else 0
        values = values.to_numpy(dtype="float32", na_value=default)
        result[name] = np.append(values, np.float32(default))[positions]


def add_history_features(
    rows: pd.DataFrame,
    history: pd.DataFrame,
    queries: pd.DataFrame,
    cutoff_us: int,
) -> pd.DataFrame:
    """Append pair and group signals without reordering candidate rows.

    History contains deduplicated events in each query's eligible catalog
    group, including the anchor and items contacted before T. Missing durations
    use -1. Missing counts, ratios, interest scores and sequence ranks use 0.
    """
    if (history[b.EVENT_TIME] >= cutoff_us).any() or (
        queries[b.ANCHOR_VIEW_TIME] >= cutoff_us
    ).any():
        raise ValueError("История и опорные просмотры должны быть строго раньше T")

    query_ids = pd.Index(rows.qid.unique(), name="qid")
    pairs = _pair_features(history, queries, cutoff_us)
    groups = _group_features(history, queries, pairs, query_ids)
    result = rows.copy(deep=False)
    _append_features(result, pairs, pd.MultiIndex.from_arrays([rows.qid, rows[b.ITEM]]))
    _append_features(result, groups, rows.qid)
    return result
