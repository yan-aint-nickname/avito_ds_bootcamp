"""Two-stage retrieval. All statistics are frozen at a single query cutoff."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import baseline as b
from baseline import ANCHOR, ANCHOR_VIEW_TIME, EVENT_TIME, HOUR, ITEM, USER

LOCATION = "location_id"
CANDIDATE_LIMIT = 100
QUERY_BATCH_SIZE = 5000

# The source names are also used in reports and cached file names.
# The baseline source always uses personal_i2i, regardless of run_baseline's winner.
STRATEGY_BY_SOURCE = {"baseline": "personal_i2i", "hybrid": "hybrid"}


@dataclass
class ItemSignals:
    """Feature arrays follow catalog row order. Ranked lists contain item IDs."""

    features: dict[str, np.ndarray]
    popular_by_group: dict[int, np.ndarray]
    location_keys: np.ndarray
    popular_by_location: dict[int, np.ndarray] = field(default_factory=dict)
    trending_by_group: dict[int, np.ndarray] = field(default_factory=dict)


def item_signals(events, catalog, cutoff_us, include_hybrid) -> ItemSignals:
    item_positions = catalog.index.get_indexer(events[ITEM])
    age_hours = ((cutoff_us - events[EVENT_TIME].to_numpy()) / HOUR).astype("float32")
    event_kind = events.kind.to_numpy()
    item_count = len(catalog)
    features = {}
    for label, mask in [
        ("views", event_kind == b.VIEW),
        ("favs", event_kind == b.FAV),
        ("contacts", event_kind == b.TEXT),
        ("recent", age_hours <= 6),
    ]:
        features[label] = np.bincount(
            item_positions[mask], minlength=item_count
        ).astype("float32")

    # Items with no events get an age just outside the seven-day history window.
    last_event_hours = np.full(item_count, 7 * 24 + 1, dtype="float32")
    np.minimum.at(last_event_hours, item_positions, age_hours)
    features["last_hours"] = last_event_hours

    # Keep full precision for ordering. Only the model inputs are float32.
    weights = b.popularity_weights(events, cutoff_us)
    popularity = np.bincount(item_positions, weights, minlength=item_count)
    features["pop"] = popularity.astype("float32")
    # Apply an additional eight-hour half-life to the popularity weights.
    short_term_popularity = np.bincount(
        item_positions, weights * np.exp2(-age_hours / 8), minlength=item_count
    )
    features["hot"] = short_term_popularity.astype("float32")
    del item_positions, weights, age_hours, mask

    groups = catalog["group"].to_numpy()
    item_ids = catalog.index.to_numpy()
    popular_by_group = b.grouped_order(item_ids, groups, popularity)
    if not include_hybrid:
        # All retrieved pairs are in the same group. Comparing raw location IDs
        # has the same result and avoids two additional catalog sorts at inference.
        return ItemSignals(
            features=features,
            popular_by_group=popular_by_group,
            location_keys=catalog[LOCATION].to_numpy(),
        )
    # Local fallback includes items without history. Never mix localities across groups.
    location_keys = (
        catalog.groupby(["group", LOCATION], sort=False)
        .ngroup()
        .to_numpy(dtype="int32")
    )
    active = short_term_popularity > 0
    return ItemSignals(
        features=features,
        popular_by_group=popular_by_group,
        location_keys=location_keys,
        popular_by_location=b.grouped_order(item_ids, location_keys, popularity),
        trending_by_group=b.grouped_order(
            item_ids[active], groups[active], short_term_popularity[active]
        ),
    )


def pair_keys(left, right):
    # Signed int32 IDs, including negative ones, map one-to-one to their bit patterns.
    return (np.asarray(left, dtype="int64") << 32) | (
        np.asarray(right, dtype="int64") & 0xFFFFFFFF
    )


class PairIndex:
    """Look up candidates and their signals by (query or anchor, item)."""

    def __init__(self, pairs, key):
        self.ranked = b.ranked_lists(pairs, key)
        self.index = pd.Index(pair_keys(pairs[key], pairs[ITEM]))
        self.values = {
            name: np.r_[pairs[name].to_numpy(dtype="float32"), np.float32(0)]
            for name in pairs
            if name not in (key, ITEM)
        }

    def lookup(self, left, right, prefix):
        positions = self.index.get_indexer(pair_keys(left, right))
        # Unknown entries have index -1, pointing to the appended zero.
        return {
            prefix + name: values[positions] for name, values in self.values.items()
        }


@dataclass
class Retriever:
    catalog: pd.DataFrame
    queries: pd.DataFrame
    cutoff_us: int
    signals: ItemSignals
    personal: PairIndex
    neighbors: PairIndex
    excluded: dict

    def retrieve(self, qid, user, anchor, group, location_key, strategy):
        history = self.personal.ranked.get(qid, ())
        similar = self.neighbors.ranked.get(anchor, ())
        if strategy == "personal_i2i":
            sources = [(history, CANDIDATE_LIMIT), (similar, CANDIDATE_LIMIT)]
        elif strategy == "hybrid":
            if not self.signals.popular_by_location:
                raise ValueError("Локальные списки для hybrid не построены")
            sources = [
                (history, CANDIDATE_LIMIT),
                (similar, 40),
                (self.signals.popular_by_location.get(location_key, ()), 25),
                (self.signals.trending_by_group.get(group, ()), 20),
            ]
        else:
            raise ValueError(strategy)
        sources.append((self.signals.popular_by_group[group], CANDIDATE_LIMIT))
        return b.merge_candidates(
            sources, self.excluded.get(user, ()), anchor, CANDIDATE_LIMIT
        )

    def batches(self, query_ids, source, batch_size=QUERY_BATCH_SIZE):
        """Yield one row per candidate, preserving the original query IDs."""
        if source not in STRATEGY_BY_SOURCE:
            raise ValueError(source)
        strategy = STRATEGY_BY_SOURCE[source]
        for start in range(0, len(query_ids), batch_size):
            batch_queries = self.queries.loc[
                query_ids[start : start + batch_size], [USER, ANCHOR, "group"]
            ]
            anchor_positions = self.catalog.index.get_indexer(batch_queries[ANCHOR])
            location_keys = self.signals.location_keys[anchor_positions]
            all_candidate_ids, candidate_counts = [], []
            for row, location_key in zip(
                batch_queries.itertuples(name=None), location_keys
            ):
                candidate_ids = self.retrieve(*row, location_key, strategy)
                candidate_counts.append(len(candidate_ids))
                all_candidate_ids.extend(candidate_ids)
            if not all_candidate_ids:
                continue

            # Flatten the candidate lists and restart ranks at 1 for each query.
            candidate_qids = np.repeat(batch_queries.index.to_numpy(), candidate_counts)
            query_starts = np.cumsum(candidate_counts) - candidate_counts
            ranks = (
                np.arange(len(all_candidate_ids))
                - np.repeat(query_starts, candidate_counts)
                + 1
            )
            yield self.features(
                candidate_qids, np.asarray(all_candidate_ids, dtype="int32"), ranks
            )

    def features(self, qids, candidate_ids, ranks):
        candidate_positions = self.catalog.index.get_indexer(candidate_ids)
        anchor_ids = self.queries[ANCHOR].to_numpy()[qids]
        anchor_positions = self.catalog.index.get_indexer(anchor_ids)
        item_features = self.signals.features
        features = {
            name: values[candidate_positions] for name, values in item_features.items()
        }
        features.update(self.personal.lookup(qids, candidate_ids, "user_"))
        features.update(self.neighbors.lookup(anchor_ids, candidate_ids, "co_"))
        location_keys = self.signals.location_keys
        features["same_location"] = (
            location_keys[candidate_positions] == location_keys[anchor_positions]
        )
        features["anchor_views"] = item_features["views"][anchor_positions]
        anchor_view_us = self.queries[ANCHOR_VIEW_TIME].to_numpy()[qids]
        features["anchor_age"] = (self.cutoff_us - anchor_view_us) / HOUR

        # Smooth ratios for items with few views. Conversion starts at 0.2 / 10
        # for an unseen item. "recent" counts all event types in the last six hours.
        views = features["views"]
        features["co_norm"] = features["co_score"] / np.sqrt(
            (views + 3) * (features["anchor_views"] + 3)
        )
        features["conversion"] = (features["contacts"] + 0.2) / (views + 10)
        features["trend"] = features["recent"] / (views + 5)
        features["candidate_rank"] = ranks
        frame = pd.DataFrame(features, dtype="float32")
        frame.insert(0, ITEM, candidate_ids)
        frame.insert(0, "qid", qids)
        return frame


def build_retriever(fold: b.FoldData, query_ids, *, include_hybrid=True) -> Retriever:
    """Build pair indices for selected queries using the full pre-cutoff history."""
    b.validate_queries(fold.queries)
    cutoff_us = fold.cutoff_us
    if (fold.events[EVENT_TIME] >= cutoff_us).any() or (
        fold.queries[ANCHOR_VIEW_TIME] >= cutoff_us
    ).any():
        raise ValueError("Обнаружено событие на границе T или позже")
    # Preserve positions in the complete query table when selecting a subset.
    selected = fold.queries.loc[query_ids]
    excluded = b.exclusions(fold.previous_contacts, selected)
    personal = PairIndex(b.user_pairs(fold.events, selected, cutoff_us), "qid")
    votes = b.covisitation(
        fold.events, selected[ANCHOR].unique(), cutoff_us, return_votes=True
    )
    neighbors = PairIndex(votes, ANCHOR)
    del votes
    return Retriever(
        catalog=fold.catalog,
        queries=fold.queries,
        cutoff_us=cutoff_us,
        signals=item_signals(fold.events, fold.catalog, cutoff_us, include_hybrid),
        personal=personal,
        neighbors=neighbors,
        excluded=excluded,
    )
