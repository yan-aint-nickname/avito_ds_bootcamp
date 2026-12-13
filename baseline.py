"""Pandas i2i baseline. Time offsets are in microseconds relative to dataset collection."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

USER, ITEM, ANCHOR = "user_id", "item_id", "anchor_item_id"
EVENT_TIME, ANCHOR_VIEW_TIME = "event_time_offset_us", "anchor_view_offset_us"
GROUP = ["microcat_id", "region_id"]
HOUR = 3_600_000_000
DAY = 24 * HOUR
VIEW, FAV, TEXT = 0, 1, 2
KINDS = {"view": VIEW, "favorite": FAV, "first_text_message": TEXT}
MODES = ("popular", "i2i", "personal", "personal_i2i")


@dataclass
class FoldData:
    """Data at a single cutoff. Only historical folds have targets.

    Events cover the past week. Exclusions use every earlier contact in the
    available history. Targets contain only queries with eligible new contacts.
    """

    events: pd.DataFrame
    catalog: pd.DataFrame
    queries: pd.DataFrame
    previous_contacts: pd.DataFrame
    targets_by_query: dict[int, set[int]] | None
    cutoff_us: int


def validate_queries(queries: pd.DataFrame) -> None:
    """Check the full fold before subsetting it.

    A qid is both the index label and the NumPy row position in this fold.
    Subsets keep these labels. Only request_id identifies a submission row.
    """
    if not pd.api.types.is_integer_dtype(
        queries.index.dtype
    ) or not queries.index.equals(pd.RangeIndex(len(queries))):
        raise ValueError("Ожидается последовательный индекс запросов от 0 до N−1")
    if queries.duplicated([USER, "group"]).any():
        raise ValueError("Повтор запроса по покупателю и группе")


def load_history(path: Path, cutoff_us: int, *, with_location=False):
    """Only the recent window needs full event data. Keep contacts from all 28 days."""
    recent, contacts = [], []
    cols = [USER, ITEM, EVENT_TIME, "event_type"]
    if cutoff_us < 0:
        cols += GROUP
        if with_location:
            cols.append("location_id")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1_000_000, columns=cols):
        df = batch.to_pandas()
        if cutoff_us < 0:
            df["region_id"] = df.region_id.astype("Int32")
        codes = df.pop("event_type").map(KINDS).astype("int8")
        df["kind"] = codes
        contacts.append(df.loc[codes == TEXT, [USER, ITEM, EVENT_TIME]])
        recent.append(
            df.loc[
                (df[EVENT_TIME] >= cutoff_us - 7 * DAY) & (df[EVENT_TIME] < cutoff_us)
            ]
        )
    recent = pd.concat(recent, ignore_index=True)
    contacts = pd.concat(contacts, ignore_index=True)
    return recent, contacts


def historical_catalog(past):
    # The current catalog is deliberately unavailable to the validation fold.
    order = past[EVENT_TIME].to_numpy().argsort(kind="stable")
    latest = ~past[ITEM].take(order).duplicated(keep="last").to_numpy()
    columns = [ITEM, *GROUP]
    if "location_id" in past:
        columns.append("location_id")
    return past[columns].take(order[latest])


def make_catalog(snapshot):
    catalog = snapshot.dropna(subset=GROUP).astype("int32").set_index(ITEM)
    if not catalog.index.is_unique:
        raise ValueError("Повтор item_id в каталоге")
    catalog["group"] = catalog.groupby(GROUP, sort=False).ngroup().astype("int32")
    return catalog


def attach_group(rows, catalog, key=ITEM):
    group = rows[key].map(catalog["group"])
    keep = group.notna()
    out = rows.loc[keep].copy()
    out["group"] = group[keep].astype("int32")
    return out


def make_queries(events, cutoff_us):
    views = events.loc[
        (events.kind == VIEW)
        & (events[EVENT_TIME] >= cutoff_us - 6 * HOUR)
        & (events[EVENT_TIME] < cutoff_us),
        [USER, ITEM, EVENT_TIME, "group"],
    ]
    views = views.sort_values([EVENT_TIME, ITEM], ascending=[False, True])
    return (
        views.drop_duplicates([USER, "group"])
        .rename(columns={ITEM: ANCHOR, EVENT_TIME: ANCHOR_VIEW_TIME})
        .reset_index(drop=True)
    )


def compare_queries(given, rebuilt):
    # Different anchors are possible when the latest timestamps tie.
    check = given.merge(
        rebuilt,
        on=[USER, "group"],
        how="outer",
        validate="one_to_one",
        suffixes=("", "_rebuilt"),
        indicator=True,
    )
    return {
        "groups_missing_or_extra": int(check["_merge"].ne("both").sum()),
        "time_mismatch": int(
            check[ANCHOR_VIEW_TIME].ne(check[ANCHOR_VIEW_TIME + "_rebuilt"]).sum()
        ),
        "anchor_mismatch": int(check[ANCHOR].ne(check[ANCHOR + "_rebuilt"]).sum()),
    }


def split_contacts(contacts, cutoff_us):
    first = contacts.groupby([USER, ITEM], as_index=False, sort=False)[EVENT_TIME].min()
    before = first.loc[first[EVENT_TIME] < cutoff_us, [USER, ITEM]]
    after = first.loc[
        (first[EVENT_TIME] >= cutoff_us) & (first[EVENT_TIME] < cutoff_us + DAY),
        [USER, ITEM],
    ]
    return before, after


def targets(queries, future, catalog):
    allowed = attach_group(future, catalog)
    match = (
        queries[[USER, ANCHOR, "group"]]
        .reset_index(names="qid")
        .merge(allowed, on=[USER, "group"], how="inner")
    )
    match = match.loc[match[ITEM] != match[ANCHOR]]
    return match.groupby("qid")[ITEM].agg(set).to_dict()


def load_fold(
    data: Path, cutoff_us: int, *, with_location=True, main_only=False
) -> FoldData:
    """Reconstruct historical inputs before T or use the supplied test files at T=0."""
    past, contacts = load_history(
        data / "history.parquet", cutoff_us, with_location=with_location
    )
    if cutoff_us < 0:
        snapshot = historical_catalog(past)
    else:
        columns = [ITEM, *GROUP] + (["location_id"] if with_location else [])
        snapshot = pd.read_parquet(data / "catalog.parquet", columns=columns)
    catalog = make_catalog(snapshot)
    del snapshot
    past = past[[USER, ITEM, EVENT_TIME, "kind"]].drop_duplicates(ignore_index=True)
    events = attach_group(past, catalog)
    del past
    if cutoff_us < 0:
        previous_contacts, future = split_contacts(contacts, cutoff_us)
        queries = make_queries(events, cutoff_us)
        targets_by_query = targets(queries, future, catalog)
    else:
        previous_contacts = contacts.loc[
            contacts[EVENT_TIME] < cutoff_us, [USER, ITEM]
        ].drop_duplicates()
        filename = "requests.parquet" if main_only else "requests_extra.parquet"
        requests = pd.read_parquet(data / filename).reset_index(drop=True)
        queries = attach_group(requests, catalog, ANCHOR)
        if len(requests) != len(queries):
            raise ValueError("Не найдены опорные объявления")
        targets_by_query = None
    validate_queries(queries)
    return FoldData(
        events=events,
        catalog=catalog,
        queries=queries,
        previous_contacts=previous_contacts,
        targets_by_query=targets_by_query,
        cutoff_us=cutoff_us,
    )


def ranked_lists(pairs, key):
    # Preserve the ordering inside each group without a Python callback per group.
    if pairs.empty:
        return {}
    ordered = pairs.sort_values([key, "score", ITEM], ascending=[True, False, True])
    keys = ordered[key].to_numpy()
    ids = ordered[ITEM].to_numpy()
    offsets = np.r_[0, 1 + np.flatnonzero(keys[1:] != keys[:-1]), len(ids)]
    return {
        int(keys[start]): ids[start:stop].tolist() for start, stop in pairwise(offsets)
    }


def grouped_order(ids, groups, weights):
    order = np.lexsort((ids, -weights, groups))
    values = ids[order]
    offsets = np.r_[0, np.bincount(groups).cumsum()]
    return {
        group: values[start:stop]
        for group, (start, stop) in enumerate(pairwise(offsets))
        if stop > start
    }


def popularity_weights(events, cutoff_us):
    # Views, favorites and contacts lose half their weight every two days.
    decay = np.exp2((events[EVENT_TIME].to_numpy() - cutoff_us) / (2 * DAY))
    return np.array([1.0, 3.0, 5.0])[events.kind.to_numpy()] * decay


def popularity(events, catalog, cutoff_us):
    pos = catalog.index.get_indexer(events[ITEM])
    score = np.bincount(
        pos, popularity_weights(events, cutoff_us), minlength=len(catalog)
    )
    return grouped_order(catalog.index.to_numpy(), catalog["group"].to_numpy(), score)


def covisitation(events, anchors, cutoff_us, *, return_votes=False):
    """Up to three nearby views per direction, one vote per user per directed pair."""
    recent = events.loc[
        (events.kind == VIEW) & (events[EVENT_TIME] >= cutoff_us - 3 * DAY),
        [USER, "group", EVENT_TIME, ITEM],
    ]
    recent = recent.sort_values([USER, "group", EVENT_TIME, ITEM])
    users, groups, times, ids = (recent[c].to_numpy() for c in recent)
    is_anchor = recent[ITEM].isin(anchors).to_numpy()
    pieces = []
    for distance in (1, 2, 3):
        left = np.flatnonzero(
            (users[distance:] == users[:-distance])
            & (groups[distance:] == groups[:-distance])
            & (times[distance:] - times[:-distance] <= HOUR // 2)
            & (ids[distance:] != ids[:-distance])
        )
        right = left + distance
        for src, dst in ((left, right), (right, left)):
            keep = is_anchor[src]
            pieces.append(
                pd.DataFrame(
                    {
                        ANCHOR: ids[src[keep]],
                        ITEM: ids[dst[keep]],
                        USER: users[src[keep]],
                    }
                )
            )
    pairs = pd.concat(pieces, ignore_index=True).drop_duplicates()
    votes = pairs.groupby([ANCHOR, ITEM], sort=False).size().reset_index(name="score")
    return votes if return_votes else ranked_lists(votes, ANCHOR)


def user_pairs(events, queries, cutoff_us):
    keys = queries[[USER, "group", ANCHOR]].reset_index(names="qid")
    rows = events.loc[(events.kind != TEXT) & events[USER].isin(keys[USER])]
    rows = rows.merge(keys, on=[USER, "group"], how="inner")
    rows = rows.loc[rows[ITEM] != rows[ANCHOR]].copy()
    rows["is_favorite"] = rows.kind.eq(FAV)
    rows["score"] = np.where(rows.is_favorite, 4.0, 1.0) * np.exp2(
        (rows[EVENT_TIME] - cutoff_us) / DAY
    )
    pairs = rows.groupby(["qid", ITEM], sort=False, as_index=False).agg(
        score=("score", "sum"),
        interactions=("kind", "size"),
        favorites=("is_favorite", "sum"),
        latest=(EVENT_TIME, "max"),
        earliest=(EVENT_TIME, "min"),
    )
    # The saved model expects user_age and user_span in hours.
    pairs["age"] = (cutoff_us - pairs.latest) / HOUR
    pairs["span"] = (pairs.latest - pairs.earliest) / HOUR
    return pairs.drop(columns=["latest", "earliest"])


def exclusions(previous_contacts, queries):
    blocked = defaultdict(set)
    pairs = previous_contacts.loc[
        previous_contacts[USER].isin(queries[USER]), [USER, ITEM]
    ]
    for user, item in pairs.itertuples(index=False):
        blocked[user].add(item)
    return blocked


def merge_candidates(sources, excluded, anchor, k):
    """Quotas count only new eligible items. Preserve order within each source."""
    blocked = set(excluded)
    blocked.add(anchor)
    result = []
    for pool, limit in sources:
        stop = min(k, len(result) + limit)
        for item in pool:
            item = int(item)
            if item not in blocked:
                blocked.add(item)
                result.append(item)
                if len(result) == stop:
                    break
        if len(result) == k:
            break
    return result


@dataclass
class Recommender:
    popular: dict
    neighbors: dict
    interests: dict
    excluded: dict

    def recommend(self, qid, user, anchor, group, mode, k):
        history = (
            self.interests.get(qid, ()) if mode in ("personal", "personal_i2i") else ()
        )
        similar = (
            self.neighbors.get(anchor, ()) if mode in ("i2i", "personal_i2i") else ()
        )
        sources = [(history, k), (similar, k), (self.popular[group], k)]
        return merge_candidates(sources, self.excluded.get(user, ()), anchor, k)


def fit(events, catalog, queries, previous_contacts, cutoff_us):
    if (events[EVENT_TIME] >= cutoff_us).any():
        raise ValueError("События после отсечения")
    validate_queries(queries)
    excluded = exclusions(previous_contacts, queries)
    popular = popularity(events, catalog, cutoff_us)
    neighbors = covisitation(events, queries[ANCHOR].unique(), cutoff_us)
    interests = ranked_lists(user_pairs(events, queries, cutoff_us), "qid")
    return Recommender(popular, neighbors, interests, excluded)


DISCOUNTS = 1 / np.log2(np.arange(2, 12))
IDEAL = np.cumsum(DISCOUNTS)


def metrics(ranked, relevant):
    if not relevant:
        raise ValueError("Нет релевантных объявлений для расчёта метрик")
    dcg = sum(DISCOUNTS[j] for j, item in enumerate(ranked[:10]) if item in relevant)
    ndcg = dcg / IDEAL[min(10, len(relevant)) - 1]
    recall = len(relevant.intersection(ranked[:100])) / len(relevant)
    return ndcg, recall


def evaluate(model, queries, targets_by_query):
    if not targets_by_query:
        raise ValueError("В валидации нет запросов с целевыми сообщениями")
    results = []
    # Model is already fitted on the entire query population. Only scoring needs labels.
    rows = list(
        queries.loc[list(targets_by_query), [USER, ANCHOR, "group"]].itertuples(
            name=None
        )
    )
    for mode in MODES:
        scores = [
            metrics(
                model.recommend(qid, user, anchor, group, mode, 100),
                targets_by_query[qid],
            )
            for qid, user, anchor, group in rows
        ]
        ndcg, recall = np.mean(scores, axis=0)
        results.append({"mode": mode, "ndcg@10": ndcg, "recall@100": recall})
    return pd.DataFrame(results).sort_values("ndcg@10", ascending=False, kind="stable")
