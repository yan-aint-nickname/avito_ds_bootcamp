"""Time-based experiments and final predictions for the i2i task."""

import argparse
import gc
import json
import resource
import sys
from pathlib import Path
from time import monotonic

import lightgbm as lgb
import numpy as np
import pandas as pd

import baseline as b
from ranker import experiment, fit_model, top_ten
from retrieval import Retriever, build_retriever
from run_baseline import DATA, save_answers

OUT = Path("reports/ranking")
CACHE = OUT / "cache"
DEFAULT_CONFIG = {"source": "baseline", "trees": 60}
FOLD_DAYS = (4, 3, 2, 1)
NDCG_TOLERANCE = 0.0005


def peak_memory_mib():
    scale = 1024**2 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 1)


def save_json(name, values):
    (OUT / name).write_text(
        json.dumps(values, ensure_ascii=False, indent=2, default=int), encoding="utf-8"
    )


def candidate_sources(experiments):
    return ("baseline", "hybrid") if experiments else (DEFAULT_CONFIG["source"],)


def prepare(day, *, experiments=False):
    start = monotonic()
    if day < 1:
        raise ValueError("Для разметки нужны полные будущие сутки")
    fold = b.load_fold(DATA, cutoff_us=-day * b.DAY)
    targets_by_query = fold.targets_by_query
    query_ids = np.array(sorted(targets_by_query))
    print(
        f"T=-{day}d, requests={len(fold.queries)}, positive={len(query_ids)}, items={len(fold.catalog)}",
        flush=True,
    )
    retriever = build_retriever(fold, query_ids, include_hybrid=experiments)
    del fold  # Release the event history before materializing candidate rows.
    report = {
        "day": day,
        "queries": len(retriever.queries),
        "positive": len(query_ids),
        "items": len(retriever.catalog),
        "labels": sum(map(len, targets_by_query.values())),
        "build_s": round(monotonic() - start, 2),
    }
    CACHE.mkdir(parents=True, exist_ok=True)
    targets = (
        pd.Series(targets_by_query)
        .explode()
        .rename(b.ITEM)
        .rename_axis("qid")
        .reset_index()
    )
    targets[b.ITEM] = targets[b.ITEM].astype("int32")
    targets.to_parquet(CACHE / f"targets_{day}.parquet", index=False)
    target_pairs = pd.MultiIndex.from_frame(targets)
    for source in candidate_sources(experiments):
        begin = monotonic()
        rows = pd.concat(retriever.batches(query_ids, source), ignore_index=True)
        candidate_pairs = pd.MultiIndex.from_frame(rows[["qid", b.ITEM]])
        rows["label"] = candidate_pairs.isin(target_pairs).astype("int8")
        del candidate_pairs
        rows.to_parquet(CACHE / f"{source}_{day}.parquet", index=False)
        report[source + "_s"] = round(monotonic() - begin, 2)
        del rows
    report["peak_mib"] = peak_memory_mib()
    save_json(f"fold_{day}.json", report)
    print(report, flush=True)


def evaluate_development_set(*, experiments=False):
    # Model selection uses day -2 only. Keep day -1 out of hyperparameter selection.
    if experiments:
        for day in FOLD_DAYS:
            path = OUT / f"fold_{day}.json"
            if not path.exists() or "hybrid_s" not in json.loads(
                path.read_text(encoding="utf-8")
            ):
                raise ValueError(
                    "Сначала выполните run_ranking.py --stage prepare --experiments"
                )
    iterations = [20, 60] if experiments else [DEFAULT_CONFIG["trees"]]
    development = experiment(
        CACHE, 2, [4, 3], candidate_sources(experiments), iterations
    )
    development.to_csv(OUT / "development.csv", index=False)
    print(development.to_string(index=False), flush=True)
    return development


def choose_best_config(development):
    """Prefer fewer trees and then higher recall among nearly equal NDCG scores."""
    threshold = development["ndcg@10"].max() - NDCG_TOLERANCE
    contenders = development.loc[development["ndcg@10"] >= threshold]
    best = contenders.sort_values(
        ["trees", "recall@100", "ndcg@10"], ascending=[True, False, False]
    ).iloc[0]
    return {"source": best.source, "trees": int(best.trees)}


def validate(config, *, experiments=False):
    sources = candidate_sources(experiments)
    check = experiment(CACHE, 1, [4, 3, 2], sources, [max(1, config["trees"])])
    check["selected"] = (check.source == config["source"]) & (
        check.trees == config["trees"]
    )
    check.to_csv(OUT / "validation.csv", index=False)
    print(check.to_string(index=False), flush=True)


def train_final(config):
    if not config["trees"]:
        return
    frames = (
        pd.read_parquet(CACHE / f"{config['source']}_{day}.parquet")
        for day in FOLD_DAYS
    )
    model = fit_model(frames, config["trees"])
    model.save_model(str(OUT / "model.txt"))
    importance = pd.DataFrame(
        {"feature": model.feature_name(), "gain": model.feature_importance("gain")}
    )
    importance.sort_values("gain", ascending=False).to_csv(
        OUT / "importance.csv", index=False
    )


def train(*, experiments=False):
    development = evaluate_development_set(experiments=experiments)
    config = choose_best_config(development) if experiments else DEFAULT_CONFIG.copy()
    validate(config, experiments=experiments)
    train_final(config)
    save_json("selection.json", config)


def pool_sizes(catalog, queries, previous_contacts):
    prior = b.attach_group(previous_contacts, catalog)
    pairs = queries.reset_index(names="qid").merge(prior, on=[b.USER, "group"])
    blocked = pairs.loc[pairs[b.ANCHOR] != pairs[b.ITEM]].groupby("qid").size()
    return (
        queries["group"].map(catalog.groupby("group").size())
        - 1
        - blocked.reindex(queries.index, fill_value=0)
    )


def pool_summary(available):
    return {
        "eligible_pairs": int(available.sum()),
        "median": float(available.median()),
        "under_100": int((available < 100).sum()),
        "under_10": int((available < 10).sum()),
    }


def collect_retrieval_diagnostics(
    retriever: Retriever, previous_contacts, *, main_only
):
    """Summarize eligible items and empty sources before scoring candidates."""
    queries = retriever.queries
    available = pool_sizes(retriever.catalog, queries, previous_contacts)
    groups = {"test": queries}
    if not main_only:
        main = pd.read_parquet(DATA / "requests.parquet", columns=["request_id"])
        groups = {
            "test": queries.loc[queries.request_id.isin(main.request_id)],
            "extra": queries,
        }

    report = {}
    for name, part in groups.items():
        report[name] = {
            **pool_summary(available.loc[part.index]),
            "queries": len(part),
            "no_neighbors": int(
                (~part[b.ANCHOR].isin(retriever.neighbors.ranked)).sum()
            ),
            "no_other_interests": int(
                (~part.index.isin(retriever.personal.ranked)).sum()
            ),
        }
    return report


def generate_predictions(
    retriever: Retriever, model, source, *, diagnostics, started_at
):
    """Rank batches and keep a blank output row for queries without candidates."""
    catalog = retriever.catalog
    query_ids = retriever.queries.index.to_numpy()
    predictions = [""] * len(query_ids)
    scored = 0
    ranking_seconds = 0.0
    if diagnostics:
        seen = np.zeros(len(catalog), dtype=bool)
        recommended = np.zeros(len(catalog), dtype=bool)

    for number, rows in enumerate(retriever.batches(query_ids, source), 1):
        scored += len(rows)
        before = monotonic()
        top = top_ten(rows, model)
        ranking_seconds += monotonic() - before
        if diagnostics:
            seen[catalog.index.get_indexer(rows[b.ITEM])] = True
            recommended[catalog.index.get_indexer(top[b.ITEM])] = True
        for qid, item_ids in top.groupby("qid", sort=False)[b.ITEM].agg(list).items():
            predictions[qid] = " ".join(map(str, item_ids))
        if number % 25 == 0:
            elapsed_seconds = monotonic() - started_at
            print(
                f"Batch {number}, {scored} candidates, elapsed {elapsed_seconds:.1f}s",
                flush=True,
            )

    stats = {
        "scored": scored,
        "catalog_size": len(catalog),
        "rank_s": round(ranking_seconds, 2),
    }
    if diagnostics:
        stats.update(
            unique_candidates=int(seen.sum()), unique_top10=int(recommended.sum())
        )
    return predictions, stats


def predict(config, model, *, main_only=False, diagnostics=False):
    start = monotonic()
    fold = b.load_fold(DATA, cutoff_us=0, main_only=main_only)
    queries = fold.queries
    catalog = fold.catalog
    previous_contacts = fold.previous_contacts
    print(f"Test: {len(queries)} requests, {len(fold.events)} events", flush=True)
    retriever = build_retriever(
        fold, queries.index.to_numpy(), include_hybrid=config["source"] == "hybrid"
    )
    del fold  # Only the retriever needs the full event history during construction.
    gc.collect()

    report = {"test_build_s": round(monotonic() - start, 2), **config}
    if diagnostics:
        report.update(
            collect_retrieval_diagnostics(
                retriever, previous_contacts, main_only=main_only
            )
        )
    predictions, stats = generate_predictions(
        retriever, model, config["source"], diagnostics=diagnostics, started_at=start
    )
    del retriever
    report.update(stats)
    report.update(
        save_answers(
            queries, predictions, catalog, previous_contacts, main_only=main_only
        )
    )
    report.update(
        total_test_s=round(monotonic() - start, 2), peak_mib=peak_memory_mib()
    )
    save_json("test_main.json" if main_only else "test.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["all", "prepare", "train", "predict"], default="all"
    )
    parser.add_argument(
        "--experiments",
        action="store_true",
        help="Сравнить baseline и hybrid на этапе обучения",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Посчитать покрытие каталога и размеры групп",
    )
    parser.add_argument(
        "--main-only", action="store_true", help="Сформировать только ответ для Stepik"
    )
    args = parser.parse_args()
    stage = args.stage
    if stage in ("all", "prepare"):
        for day in FOLD_DAYS:
            prepare(day, experiments=args.experiments)
    if stage in ("all", "train"):
        train(experiments=args.experiments)
    if stage in ("all", "predict"):
        config = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
        model = (
            lgb.Booster(model_file=str(OUT / "model.txt")) if config["trees"] else None
        )
        predict(config, model, main_only=args.main_only, diagnostics=args.diagnostics)


if __name__ == "__main__":
    main()
