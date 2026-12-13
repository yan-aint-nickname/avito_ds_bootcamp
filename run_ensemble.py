"""Compare three models over time and save the ensemble separately on improvement."""

import argparse
import hashlib
import json
from dataclasses import asdict

import pandas as pd

import baseline as b
from ensemble import (
    COMPONENTS,
    TREES,
    ensemble_order,
    ranked_indices,
    score_pool,
    train_models,
    tune,
)
from ensemble_data import CACHE, HISTORY_DAYS, KEY, OUT, build_pool, prepare
from ensemble_metrics import paired_comparison, per_query_metrics
from retrieval import build_retriever
from run_baseline import DATA, save_answers
from run_ranking import FOLD_DAYS


def save_report(name, report):
    (OUT / name).write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def compare(day, train_days, *, blend=None):
    """Tune on day 2, then apply the frozen choice on day 1."""
    if (day, blend is None) not in ((2, True), (1, False)):
        raise ValueError("Веса можно выбирать только на срезе −48 ч")
    models = train_models(train_days, score_day=day)
    pool = pd.read_parquet(CACHE / f"pool_{day}.parquet")
    history = pd.read_parquet(CACHE / f"history_{day}.parquet")
    queries = pd.read_parquet(CACHE / f"queries_{day}.parquet")
    scores = score_pool(models, pool, history, queries, -day * b.DAY)
    targets = pd.read_parquet(CACHE / f"targets_{day}.parquet")
    if blend is None:
        blend, results = tune(pool, scores, targets)
        pd.DataFrame(
            [{**asdict(choice), **metrics} for choice, metrics in results]
        ).to_csv(OUT / "weights.csv", index=False)
        save_report(
            "selection.json",
            {
                "development_day": day,
                "train_days": train_days,
                "trees": TREES,
                "history_days": HISTORY_DAYS,
                "blend": asdict(blend),
            },
        )
        print("Selected on day 2:", blend, flush=True)

    pairs = pool[KEY]
    metrics = {}
    for source in COMPONENTS:
        order = ranked_indices(pool, scores[source], source)
        metrics[source] = per_query_metrics(pairs.take(order), targets)
    order = ensemble_order(pool, scores, blend)
    metrics["ensemble"] = per_query_metrics(pairs.take(order), targets)
    summary = pd.DataFrame({name: values.mean() for name, values in metrics.items()}).T
    summary.index.name = "model"
    summary["queries"] = targets.qid.nunique()
    stage = "development" if day == 2 else "validation"
    summary.to_csv(OUT / f"{stage}.csv")
    print(stage, summary.to_string(), sep="\n", flush=True)
    return blend, paired_comparison(metrics["baseline"], metrics["ensemble"])


def publish(queries, catalog, previous_contacts, predictions, comparison):
    """Keep experimental predictions separate from the two LambdaRank submissions."""
    if not comparison["delta_ndcg@10"] > 0:
        raise ValueError("Нет прироста NDCG@10 на последнем срезе")
    details = save_answers(
        queries, predictions, catalog, previous_contacts, OUT, main_only=True
    )
    candidate = OUT / "answer.csv"
    report = details["answer.csv"]
    report["sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    save_report("test_main.json", report)
    print(f"Ensemble: {candidate}", report, flush=True)


def predict(blend, comparison):
    models = train_models(FOLD_DAYS, score_day=0)
    for name, model in models.items():
        model.save_model(str(OUT / f"{name}.txt"))
    fold = b.load_fold(DATA, 0, main_only=True)
    queries, catalog = fold.queries, fold.catalog
    previous_contacts = fold.previous_contacts
    query_ids = queries.index.to_numpy()
    retriever = build_retriever(fold, query_ids, include_hybrid=True)
    del fold
    print(f"Stepik: preparing candidates for {len(queries)} queries", flush=True)
    pool, history = build_pool(retriever, query_ids)
    del retriever
    scores = score_pool(models, pool, history, queries, 0)
    ranked = pool[KEY].take(ensemble_order(pool, scores, blend))
    top = ranked.groupby("qid", sort=False).head(10)
    predictions = [""] * len(queries)
    for qid, ids in top.groupby("qid", sort=False)[b.ITEM].agg(list).items():
        predictions[qid] = " ".join(map(str, ids))
    publish(queries, catalog, previous_contacts, predictions, comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse-pools",
        action="store_true",
        help="Использовать ранее подготовленные таблицы ансамбля",
    )
    args = parser.parse_args()
    if not args.reuse_pools:
        for day in FOLD_DAYS:
            prepare(day)
    blend, _ = compare(2, [4, 3])
    _, comparison = compare(1, [4, 3, 2], blend=blend)
    save_report("comparison.json", comparison)
    print("Paired comparison:", comparison, flush=True)
    if comparison["delta_ndcg@10"] > 0:
        predict(blend, comparison)
    else:
        print("Нет прироста на последнем срезе. answer.csv оставлен без изменений.")


if __name__ == "__main__":
    main()
