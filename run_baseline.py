"""Run temporal validation, then predict for the provided requests."""

import json
import time
from pathlib import Path

import pandas as pd

import baseline as b

DATA = Path("public_dataset")
REPORTS = Path("reports")


def run_fold(cutoff_us, reports=REPORTS):
    reports.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()

    def log(message):
        print(
            f"[T={cutoff_us // b.DAY:+d} дн., {time.monotonic() - start:.1f} с] {message}",
            flush=True,
        )

    fold = b.load_fold(DATA, cutoff_us, with_location=False)
    queries = fold.queries
    validation = fold.targets_by_query is not None
    summary = {
        "cutoff_us": cutoff_us,
        "items": len(fold.catalog),
        "events": len(fold.events),
    }
    if not validation:
        summary.update(
            b.compare_queries(queries, b.make_queries(fold.events, cutoff_us))
        )
    summary.update(queries=len(queries), users=queries[b.USER].nunique())
    log(str(summary))
    model = b.fit(fold.events, fold.catalog, queries, fold.previous_contacts, cutoff_us)
    log("Подготовлены все источники кандидатов")
    if validation:
        targets_by_query = fold.targets_by_query
        summary.update(
            positive_queries=len(targets_by_query),
            relevant=sum(map(len, targets_by_query.values())),
        )
        scores = b.evaluate(model, queries, targets_by_query)
        scores.to_csv(reports / "metrics.csv", index=False)
        log(str(scores))
        mode = scores.iloc[0]["mode"]
    else:
        mode = pd.read_csv(reports / "metrics.csv").iloc[0]["mode"]
        summary.update(
            write_predictions(
                queries, model, mode, fold.catalog, fold.previous_contacts
            )
        )
    summary.update(mode=mode, seconds=round(time.monotonic() - start, 2))
    name = "validation" if validation else "test"
    (reports / f"{name}.json").write_text(
        json.dumps(summary, indent=2, default=int), encoding="utf-8"
    )
    log(str(summary))
    return mode


def check_file(path, queries, catalog, previous_contacts):
    """Independently check the CSV from disk, including the maximum feasible list size."""
    if path.name == "answer.csv" and path.stat().st_size > 5_000_000:
        raise ValueError("answer.csv превышает 5 МБ")
    saved = pd.read_csv(path, encoding="utf-8", keep_default_na=False, dtype=str)
    if (
        list(saved.columns) != ["request_id", "item_ids"]
        or saved.request_id.tolist() != queries.request_id.tolist()
        or not saved.request_id.is_unique
    ):
        raise ValueError("Ошибка заголовка, покрытия или порядка запросов")
    blocked = pd.MultiIndex.from_frame(previous_contacts[[b.USER, b.ITEM]])
    sizes = catalog.groupby("group").size()
    lengths = saved.item_ids.str.count(" ") + saved.item_ids.ne("").astype(int)
    if (lengths > 10).any():
        raise ValueError("Выдано больше десяти объявлений")
    for start in range(0, len(saved), 50_000):
        batch = queries.iloc[start : start + 50_000]
        ids = (
            saved.item_ids.loc[batch.index]
            .str.split()
            .explode()
            .dropna()
            .astype("int64")
        )
        if ids.empty:
            continue
        pairs = pd.DataFrame(
            {b.USER: batch.loc[ids.index, b.USER].to_numpy(), b.ITEM: ids.to_numpy()}
        )
        if (
            pd.MultiIndex.from_arrays([ids.index, ids]).has_duplicates
            or (ids.to_numpy() == batch.loc[ids.index, b.ANCHOR].to_numpy()).any()
            or (
                ids.map(catalog["group"]).to_numpy()
                != batch.loc[ids.index, "group"].to_numpy()
            ).any()
            or (blocked.get_indexer(pd.MultiIndex.from_frame(pairs)) >= 0).any()
        ):
            raise ValueError(f"Недопустимые кандидаты в блоке с позиции {start}")
    short = queries.loc[lengths < 10]
    if not short.empty:
        prior = b.attach_group(previous_contacts, catalog)
        joined = short.reset_index(names="qid").merge(prior, on=[b.USER, "group"])
        banned = joined.loc[joined[b.ANCHOR] != joined[b.ITEM]].groupby("qid").size()
        available = (
            short["group"].map(sizes) - 1 - banned.reindex(short.index, fill_value=0)
        )
        if (lengths.loc[short.index] != available).any():
            raise ValueError("Есть незаполненные позиции с доступными кандидатами")
    return {
        "rows": len(saved),
        "short": len(short),
        "empty": int((lengths == 0).sum()),
        "bytes": path.stat().st_size,
    }


def write_predictions(queries, model, mode, catalog, previous_contacts):
    cols = [b.USER, b.ANCHOR, "group"]
    strings = [
        " ".join(map(str, model.recommend(qid, user, anchor, group, mode, 10)))
        for qid, user, anchor, group in queries[cols].itertuples(name=None)
    ]
    return save_answers(
        queries, strings, catalog, previous_contacts, REPORTS / "baseline"
    )


def save_answers(
    queries,
    strings,
    catalog,
    previous_contacts,
    directory=Path("."),
    *,
    main_only=False,
):
    from tempfile import TemporaryDirectory

    directory.mkdir(exist_ok=True, parents=True)
    predictions = queries.assign(item_ids=strings)
    if main_only:
        outputs = {"answer.csv": predictions}
    else:
        test = pd.read_parquet(DATA / "requests.parquet")
        common = ["request_id", b.USER, b.ANCHOR, b.ANCHOR_VIEW_TIME]
        test = test.merge(predictions, on=common, how="left", validate="one_to_one")
        if test.item_ids.isna().any():
            raise ValueError("Основная выборка не совпадает с расширенной")
        outputs = {"answer.csv": test, "answer_extra.csv": predictions}
    results = {}
    with TemporaryDirectory(dir=directory) as folder:
        for filename, frame in outputs.items():
            path = Path(folder) / filename
            frame[["request_id", "item_ids"]].to_csv(
                path, index=False, encoding="utf-8"
            )
            results[filename] = check_file(path, frame, catalog, previous_contacts)
        for filename in results:
            (Path(folder) / filename).replace(directory / filename)
    return results


if __name__ == "__main__":
    run_fold(-2 * b.DAY, REPORTS / "earlier")
    run_fold(-b.DAY)
    run_fold(0)
