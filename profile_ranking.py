"""Compare the cost of ordering a fixed set of candidates in fresh processes."""

import json
import subprocess
import sys
from time import monotonic

import pandas as pd

from ranker import fit_model, top_ten
from run_ranking import CACHE, OUT, peak_memory_mib


def measure(stage):
    config = json.loads((OUT / "selection.json").read_text())
    source = config["source"]
    columns = ["qid", "item_id", "candidate_rank"] if stage == "order" else None
    rows = pd.read_parquet(CACHE / f"{source}_1.parquet", columns=columns).drop(
        columns="label", errors="ignore"
    )
    before_mib = peak_memory_mib()
    model = None
    if stage == "model":
        # The benchmark model is trained only on days preceding the evaluated labels.
        import lightgbm as lgb

        model = lgb.Booster(model_file=str(CACHE / "benchmark_model.txt"))
    start = monotonic()
    top = top_ten(rows, model)
    return {
        "stage": stage,
        "candidates": len(rows),
        "returned": len(top),
        "seconds": round(monotonic() - start, 4),
        "peak_mib": peak_memory_mib(),
        "input_mib": round(rows.memory_usage(deep=True).sum() / 2**20, 2),
        "before_mib": before_mib,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(measure(sys.argv[1])))
    else:
        config = json.loads((OUT / "selection.json").read_text())
        frames = (
            pd.read_parquet(CACHE / f"{config['source']}_{d}.parquet")
            for d in [4, 3, 2]
        )
        model = fit_model(frames, config["trees"])
        model.save_model(str(CACHE / "benchmark_model.txt"))
        results = [
            json.loads(
                subprocess.check_output([sys.executable, __file__, name], text=True)
            )
            for name in ("order", "model")
        ]
        report = pd.DataFrame(results)
        report.to_csv(OUT / "benchmark.csv", index=False)
        print(report.to_string(index=False))
