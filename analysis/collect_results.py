import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from adfd.eval.metrics import equal_error_rate

TABLES = {
    "attack": "attack_aggregate.csv",
    "transfer": "transfer_aggregate.csv",
    "defence": "defence_aggregate.csv",
    "sweep": "aggregate.csv",
    "alignment": "alignment_pairs.csv",
    "gradcheck": "gradcheck_summary.csv",
    "perceptual": "perceptual_summary.csv",
}
TABLE_NAMES = {"reference": "reference_lfcc_logreg", "aasist3": "aasist3_kan"}
MODEL_COLUMNS = ["model_name", "model", "source_model", "transfer_model", "source", "victim"]


def as_list(value):
    return value if isinstance(value, list) else [value] if value else []


def table_name(detector):
    return TABLE_NAMES.get(detector, detector)


def described_runs(configs):
    runs = {}
    for path in sorted(configs.glob("*.yaml")):
        pipeline = yaml.safe_load(path.read_text())
        for stage in pipeline["stages"]:
            params = stage.get("params") or {}
            run_dir = params.get("run_dir")
            if run_dir is None:
                continue
            if run_dir in runs:
                raise SystemExit(f"{run_dir} is described twice: {runs[run_dir]['config']} and {path}")
            runs[run_dir] = {
                "config": path,
                "models": {table_name(name) for name in as_list(params.get("detector")) + as_list(params.get("transfer"))},
                "conditions": as_list(params.get("only")),
                "owner": table_name(pipeline.get("model")),
            }
    return dict(sorted(runs.items(), key=lambda item: Path(item[0]).parts))


def described_rows(table, run):
    models = table[[column for column in MODEL_COLUMNS if column in table]]
    keep = models.isin(run["models"]).all(axis=1)
    if run["owner"]:
        keep &= models.eq(run["owner"]).any(axis=1)
    if run["conditions"] and "distortion_type" in table:
        keep &= table["distortion_type"].isin(run["conditions"])
    return table[keep]


def read_meta(folder):
    path = folder / "meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def detector_name(meta):
    detector = meta.get("detector")
    return detector.get("name") if isinstance(detector, dict) else detector


def clean_metrics(folder, model):
    rows = []
    for filename in ("clean_metrics.json", "metrics.json"):
        path = folder / filename
        if not path.exists():
            continue
        values = json.loads(path.read_text())
        for name, metrics in [(model, values)] if "eer" in values else values.items():
            if isinstance(metrics, dict) and "eer" in metrics:
                rows.append({"model_name": name, **{key: value for key, value in metrics.items() if not isinstance(value, (dict, list))}})
    return pd.DataFrame(rows)


def eer_by_attack(folder, model):
    scores = pd.read_csv(folder / "scores.csv")
    scores = scores[scores["split"] == "eval"]
    genuine, spoof = scores[scores["label"] == "bona_fide"], scores[scores["label"] == "spoof"]
    rows = []
    for attack, chosen in [("all", spoof), *spoof.groupby("source")]:
        subset = pd.concat([genuine, chosen])
        eer, _ = equal_error_rate(subset["score"].to_numpy(float), (subset["label"] == "spoof").to_numpy(int))
        rows.append({"model_name": model, "attack": attack, "n_spoof": len(chosen), "eer": eer})
    return pd.DataFrame(rows)


def read_run(folder):
    meta = read_meta(folder)
    model = detector_name(meta)
    tables = {name: pd.read_csv(folder / filename) for name, filename in TABLES.items() if (folder / filename).exists()}
    if "transfer" in tables:
        tables["transfer"].insert(0, "source_model", model)
    tables["clean"] = clean_metrics(folder, model)
    if meta.get("dataset") == "asvspoof5" and (folder / "scores.csv").exists():
        tables["asv5_per_attack"] = eer_by_attack(folder, model)
    return meta.get("dataset"), {name: table for name, table in tables.items() if len(table)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--configs", default="configs/pipelines")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    collected, missing = {}, []
    for run_dir, run in described_runs(Path(args.configs)).items():
        folder = Path(args.root) / run_dir
        if not folder.is_dir():
            missing.append(run_dir)
            continue
        dataset, tables = read_run(folder)
        for name, table in tables.items():
            table = described_rows(table, run)
            for column, value in (("dataset", dataset), ("run", folder.name), ("run_group", Path(run_dir).parts[0])):
                table.insert(0, column, value)
            collected.setdefault(name, []).append(table)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, frames in collected.items():
        table = pd.concat(frames, ignore_index=True)
        table.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(table)} rows")
    if missing:
        print("not found:", *missing, sep="\n  ")


if __name__ == "__main__":
    main()
