import json
import subprocess
import sys

import pandas as pd
import pytest
import yaml

A3 = "aasist3_kan"


def write_pipeline(root, name, stages, **settings):
    path = root / "configs" / f"{name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    stages = [{"name": f"stage_{index}", "type": "attack", "params": params} for index, params in enumerate(stages)]
    path.write_text(yaml.safe_dump({**settings, "stages": stages}))


def write_run(root, run_dir, model, tables, clean=None, dataset="asvspoof2019_la"):
    path = root / run_dir
    path.mkdir(parents=True)
    (path / "meta.json").write_text(json.dumps({"detector": {"name": model}, "dataset": dataset}))
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(path / name, index=False)
    if clean is not None:
        (path / "clean_metrics.json").write_text(json.dumps(clean))


def run_collector(root):
    command = [sys.executable, "analysis/collect_results.py", "--root", str(root), "--configs", str(root / "configs"), "--out", str(root / "out")]
    return subprocess.run(command, capture_output=True, text=True)


def collect(root):
    result = run_collector(root)
    assert result.returncode == 0, result.stderr
    return {path.stem: pd.read_csv(path) for path in (root / "out").glob("*.csv")}, result.stdout


def sweep_row(model, condition, value):
    return {"model_name": model, "distortion_type": condition, "level": 64.0, "delta_eer": value}


def transfer_row(victim, value):
    return {"transfer_model": victim, "distortion_type": "pgd", "level": 20.0, "delta_eer": value}


def test_only_described_models_and_conditions_are_kept(tmp_path):
    write_pipeline(tmp_path, "main", [
        {"detector": ["aasist"], "only": ["noise"], "run_dir": "runs/pipeline/aasist_sweep"},
        {"detector": "aasist", "transfer": ["rawnet2"], "run_dir": "runs/pipeline/aasist_attack"},
    ])
    write_run(tmp_path, "runs/pipeline/aasist_sweep", "aasist", {"aggregate.csv": [
        sweep_row("aasist", "noise", 0.1), sweep_row("aasist", "codec", 0.2), sweep_row(A3, "noise", 0.3),
    ]}, {"eer": 0.01})
    write_run(tmp_path, "runs/pipeline/aasist_attack", "aasist", {"transfer_aggregate.csv": [transfer_row(A3, 0.5), transfer_row("rawnet2", 0.6)]})
    write_run(tmp_path, "runs/pipeline/unknown", "aasist", {"aggregate.csv": [sweep_row("aasist", "noise", 0.9)]})
    tables, _ = collect(tmp_path)
    assert list(tables["sweep"].delta_eer) == [0.1]
    assert list(tables["transfer"].delta_eer) == [0.6]
    assert list(tables["transfer"].source_model) == ["aasist"]
    assert list(tables["clean"].eer) == [0.01]
    assert list(tables["sweep"][["run_group", "run", "dataset"]].iloc[0]) == ["runs", "aasist_sweep", "asvspoof2019_la"]


def test_a_pipeline_of_one_model_keeps_only_its_rows(tmp_path):
    models = {"detector": ["aasist", "aasist3", "rawnet2"]}
    write_pipeline(tmp_path, "aasist3", [{**models, "run_dir": "runs_aasist3/pipeline/align"}], model="aasist3")
    write_run(tmp_path, "runs_aasist3/pipeline/align", None, {"alignment_pairs.csv": [
        {"source": "aasist", "victim": A3, "sign_alignment_mean": 0.7},
        {"source": A3, "victim": "rawnet2", "sign_alignment_mean": 0.6},
        {"source": "aasist", "victim": "rawnet2", "sign_alignment_mean": 0.8},
    ]})
    tables, _ = collect(tmp_path)
    assert list(tables["alignment"].sign_alignment_mean) == [0.7, 0.6]


def test_missing_runs_are_reported(tmp_path):
    write_pipeline(tmp_path, "main", [{"detector": "aasist", "run_dir": "runs/pipeline/first"}, {"detector": "aasist", "run_dir": "runs/pipeline/second"}])
    write_run(tmp_path, "runs/pipeline/first", "aasist", {}, {"eer": 0.01})
    _, output = collect(tmp_path)
    assert output.splitlines()[-2:] == ["not found:", "  runs/pipeline/second"]


def test_a_run_described_twice_is_an_error(tmp_path):
    for name in ("first", "second"):
        write_pipeline(tmp_path, name, [{"detector": "aasist", "run_dir": "runs/pipeline/same"}])
    result = run_collector(tmp_path)
    assert result.returncode != 0
    assert "runs/pipeline/same is described twice" in result.stderr


def test_asvspoof5_error_is_computed_for_each_attack(tmp_path):
    write_pipeline(tmp_path, "asv5", [{"detector": "aasist", "run_dir": "runs_asv5/pipeline/aasist"}])
    scores = [("bona_fide", "-", score) for score in (0.1, 0.2, 0.3, 0.4)] + [("spoof", "A17", score) for score in (0.7, 0.8)] + [("spoof", "A18", score) for score in (0.15, 0.25)]
    rows = [{"split": "eval", "label": label, "source": source, "score": score} for label, source, score in scores]
    write_run(tmp_path, "runs_asv5/pipeline/aasist", "aasist", {"scores.csv": [*rows, {"split": "train", "label": "spoof", "source": "A01", "score": 0.0}]}, {"eer": 0.25}, "asvspoof5")
    tables, _ = collect(tmp_path)
    table = tables["asv5_per_attack"].set_index("attack")
    assert list(table.index) == ["all", "A17", "A18"]
    assert list(table.n_spoof) == [4, 2, 2]
    assert table.eer["A17"] == pytest.approx(0)
    assert table.eer["A18"] > 0.3
