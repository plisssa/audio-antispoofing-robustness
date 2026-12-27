import json
import subprocess
import sys

import pandas as pd

A3 = "aasist3_kan"


def write_run(root, group, run, model, tables, clean=None):
    path = root / group / "pipeline" / run
    path.mkdir(parents=True)
    (path / "meta.json").write_text(json.dumps({"detector": {"name": model}, "dataset": "asvspoof2019_la"}))
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(path / name, index=False)
    if clean is not None:
        (path / "clean_metrics.json").write_text(json.dumps(clean))


def collect(root, out):
    subprocess.run([sys.executable, "analysis/collect_wave2.py", "--root", str(root), "--out", str(out)], check=True, capture_output=True)
    return {path.stem: pd.read_csv(path) for path in out.glob("*.csv")}


def sweep_row(model, condition, value):
    return {"model_name": model, "distortion_type": condition, "level": 64.0, "delta_eer": value}


def transfer_row(victim, value):
    return {"transfer_model": victim, "distortion_type": "pgd", "level": 20.0, "delta_eer": value}


def original_runs(root):
    write_run(root, "runs", "aasist3_asv19_full", A3, {"aggregate.csv": [sweep_row(A3, "noise", 0.1), sweep_row(A3, "telephony_g711a", 0.2)]}, {"eer": 0.18})
    write_run(root, "runs", "aasist_asv19_full", "aasist", {"aggregate.csv": [sweep_row("aasist", "noise", 0.3), sweep_row("aasist", "telephony_g711u", 0.4)]}, {"eer": 0.01})
    write_run(root, "runs", "aasist_asv19_attack_matrix", "aasist", {"transfer_aggregate.csv": [transfer_row(A3, 0.5), transfer_row("rawnet2", 0.6)]})
    write_run(root, "runs_align", "align_asv19", None, {"alignment_pairs.csv": [
        {"source": "aasist", "victim": A3, "sign_alignment_mean": 0.7},
        {"source": "aasist", "victim": "rawnet2", "sign_alignment_mean": 0.8},
    ]})


def test_repeated_runs_replace_the_original_rows(tmp_path):
    root = tmp_path / "work"
    original_runs(root)
    write_run(root, "runs_aasist3fix", "aasist3_asv19_full", A3, {"aggregate.csv": [sweep_row(A3, "noise", 1.1), sweep_row(A3, "telephony_g711a_8k", 1.2)]}, {"eer": 0.09})
    write_run(root, "runs_aasist3fix", "aasist_asv19_attack_matrix", "aasist", {"transfer_aggregate.csv": [transfer_row(A3, 1.5), transfer_row("rawnet2", 1.6)]})
    write_run(root, "runs_aasist3fix", "align_asv19", None, {"alignment_pairs.csv": [
        {"source": "aasist", "victim": A3, "sign_alignment_mean": 1.7},
        {"source": "aasist", "victim": "rawnet2", "sign_alignment_mean": 1.8},
    ]})
    write_run(root, "runs_g711", "aasist_asv19_g711", "aasist", {"aggregate.csv": [sweep_row("aasist", "telephony_g711u_8k", 1.4)]})
    tables = collect(root, tmp_path / "out")
    assert sorted(tables["sweep"].delta_eer) == [0.3, 1.1, 1.2, 1.4]
    assert sorted(tables["transfer"].delta_eer) == [0.6, 1.5]
    assert sorted(tables["alignment"].sign_alignment_mean) == [0.8, 1.7]
    assert dict(zip(tables["clean"].model_name, tables["clean"].eer)) == {A3: 0.09, "aasist": 0.01}


def test_rows_stay_when_nothing_was_repeated(tmp_path):
    root = tmp_path / "work"
    original_runs(root)
    tables = collect(root, tmp_path / "out")
    assert sorted(tables["sweep"].delta_eer) == [0.1, 0.2, 0.3, 0.4]
    assert sorted(tables["transfer"].delta_eer) == [0.5, 0.6]
    assert sorted(tables["alignment"].sign_alignment_mean) == [0.7, 0.8]
    assert dict(zip(tables["clean"].model_name, tables["clean"].eer)) == {A3: 0.18, "aasist": 0.01}
