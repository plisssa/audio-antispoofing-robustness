import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path("scripts/submit_pipeline.py").resolve()


@pytest.fixture
def project(tmp_path):
    for folder in ("configs/pipelines", "scripts", "data", "bin", "runs_demo/pipeline"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "data/one.wav").write_text("")
    (tmp_path / "data/manifest.csv").write_text("file_id,path,label\na,data/one.wav,spoof\n")
    (tmp_path / "configs/models.yaml").write_text(yaml.safe_dump({"aasist": {"checkpoint": "data/one.wav"}}))
    stages = [{"name": name, "type": "attack", "params": {"detector": "aasist", "manifest": "data/manifest.csv"}} for name in ("gate", "first", "second")]
    jobs = [{"name": "gate", "hours": 2, "stages": ["gate"]}, {"name": "main", "hours": 16, "after": "gate", "stages": ["first", "second"]}]
    (tmp_path / "configs/pipelines/demo.yaml").write_text(yaml.safe_dump({"runs": "runs_demo", "jobs": jobs, "stages": stages}))
    (tmp_path / "queue").write_text("")
    (tmp_path / "accounting").write_text("")
    for name, body in {"squeue": 'cat queue', "sacct": 'cat accounting', "sbatch": 'echo "$@" >> calls; wc -l < calls | tr -d " "'}.items():
        path = tmp_path / "bin" / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    return tmp_path


def call(project, *arguments):
    environment = {**os.environ, "PATH": f"{project / 'bin'}:{os.environ['PATH']}"}
    return subprocess.run([sys.executable, SCRIPT, "configs/pipelines/demo.yaml", *arguments], cwd=project, env=environment, capture_output=True, text=True)


def submitted(project):
    path = project / "calls"
    return path.read_text().splitlines() if path.exists() else []


def test_jobs_are_submitted_in_order_with_the_dependency(project):
    result = call(project)
    assert result.returncode == 0, result.stderr
    logs = f"--output={project}/logs/%x-%j.log --error={project}/logs/%x-%j.err"
    assert submitted(project) == [
        f"--parsable --job-name=demo-gate --time=2:00:00 {logs} scripts/slurm_pipeline.sh configs/pipelines/demo.yaml --only gate",
        f"--parsable --job-name=demo-main --time=16:00:00 {logs} --dependency=afterok:1 --kill-on-invalid-dep=yes scripts/slurm_pipeline.sh configs/pipelines/demo.yaml --only first second",
    ]
    assert (project / "logs").is_dir()


def test_finished_and_queued_jobs_are_not_submitted_again(project):
    (project / "runs_demo/pipeline/gate.done").write_text("{}")
    assert "demo-gate: finished" in call(project).stdout
    assert ["--dependency" in line for line in submitted(project)] == [False]
    (project / "queue").write_text("demo-main 7 RUNNING\n")
    assert "demo-main: already in the queue, 7" in call(project).stdout
    assert len(submitted(project)) == 1


def test_a_job_waits_for_the_job_it_depends_on(project):
    result = call(project, "main")
    assert result.returncode != 0
    assert "demo-main starts after demo-gate" in result.stderr
    assert submitted(project) == []


def test_nothing_is_submitted_when_files_are_missing(project):
    (project / "data/one.wav").unlink()
    result = call(project)
    assert result.returncode != 0
    assert "data/one.wav" in result.stderr
    assert submitted(project) == []


def test_a_manifest_built_by_the_pipeline_is_not_missing(project):
    path = project / "configs/pipelines/demo.yaml"
    pipeline = yaml.safe_load(path.read_text())
    merge = {"name": "merge", "type": "merge", "params": {"train_from": "data/manifest.csv", "eval_from": "data/manifest.csv", "out": "data/merged.csv"}}
    pipeline["stages"][0]["params"]["manifest"] = "data/merged.csv"
    del pipeline["jobs"]
    path.write_text(yaml.safe_dump({**pipeline, "stages": [merge, *pipeline["stages"]]}))
    assert call(project).returncode == 0
    path.write_text(yaml.safe_dump(pipeline))
    assert "data/merged.csv" in call(project).stderr


def test_status_counts_stages_and_shows_skipped_ones(project):
    (project / "runs_demo/pipeline/first.done").write_text("{}")
    (project / "queue").write_text("demo-main 7 RUNNING\n")
    (project / "logs").mkdir()
    (project / "logs/demo-main-7.log").write_text("[pipeline] skipped: first (exit 1)\n[pipeline] skipped: second (exit 2)\n")
    assert call(project, "--status").stdout.splitlines() == [
        "demo-gate                0/1  not submitted",
        "demo-main                1/2  RUNNING 7",
        "  [pipeline] skipped: second (exit 2)",
    ]


def test_status_shows_how_the_last_attempt_ended(project):
    (project / "runs_demo/pipeline/gate.done").write_text("{}")
    (project / "accounting").write_text("5|CANCELLED by 1000|0:0\n6|FAILED|0:53\n")
    assert call(project, "--status").stdout.splitlines() == [
        "demo-gate                1/1  finished",
        "demo-main                0/2  FAILED 6, exit code 0:53",
    ]


def test_slurm_scripts_write_logs_to_the_same_folder():
    folder = SCRIPT.parent
    headers = [line for path in folder.glob("*.sh") for line in path.read_text().splitlines() if line.startswith(("#SBATCH --output", "#SBATCH --error"))]
    assert headers and set(headers) == {"#SBATCH --output=logs/%x-%j.log", "#SBATCH --error=logs/%x-%j.err"}
