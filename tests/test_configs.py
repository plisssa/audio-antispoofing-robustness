import os
import subprocess
from pathlib import Path

import pytest
import yaml

from adfd.cli import cmd_verify_model
from adfd.datasets.bootstrap import make_bootstrap
from adfd.models.base import available_detectors
from adfd.pipeline import run_stages, stage_defaults

PIPELINES = sorted(Path("configs").glob("pipeline*.yaml"))


def load(path):
    return yaml.safe_load(Path(path).read_text())


def as_list(value):
    return value if isinstance(value, list) else [value]


@pytest.mark.parametrize("path", PIPELINES, ids=lambda path: path.stem)
def test_pipeline_config_is_consistent(path):
    defaults = stage_defaults()
    stages = load(path)["stages"]
    for stage in stages:
        params = {**defaults[stage["type"]], **(stage.get("params") or {})}
        assert set(params) == set(defaults[stage["type"]]), stage["name"]
        for key in ("config", "models", "distortions", "attacks", "defences"):
            assert params.get(key) is None or Path(params[key]).exists(), (stage["name"], key)
        detectors = as_list(params.get("detector") or []) + (params.get("transfer") or [])
        assert set(detectors) <= set(available_detectors()) | set(load("configs/models.yaml")), stage["name"]
        grid = {"sweep": "distortions", "attack": "attacks"}.get(stage["type"])
        if grid:
            assert set(params["only"] or []) <= set(load(params[grid])), stage["name"]
    names = [stage["name"] for stage in stages]
    run_dirs = [stage["params"]["run_dir"] for stage in stages if (stage.get("params") or {}).get("run_dir")]
    assert len(names) == len(set(names))
    assert len(run_dirs) == len(set(run_dirs))


def test_rerun_plan_covers_every_stage_once():
    result = subprocess.run(["bash", "scripts/rerun.sh", "plan"], env={**os.environ, "ADFD_ROOT": os.getcwd()}, capture_output=True, text=True, check=True)
    planned = {}
    for line in result.stdout.splitlines():
        _, _, config, *names = line.split()
        planned.setdefault(config, []).extend(names)
    assert set(planned) == {"configs/pipeline_aasist3_fix.yaml", "configs/pipeline_g711.yaml"}
    for config, names in planned.items():
        assert sorted(names) == sorted(stage["name"] for stage in load(config)["stages"])


def test_verify_model_stage_stops_on_unexpected_eer(tmp_path):
    manifest = make_bootstrap(tmp_path / "data", n_per_class=12, seed=7)
    stage = {"name": "gate", "type": "verify-model", "params": {"detector": "reference", "manifest": str(manifest), "expected_eer": 0.9, "tolerance": 0.01}}
    marker = tmp_path / "pipeline" / "gate.done"
    with pytest.raises(SystemExit):
        run_stages([stage], {"verify-model": cmd_verify_model}, stage_defaults(), base=str(tmp_path))
    assert not marker.exists()
    stage["params"]["tolerance"] = 1.0
    run_stages([stage], {"verify-model": cmd_verify_model}, stage_defaults(), base=str(tmp_path))
    assert marker.exists()
