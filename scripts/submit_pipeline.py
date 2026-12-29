import argparse
import getpass
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

LOGS = Path("logs").resolve()


def as_list(value):
    return value if isinstance(value, list) else [value] if value else []


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"{command[0]}: {result.stderr.strip()}")
    return result.stdout.strip()


def load_jobs(config, pipeline):
    default = [{"name": "all", "hours": 24, "stages": [stage["name"] for stage in pipeline["stages"]]}]
    folder = Path(pipeline.get("runs", "runs")) / "pipeline"
    jobs = {}
    for job in pipeline.get("jobs") or default:
        left = [name for name in job["stages"] if not (folder / f"{name}.done").exists()]
        jobs[job["name"]] = {**job, "title": f"{config.stem}-{job['name']}", "left": left}
    return jobs


def queued():
    lines = run("squeue", "-h", "-u", getpass.getuser(), "-o", "%j %i %T").splitlines()
    return {name: (number, state) for name, number, state in (line.split() for line in lines)}


def missing_inputs(pipeline, stages):
    models = yaml.safe_load(Path("configs/models.yaml").read_text())
    needed, manifests, created = set(), set(), set()
    for stage in pipeline["stages"]:
        if stage["name"] not in stages:
            continue
        params = stage.get("params") or {}
        manifests.update(params[key] for key in ("manifest", "train_from", "eval_from") if params.get(key))
        if stage["type"] in ("manifest", "subset", "merge"):
            created.add(params["out"])
        for detector in as_list(params.get("detector")) + as_list(params.get("transfer")):
            settings = models.get(detector) or {}
            needed.update(settings[key] for key in ("repo_path", "config", "checkpoint") if settings.get(key))
        if params.get("distortions"):
            for name, condition in yaml.safe_load(Path(params["distortions"]).read_text()).items():
                if name in (params.get("only") or [name]):
                    options = condition.get("options") or {}
                    needed.update(options[key] for key in ("corpus", "rir_dir") if key in options)
    for manifest in manifests - created:
        if Path(manifest).exists():
            needed.update(pd.read_csv(manifest, usecols=["path"])["path"].iloc[[0, -1]])
        else:
            needed.add(manifest)
    return sorted(path for path in needed if not Path(path).exists())


def submit(config, pipeline, jobs, names, dry_run):
    chosen = [jobs[name] for name in names or jobs]
    missing = missing_inputs(pipeline, {stage for job in chosen for stage in job["left"]})
    if missing:
        print("missing files:", *missing, sep="\n  ", file=sys.stderr)
        if not dry_run:
            raise SystemExit("nothing submitted")
    numbers = {}
    if not dry_run:
        LOGS.mkdir(exist_ok=True)
        numbers = {title: number for title, (number, _) in queued().items()}
    for job in chosen:
        if not job["left"]:
            print(f"{job['title']}: finished")
            continue
        if job["title"] in numbers:
            print(f"{job['title']}: already in the queue, {numbers[job['title']]}")
            continue
        command = ["sbatch", "--parsable", f"--job-name={job['title']}", f"--time={job['hours']}:00:00"]
        command += [f"--output={LOGS}/%x-%j.log", f"--error={LOGS}/%x-%j.err"]
        first = jobs.get(job.get("after"))
        if first and first["left"]:
            if first["title"] not in numbers:
                raise SystemExit(f"{job['title']} starts after {first['title']}, submit it first")
            command += [f"--dependency=afterok:{numbers[first['title']]}", "--kill-on-invalid-dep=yes"]
        command += ["scripts/slurm_pipeline.sh", str(config), "--only", *job["stages"]]
        numbers[job["title"]] = "JOBID" if dry_run else run(*command).split(";")[0]
        print(" ".join(command) if dry_run else f"{job['title']}: {numbers[job['title']]}")


def problems(job):
    lines = set()
    for log in LOGS.glob(f"{job['title']}-[0-9]*.log"):
        lines.update(line for line in log.read_text(errors="replace").splitlines() if line.startswith(("[pipeline] skipped: ", "[pipeline] failed: ")))
    return sorted(line for line in lines if line.split()[2] in job["left"])


def state(job, queue):
    if not job["left"]:
        return "finished"
    if job["title"] in queue:
        number, name = queue[job["title"]]
        return f"{name} {number}"
    attempts = run("sacct", "-X", "-n", "-P", "-S", "now-14days", f"--name={job['title']}", "--format=JobID,State,ExitCode").splitlines()
    if not attempts:
        return "not submitted"
    number, name, code = attempts[-1].split("|")
    return f"{name} {number}, exit code {code}"


def status(jobs):
    queue = queued()
    for job in jobs.values():
        print(f"{job['title']:24} {len(job['stages']) - len(job['left'])}/{len(job['stages'])}  {state(job, queue)}")
        for line in problems(job):
            print(f"  {line}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("jobs", nargs="*")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    pipeline = yaml.safe_load(args.config.read_text())
    jobs = load_jobs(args.config, pipeline)
    unknown = set(args.jobs) - set(jobs)
    if unknown:
        raise SystemExit(f"unknown jobs: {', '.join(sorted(unknown))}; available: {', '.join(jobs)}")
    if args.status:
        status(jobs)
    else:
        submit(args.config, pipeline, jobs, args.jobs, args.dry_run)


if __name__ == "__main__":
    main()
