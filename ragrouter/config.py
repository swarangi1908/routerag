"""Config system (P0.6): layered YAML, run IDs, one results folder per run.

Load order: configs/base.yaml <- configs/e*.yaml <- configs/profiles/<profile>.yaml <- --set.
Every run gets results/<run_id>/ holding the resolved config, the environment
(hardware, versions), raw records and summary.json. summary.json is written
last, so a folder without one is an unfinished run and is ignored by later steps.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import yaml

PACKAGES = ["lightrag-hku", "qdrant-client", "sentence-transformers", "openai", "vllm", "torch", "datasets",
            "scikit-learn", "numpy", "fastapi", "spacy", "ragas"]


def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(config_dir: str = "configs", profile: str | None = None, overrides=()) -> dict:
    d = Path(config_dir)
    cfg = yaml.safe_load((d / "base.yaml").read_text())
    for f in sorted(d.glob("e*.yaml")):
        _merge(cfg, yaml.safe_load(f.read_text()) or {})
    if profile:
        _merge(cfg, yaml.safe_load((d / "profiles" / f"{profile}.yaml").read_text()))
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    cfg["profile"] = profile or "default"
    return cfg


def slice_name(mb) -> str:
    return f"{mb}MB"


def reference_slice(cfg: dict, override_mb=None) -> str:
    return slice_name(override_mb or cfg["data"]["reference_slice_mb"])


# --------------------------------------------------------------------------- runs
def new_run(cfg: dict, name: str) -> Path:
    """Create results/<run_id>/ with the resolved config and environment."""
    run_id = f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    d = Path(cfg["paths"]["results_dir"]) / run_id
    n = 1
    while d.exists():
        n += 1
        d = d.with_name(f"{run_id}-{n}")
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (d / "env.json").write_text(json.dumps(environment(), indent=2))
    print(f"run {d.name}", flush=True)
    return d


def finish_run(run_dir: Path, summary) -> None:
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {run_dir}/summary.json", flush=True)


def latest_run(cfg: dict, name: str, required: bool = True) -> Path | None:
    """Most recent finished run whose ID starts with `name-`, e.g. latest_run(cfg, "e3-100MB")."""
    root = Path(cfg["paths"]["results_dir"])
    runs = sorted((d for d in root.glob(f"{name}-*") if (d / "summary.json").exists()),
                  key=lambda d: (d / "summary.json").stat().st_mtime)
    if not runs and required:
        raise SystemExit(f"No finished `{name}` run under {root}/. Run that step first.")
    return runs[-1] if runs else None


def load_summary(run_dir: Path):
    return json.loads((run_dir / "summary.json").read_text())


# --------------------------------------------------------------------------- environment (P0.1, P8.9)
def _cmd(*args) -> str | None:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_cores": os.cpu_count(),
           "git_commit": _cmd("git", "rev-parse", "HEAD"), "packages": {}}
    try:
        import psutil

        env["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    env["disk_free_gb"] = round(shutil.disk_usage(".").free / 1e9, 1)
    env["gpus"] = (_cmd("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
                   or "").splitlines()
    for p in PACKAGES:
        try:
            env["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return env
