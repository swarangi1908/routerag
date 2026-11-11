"""Resource collectors (P4.9, P5.13): GPU time series and vLLM's own metrics."""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path


class GPUSampler:
    """Samples GPU utilisation and memory once per second in a background thread and can
    write the series to a CSV per run. Does nothing if nvidia-smi is absent."""

    def __init__(self, interval_s: float = 1.0, index: int = 0):
        self.interval_s, self.index = interval_s, index
        self.samples: list[tuple[float, float, float]] = []  # time, util %, memory MiB
        self._stop, self._thread = threading.Event(), None

    def _run(self):
        cmd = ["nvidia-smi", f"--id={self.index}", "--query-gpu=utilization.gpu,memory.used",
               "--format=csv,noheader,nounits"]
        while not self._stop.is_set():
            try:
                util, mem = subprocess.check_output(cmd, text=True, timeout=5).strip().split(",")
                self.samples.append((time.time(), float(util), float(mem)))
            except (subprocess.SubprocessError, ValueError):
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        if shutil.which("nvidia-smi"):
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)

    def summary(self, since: float = 0.0) -> dict:
        s = [x for x in self.samples if x[0] >= since]
        if not s:
            return {}
        return {"gpu_util_mean": sum(x[1] for x in s) / len(s), "gpu_mem_max_mib": max(x[2] for x in s)}

    def write(self, path) -> None:
        if self.samples:
            Path(path).write_text("time,gpu_util_pct,gpu_mem_mib\n"
                                  + "".join(f"{t:.1f},{u},{m}\n" for t, u, m in self.samples))


def dump_vllm_metrics(base_url: str, path) -> None:
    """Save vLLM's Prometheus /metrics text (queue lengths, token counters) at the end of a run."""
    url = base_url.removesuffix("/v1").rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            Path(path).write_bytes(r.read())
    except OSError:
        pass  # metrics are a nice-to-have; the run's own records are the source of truth
