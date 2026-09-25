"""Run a stage module in this process, then print and log its wall time and peak memory.

Usage: python scripts/timed.py ber.blocking --split test
Appends {"cmd": "stage", ...} to experiments/results.jsonl, so stand-alone stage runs are measured
the same way whoever wrote the stage.
"""
import json
import runpy
import sys
import time
from pathlib import Path

import psutil


def peak_gb() -> float:
    """Peak memory of this process in GB (Windows peak working set; Linux/macOS max RSS)."""
    mi = psutil.Process().memory_info()
    if hasattr(mi, "peak_wset"):
        return round(mi.peak_wset / 1e9, 2)
    import resource
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(kb / (1e9 if sys.platform == "darwin" else 1e6), 2)


if __name__ == "__main__":
    module, args = sys.argv[1], sys.argv[2:]
    sys.argv = [module, *args]
    t = time.time()
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    line = {"time": time.strftime("%Y-%m-%d %H:%M"), "cmd": "stage", "module": module, "args": " ".join(args),
            "sec": round(time.time() - t), "peak_gb": peak_gb()}
    print(f"[timed] {module} {' '.join(args)}: {line['sec']}s, peak {line['peak_gb']} GB")
    with open(Path(__file__).resolve().parents[1] / "experiments" / "results.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")
