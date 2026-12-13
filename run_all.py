"""Run the whole benchmark (cross-platform: Windows, Linux, macOS).

Usage (from the repository root):
    python run_all.py              # everything, 2 worker processes
    python run_all.py --procs 4    # more workers if you have more CPU cores
    python run_all.py --from 08    # resume from a stage (e.g. only re-run the analysis)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

STAGES = [
    ("00", ["experiments/00_verify.py"]),
    ("01", ["experiments/01_storage_sweep.py", "{p}"]),
    ("02", ["experiments/02_shape.py", "{p}"]),
    ("03", ["experiments/03_real_patterns.py", "{p}"]),
    ("04", ["experiments/04_pcr.py", "{p}"]),
    ("05", ["experiments/05_tariff.py", "{p}"]),
    ("06", ["experiments/06_robustness.py", "{p}"]),
    ("07", ["experiments/07_epanet.py"]),
    ("08", ["experiments/08_analysis.py"]),
    ("09", ["experiments/09_graphical_abstract.py"]),
    ("10", ["experiments/10_epanet_example.py"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--from", dest="start", default="00")
    a = ap.parse_args()
    root = Path(__file__).resolve().parent
    (root / "results").mkdir(exist_ok=True)
    (root / "figures").mkdir(exist_ok=True)
    order = [s for s, _ in STAGES]
    if a.start not in order:
        sys.exit(f"unknown stage {a.start}; choose from {order}")
    for tag, cmd in STAGES[order.index(a.start):]:
        cmd = [sys.executable] + [c.format(p=a.procs) for c in cmd]
        print(f"\n=== stage {tag}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, cwd=root)
        if r.returncode != 0:
            sys.exit(f"stage {tag} failed (exit code {r.returncode}); fix and resume with: python run_all.py --from {tag}")
        print(f"=== stage {tag} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
