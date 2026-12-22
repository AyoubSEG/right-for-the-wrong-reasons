"""Run the whole study, or only the steps you need.

    python run_all.py tests          # unit tests of both parts (seconds)
    python run_all.py mlran          # every MLRan experiment (about 15 minutes; needs data/MLRan)
    python run_all.py cicmalmem      # every CIC-MalMem-2022 experiment (about 1.5 hours; needs data/Obfuscated-MalMem2022.csv)
    python run_all.py all            # cicmalmem, then mlran (about 1 hour 40 minutes)

The result files are written to cicmalmem/results and mlran/results.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

MLRAN = ["audit_mlran.py --version MI", "audit_mlran.py --version RFE", "grounding_mlran.py --version MI", "grounding_mlran.py --version RFE",
         "method_audit_mlran.py --version MI", "goodware_threshold_mlran.py", "invariance_mlran.py", "identical_runs_mlran.py", "unseen_families_accuracy.py", "export_artifacts.py", "collect_mlran.py"]


def run(cwd, cmd):
    print(f"\n>>> [{cwd.name}] {cmd}", flush=True)
    t = time.time()
    r = subprocess.run([PY, *cmd.split()], cwd=cwd)
    print(f"<<< {time.time() - t:.0f}s, exit {r.returncode}", flush=True)
    if r.returncode:
        sys.exit(r.returncode)


def main(steps):
    for step in steps:
        if step == "tests":
            run(ROOT / "cicmalmem", "-m pytest -q tests")
            run(ROOT / "mlran", "-m pytest -q tests")
        elif step == "cicmalmem":
            run(ROOT / "cicmalmem", "experiments/run_all.py")
        elif step == "mlran":
            for c in MLRAN:
                run(ROOT / "mlran", "experiments/" + c)
        elif step == "all":
            main(["cicmalmem", "mlran"])
        else:
            sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or ["tests"])
