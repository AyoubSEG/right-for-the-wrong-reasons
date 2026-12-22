# experiments/run_all.py — run every experiment in sequence
#   python experiments/run_all.py [--csv PATH] [--quick]
import subprocess
import sys
import time
from pathlib import Path
# Windows consoles and redirected output may not be UTF-8
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
EXPS = ["exp1_detection", "exp2_dataset_audit", "exp3_grounding", "exp4_implant_control",
        "exp5_lofo", "exp6_faithfulness_robustness", "exp7_family",
        "exp8_benign_config_transfer", "exp8b_synthetic_transfer", "exp9_benign_provenance",
        "exp10_explanation_stability", "exp11_hyperparameters", "exp11b_verdicts_tuned",
        "exp12_explainer_agnostic", "exp13_method_audit", "exp14_hash_groups", "exp15_benign_sessions", "export_splits", "export_kb_table", "case_studies"]

if __name__ == "__main__":
    extra = sys.argv[1:]
    t0 = time.time()
    for e in EXPS:
        print(f"\n>>> {e}")
        t = time.time()
        r = subprocess.run([sys.executable, str(HERE / f"{e}.py"), *extra])
        print(f"<<< {e} finished in {time.time() - t:.0f}s (exit {r.returncode})")
        if r.returncode:
            sys.exit(r.returncode)
    subprocess.run([sys.executable, str(HERE / "collect_results.py")])
    print(f"\nAll experiments done in {(time.time() - t0) / 60:.1f} min — see results/ and figures/")
