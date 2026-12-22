# Right for the Wrong Reasons? A Knowledge-Guided Audit of Malware Detection Benchmarks with MITRE ATT&CK

Code, knowledge bases, frozen folds, row-level provenance labels and result files of the article

> A. Seghrouchni, N. Ouerdi, C. Drocourt. *Right for the Wrong Reasons? A Knowledge-Guided Audit of Malware Detection Benchmarks with MITRE ATT&CK.* Submitted, 2026.

The article audits two public malware detection benchmarks, **CIC-MalMem-2022** (memory dumps) and **MLRan** (Cuckoo sandbox reports), with five checks on the data and a *value-aware verifier* that reads the explanation of each detection against MITRE ATT&CK. A technique is accepted only when the feature deviates in the direction that the technique implies.

## Repository layout

```
cicmalmem/     CIC-MalMem-2022: source (src/), experiments, tests, result files
mlran/         MLRan: source (src/), experiments, tests, ATT&CK extracts (attack/), result files
data/          where to put the two datasets (they are not redistributed, see data/README.md)
run_all.py     runs the tests or the experiments
```

The result files of the article are included, so its numbers can be checked without the datasets.

## Installation

Python 3.14 was used (3.11 or later should work).

```
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on Linux or macOS
pip install -r requirements.txt
```

## Quick start

```
python run_all.py tests        # unit tests of both parts
```

## Full reproduction

1. Download the datasets as described in [`data/README.md`](data/README.md).
2. Run the experiments:

```
python run_all.py cicmalmem    # about 1.5 hours
python run_all.py mlran        # about 15 minutes
```

The times were measured on a laptop with a six-core AMD Ryzen 5 5500U; the longest step is the nested hyperparameter search (`exp11_hyperparameters.py`, about 35 minutes). A full rerun on that laptop (10 Dec 2026) reproduced every result file of the article exactly, except the measured run times (training and inference times, `timing.json`), which vary from run to run. Results may differ in the last digits on another machine, because XGBoost uses all cores.

Single experiments can be run from their folder, for instance `cd cicmalmem` then `python experiments/exp2_dataset_audit.py`. All CIC-MalMem-2022 experiments accept `--quick`; twelve of them then use fewer seeds, samples or models, for a short check.

## Where each result of the article comes from

| Article | Script | Result files |
|---|---|---|
| RQ1, detection table (balanced accuracy, F1, leakage) | `cicmalmem/experiments/exp1_detection.py` | `exp1_detection_summary.csv`, `exp1_leakage_gap.csv`, `exp1_per_class_*.csv` |
| RQ1, MLRan scores; identical train/test runs | `mlran/experiments/audit_mlran.py`, `identical_runs_mlran.py` | `mlran_authors_split_*.csv`, `mlran_identical_runs_MI.json` |
| C1, synthetic benign rows (provenance figure) | `cicmalmem/experiments/exp9_benign_provenance.py`, `export_splits.py` | `exp9_summary.json`, `splits/provenance.csv` |
| C3, single-variable separability; fingerprint figure | `cicmalmem/experiments/exp2_dataset_audit.py` | `exp2_single_feature_stumps_cv.csv`, `exp2_family_medians.csv` |
| C4, invariance test and inverted indicators; knowledge-base table | `exp2_dataset_audit.py`, `exp13_method_audit.py`, `export_kb_table.py` | `exp2_eit.csv`, `exp2_inverted_indicators.csv`, `exp13_summary.json`, `kb_table.csv` |
| C5, transfer between benign capture configurations (table) | `exp8_benign_config_transfer.py`, `exp8b_synthetic_transfer.py`, `exp9_benign_provenance.py` | `exp8_*`, `exp8b_synthetic_transfer.json`, `exp9_transfer_real_benign_summary.csv` |
| Limitation: benign sessions | `exp15_benign_sessions.py` | `exp15_*` |
| MLRan natures, machines, single variables (table) | `mlran/experiments/audit_mlran.py` | `mlran_natures_*.csv`, `mlran_single_variables_*.csv`, `mlran_shared_vm_*.csv`, `mlran_audit_summary_*.json` |
| RQ3, verdicts (table and verdict figure) | `exp3_grounding.py`, `exp13_method_audit.py`, `mlran/experiments/grounding_mlran.py` | `exp3_*`, `exp13_oof_verdicts_*.csv`, `mlran_verdicts_*.csv` |
| RQ3, MLRan verdicts with a goodware threshold; RQ5, evidence of process injection | `mlran/experiments/goodware_threshold_mlran.py` | `mlran_goodware_threshold_MI.csv`, `.json` |
| C4 on MLRan: environment-invariance test with family presence rates | `mlran/experiments/invariance_mlran.py` | `mlran_invariance_MI.json`, `mlran_invariance_flagged_MI.csv` |
| RQ3, robustness | `exp6_faithfulness_robustness.py`, `exp10_explanation_stability.py`, `exp11_hyperparameters.py`, `exp11b_verdicts_tuned.py`, `exp12_explainer_agnostic.py`, `exp13_method_audit.py` | `exp6_*`, `exp10_*`, `exp11_*`, `exp12_*`, `exp13_*` |
| RQ4, knowledge base without environment audit (table) | `exp3_grounding.py` | `exp3_summary.json`, `exp3_v3_activations.csv` |
| RQ5, ATT&CK Software pages (table) | `mlran/experiments/grounding_mlran.py`, `method_audit_mlran.py`, `cicmalmem/experiments/exp7_family.py` | `mlran_external_*.csv`, `mlran_method_audit_MI.json`, `exp7_summary.json` |
| RQ6, Cuckoo signatures; unseen families | `audit_mlran.py`, `grounding_mlran.py`, `unseen_families_accuracy.py`, `exp5_lofo.py` | `mlran_rules_only_*.json`, `mlran_unseen_families_*`, `exp5_*` |
| Grouping by hash (19 binaries under two families) | `exp14_hash_groups.py` | `exp14_summary.json` |
| Example reports (figure); timing | `case_studies.py` | `case_studies.txt`, `case_studies_summary.json`, `timing.json` |
| Implant experiment (not reported in the article) | `exp4_implant_control.py` | `exp4_*` |

## Released artefacts

| Artefact | File |
|---|---|
| Row-level provenance of CIC-MalMem-2022 (captured or synthetic, duplicates) | `cicmalmem/results/splits/provenance.csv` |
| Frozen binary-disjoint folds and leave-one-family-out splits | `cicmalmem/results/splits/folds_*.csv`, `lofo.csv` (see `splits/README.txt`) |
| ATT&CK knowledge base of CIC-MalMem-2022 (nature, direction, techniques, strength, rationale) | `cicmalmem/src/symbolic/attck_kb.py`, table in `cicmalmem/results/kb_table.csv` |
| Nature and techniques of every MLRan feature | `mlran/results/ontology_MI.csv`, `ontology_RFE.csv`; rules in `mlran/src/ontology_mlran.py` |
| Capture machines of MLRan, reconstructed from identity tokens | `mlran/results/machines_MI.csv`; method in `mlran/src/datasets.py` |
| Techniques documented on the ATT&CK Software pages of the ransomware families (ATT&CK v20.1) | `mlran/attack/` |

## Licence

The code and the artefacts above are released under the MIT licence (see `LICENSE`). The datasets are not included and keep their own terms: CIC-MalMem-2022 from the Canadian Institute for Cybersecurity, MLRan under the licence of its authors. The files in `mlran/attack/` are extracted from MITRE ATT&CK®, © The MITRE Corporation, reproduced under the ATT&CK terms of use.

## Citation

See `CITATION.cff`. Please also cite the two datasets: Carrier et al., ICISSP 2022 (CIC-MalMem-2022) and Onwuegbuche et al., Journal of Network and Computer Applications 250, 2026 (MLRan).
