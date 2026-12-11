# Cascade-FP: A Two-Stage ML Pipeline for False-Positive Reduction in Network Intrusion Detection

[![Course](https://img.shields.io/badge/CS%2FECE%205584-Network%20Security-861F41)](https://www.vt.edu)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C)](https://pytorch.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E)](https://scikit-learn.org)
[![Suricata](https://img.shields.io/badge/Suricata-8.0.6-EF7B21)](https://suricata.io)

Raihan Basuki, Madison Henry, Mara Schimmel. Virginia Tech.

## Overview

Security operations center (SOC) analysts receive more intrusion alerts than they can review, and most of them are
false positives. **Cascade-FP** is a two-stage network intrusion detector built to lower that alert count. It works
in three steps.

1. **Stage 1** is a Random Forest that scores every NetFlow record. A flow is flagged when its score reaches a
   threshold set on validation data so that Stage 1 keeps 99% of attacks.
2. **Stage 2** re-classifies each flagged flow into ten classes, Benign included, so it can **withdraw** an alert
   that Stage 1 raised.
3. **Per-class calibration** adds a score bias per class, fitted on validation data, and is kept only if it helps
   on a held-out half of the validation set.

This repository also holds the **evaluation** built around the cascade. Every method is scored by one shared harness
on the same test flows, on a **connection-disjoint split** and a **cross-day split**, with three seeds, equal tuning
budgets and CPU timing on one machine. The baselines are:

- a single-stage MLP
- a cascade in the style of Chen et al. (Comput. Netw. 2024)
- a tuned single-stage Random Forest and boosted trees
- the **Suricata** signature engine with the ET Open rules, run on the packet captures of the same traffic

## Key Results

Main split (connection-disjoint), mean ± s.d. over 3 seeds. The full tables are in `results/summary.csv`.

| Method | Macro-F1 | Attack recall (%) | False alarms per 10k benign | Throughput (flows/s) | p95 latency (ms) |
|---|---|---|---|---|---|
| Suricata (configured, attack rules) | – | 6.9 | 0.7 | – | – |
| Single-stage MLP | 0.457 ± 0.004 | 93.7 | 22.3 | 3.17M | 0.25 |
| Chen-style cascade | 0.570 ± 0.004 | 97.9 | 20.9 | 745K | 2.80 |
| Cascade-FP with attention | 0.591 ± 0.017 | 95.3 | 17.0 | 318K | 6.94 |
| **Cascade-FP** (no attention) | 0.621 ± 0.009 | 95.8 | 17.6 | 613K | 7.02 |
| Cascade-FP, calibrated | 0.632 ± 0.013 | 95.1 | 15.6 | – | – |
| Random Forest (tuned) | 0.665 ± 0.003 | 96.2 | 14.5 | 1.01M | 5.61 |
| Random Forest (tuned), calibrated | **0.693 ± 0.004** | 95.0 | **11.7** | – | – |

- Cascade-FP beats the single-stage MLP and the Chen-style cascade. A tuned single-stage Random Forest beats every
  cascade on both splits.
- A decision rule fixed before the final runs removed attention from Stage 2 (`results/decision_rule.txt`).
- On the cross-day split, the 7-class macro-F1 is 0.794 for the forest and 0.694 for Cascade-FP
  (`results_day1to0/summary.csv`).

## Repository Structure

```
.
├── notebook/                 executed notebooks behind the paper, with outputs
│   ├── 01_baseline__conn.ipynb                  single-stage MLP
│   ├── 01_baseline__day1to0.ipynb
│   ├── 02_suricata_evaluation__conn.ipynb       Suricata alerts matched to flows
│   ├── 02_suricata_evaluation__day1to0.ipynb
│   ├── 03_cascade__conn.ipynb                   Stage 1, Stage-2 variants, calibration, Chen-style cascade
│   ├── 03_cascade__day1to0.ipynb
│   ├── 04_single_stage_trees__conn.ipynb        tuned Random Forest and boosted trees
│   ├── 04_single_stage_trees__conn_untuned.ipynb
│   ├── 04_single_stage_trees__day1to0.ipynb
│   └── 05_tune_stage2__conn.ipynb               equal-budget tuning of Stage 2 (Cascade-FP rows)
├── harness/
│   ├── make_split.py         connection-disjoint and cross-day splits
│   ├── day_class_counts.py   timestamp bridge, finds the two capture days
│   ├── eval_harness.py       scores every method, matched operating points, decision rule
│   ├── time_methods.py       CPU throughput and latency of every learned method
│   ├── time_suricata.sh      Suricata timing with the command of the full run
│   ├── rule_default.json     the pre-registered decision rule
│   ├── expected_legacy.json  24 numbers the harness must reproduce from our first runs
│   ├── export_legacy.py, crossday_probe.py, helpers.py
│   ├── README_harness.md     every option of the harness
│   └── tests/                self-test on synthetic data
├── suricata/
│   ├── run_suricata.sh       default HOME_NET
│   └── run_suricata_fixed.sh configured HOME_NET
├── results/                  harness output, connection-disjoint split
├── results_day1to0/          harness output, cross-day split
├── results_legacy/           first runs on a random row split, used only to test the harness
├── requirements.txt
└── README.md
```

`__conn` marks the main connection-disjoint split. `__day1to0` marks the cross-day split, which trains on
17 February 2015 and tests on 22 January 2015.

## Installation

```bash
git clone <repository-url> cascade-fp
cd cascade-fp
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter            # to run the notebooks from the command line
```

We recommend Python 3.11. Training uses a CUDA GPU when one is available. Inference and timing run on the CPU.

> **Do not install XGBoost.** The notebooks switch to it automatically when it is present. Every reported
> boosted-tree result used scikit-learn's `HistGradientBoostingClassifier`.

### Suricata (only for notebook 02)

We built Suricata 8.0.6 from source and installed it without root under `~/.local/suricata`, then fetched the
ET Open rules (52,762 rules loaded).

```bash
~/.local/suricata/bin/suricata-update
```

For the configured run, set `HOME_NET` in `~/.local/suricata/etc/suricata/suricata.yaml`:

```yaml
HOME_NET: "[149.171.0.0/16,59.166.0.0/16,10.0.0.0/8]"
```

## Configuration

### Data

Download the two UNSW-NB15 releases and place them under one project folder, by default `~/NetSec-Project`:

```
~/NetSec-Project/
└── dataset/
    ├── NF-UNSW-NB15-V2.csv               NetFlow-v2 release (University of Queensland NIDS datasets)
    ├── CSV Files/UNSW-NB15_1.csv … _4.csv original records, used only to date flows
    └── PCAP/                             original packet captures, used only by Suricata
```

- [NF-UNSW-NB15-v2](https://staff.itee.uq.edu.au/marius/NIDS_datasets/)
- [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

### Paths

Every notebook starts with one block of paths:

```python
NF_V2_CSV = Path("~/NetSec-Project/dataset/NF-UNSW-NB15-V2.csv").expanduser()
EXPERIMENT = "conn"      # "conn" = connection-disjoint split, "day1to0" = cross-day split
```

Edit this block if your project folder is elsewhere. The notebooks write `artifacts/` and `predictions/` (main
split) and `artifacts_day1to0/` and `predictions_day1to0/` (cross-day) into the project folder. The four `__conn`
notebooks 01 to 04 predate the `EXPERIMENT` setting and always use the main split.

## Reproducing the Results

Run everything from the project folder with `harness/`, `suricata/` and `notebook/` copied into it.

### 1. Build the splits

```bash
python harness/make_split.py --csv dataset/NF-UNSW-NB15-V2.csv --out split_conn_disjoint.npz

python harness/day_class_counts.py --csv dataset/NF-UNSW-NB15-V2.csv \
    --orig-dir "dataset/CSV Files" --out-prefix day_info

python harness/make_split.py --csv dataset/NF-UNSW-NB15-V2.csv --mode crossday \
    --day-info day_info_row_day.npz --train-capture 1 --test-capture 0 --out split_day1to0.npz
```

The split file stores the SHA-256 of the CSV, and every notebook stops if the CSV has changed.

### 2. Run Suricata (several hours, once)

```bash
bash suricata/run_suricata.sh          # -> suricata-logs/eve_combined.json
bash suricata/run_suricata_fixed.sh    # -> suricata-logs-homenet/eve_combined.json
```

### 3. Run the notebooks

Each notebook depends on the ones before it. Run them in this order:

| Order | Main split | Cross-day split |
|---|---|---|
| 1 | `01_baseline__conn` | `01_baseline__day1to0` |
| 2 | `03_cascade__conn` | `03_cascade__day1to0` |
| 3 | `04_single_stage_trees__conn` | `04_single_stage_trees__day1to0` |
| 4 | `04_single_stage_trees__conn_untuned` | |
| 5 | `05_tune_stage2__conn` | |
| 6 | `02_suricata_evaluation__conn` | `02_suricata_evaluation__day1to0` |

Open each one in Jupyter and run all cells, or run it from the shell:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook/01_baseline__conn.ipynb
```

### 4. Time every method (optional)

```bash
mkdir -p timing
taskset -c 0-7 python harness/time_methods.py --csv dataset/NF-UNSW-NB15-V2.csv \
    --split split_conn_disjoint.npz --artifacts artifacts --out timing/timing.csv \
    --threads 8 --device cpu --check-predictions predictions
taskset -c 0-7 bash harness/time_suricata.sh 3
```

Before timing, each model must reproduce the predictions the harness scored.

### 5. Score

```bash
python harness/eval_harness.py score --csv dataset/NF-UNSW-NB15-V2.csv \
    --split split_conn_disjoint.npz --pred-dir predictions --out results \
    --rule harness/rule_default.json --reference single_stage_mlp --timing timing/timing.csv

python harness/eval_harness.py score --csv dataset/NF-UNSW-NB15-V2.csv \
    --split split_day1to0.npz --pred-dir predictions_day1to0 --out results_day1to0 \
    --macro-exclude Worms Analysis Backdoor
```

Leave out `--timing` if you skipped step 4.

| Output file | Paper |
|---|---|
| `results/summary.csv` | main results table |
| `results/matched_operating_points.csv` | attack recall at fixed benign-alert budgets |
| `results/per_class_summary.csv` | per-class recall |
| `results/decision_rule.txt` | outcome of the pre-registered decision rule |
| `results/per_run.csv` | per-seed scores and false alarms on the attacker range |
| `results/common_coverage_*.csv` | every method on the flows Suricata covers |
| `results_day1to0/summary.csv` | cross-day table (`macro_F1_main` = 7 classes) |

## Testing

```bash
python harness/tests/selftest.py
```

The self-test needs no dataset and finishes in seconds. It builds a small synthetic project, recomputes every
metric independently, checks both split modes and checks that the harness rejects malformed prediction files.
It ends with `ALL 24 CHECKS PASSED`.

`results_legacy/` holds our first runs on a random row split, re-scored by the harness. The harness reproduces
all 24 numbers in `harness/expected_legacy.json`, with counts exact and rates equal to the fourth decimal. These
runs are not part of the paper's tables.

## Hardware and Run Time

Results were produced on a shared server with two AMD EPYC 7313 processors (64 logical CPUs) and four NVIDIA A100
GPUs. Stage 2 trains on one GPU in under a minute per seed. Timing used eight logical CPUs and no GPU. The
Suricata run on all 80 packet captures takes several hours.

## Deployment Notes

Cascade-FP is an offline prototype. It reads NetFlow-v2 records from a CSV file in batches and writes a label and
an attack score for every flow. A live deployment would need a flow exporter in front of the pipeline. The JSON
alert output for a SIEM is designed and not built. The detector never blocks traffic, so a failure loses alerts
and leaves traffic untouched. The share of flows that Stage 1 flags, and the alert rate per class, should be
monitored over time, with retraining when they drift.

## Limitations

- All results come from one testbed dataset, UNSW-NB15.
- Some benign-labeled flows touch the attacker address range 175.45.0.0/16 and may carry wrong labels.
- The Suricata comparison is binary and depends on approximate matching between alerts and flows.
- We did not test evasion or data poisoning.

## Citation

If you use this code or the evaluation harness, please cite:

```bibtex
@misc{cascadefp2026,
  title        = {Cascade-FP: A Two-Stage ML Pipeline for False-Positive Reduction
                  in Network Intrusion Detection},
  author       = {Basuki, Raihan and
                  Henry, Madison and
                  Schimmel, Mara},
  howpublished = {CS/ECE 5584 Network Security course project, Virginia Tech},
  month        = dec,
  year         = {2026}
}
```

Stage 2 starts from the TabTransformer configuration of our earlier work:

```bibtex
@misc{basuki2026bgan,
  title  = {Boundary-Seeking GAN-Augmented TabTransformer for Adversarially Robust Intrusion Detection},
  author = {Basuki, Raihan Sultan Pasha and
            Kurniasih, Aliyah},
  note   = {arXiv:2607.16348},
  year   = {2026}
}
```
