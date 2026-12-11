# Evaluation harness

One set of scripts that scores every method on the same flows with the same definitions. The harness
owns the split and the labels. Methods only hand in predictions.

| File | Purpose |
|---|---|
| `make_split.py` | Builds the shared train/validation/test split. Connection-disjoint and stratified by class. |
| `day_class_counts.py` | Counts flows per class per capture day, to see whether a cross-day split is usable. |
| `crossday_probe.py` | Quick diagnostic: the same Random Forest trained with a connection split, then with a day split. Shows how much the split matters. |
| `export_legacy.py` | Converts today's saved artifacts into harness files, to check the harness against known numbers. |
| `time_methods.py` | Times the ML methods on one machine: same threads and device for all, batch throughput, per-flow latency, Stage-2 cost. |
| `time_suricata.sh` | Times Suricata with the same command as `run_suricata_fixed.sh`. |
| `eval_harness.py` | Scores every prediction file. Also applies the decision rule and runs the reproduction check. |
| `rule_default.json` | The fixed rule for keeping or swapping the TabTransformer. |
| `expected_legacy.json` | The numbers already on slides, used by the reproduction check. |
| `tests/selftest.py` | Rebuilds a small synthetic project and recomputes everything independently. |

Needs only numpy, pandas and scikit-learn. No sudo. Copy this folder to `~/NetSec-Project/harness/`.

## Run order

```bash
cd ~/NetSec-Project/harness
python tests/selftest.py                      # 0. should end with "ALL 24 CHECKS PASSED"

python make_split.py --csv ../dataset/NF-UNSW-NB15-V2.csv --out ../split_conn_disjoint.npz   # 1. about 4 min, 1-2 GB
python day_class_counts.py --csv ../dataset/NF-UNSW-NB15-V2.csv \
       --orig-dir "../dataset/CSV Files" --out-prefix ../day_info                           # 2. cross-day feasibility
```

**Check the harness on today's numbers before anything new depends on it (step 3).** Do this with the OLD artifacts, before re-running 01 and 03:

```bash
python export_legacy.py --artifacts ../artifacts --out ../predictions
# run the last cell of 02_suricata_evaluation.ipynb: it writes the Suricata files into ../predictions
python eval_harness.py score --csv ../dataset/NF-UNSW-NB15-V2.csv \
       --split ../predictions/split_legacy.npz --pred-dir ../predictions --out ../results_legacy \
       --expected expected_legacy.json
```
It should end with `ALL PASS`. If a check fails by a rounding amount, compare with the table in your own notebook
output before assuming the harness is wrong. A wrong count is a real difference.

## Prediction files

One file per method and seed, named `<method>__seed<k>.npz`, in one folder.

| Array | Meaning | Needed |
|---|---|---|
| `row_id` | CSV row positions. Must be exactly the split's rows, in any order. | always |
| `y_pred`, `class_names` | predicted class index and the names for those indices | multiclass methods |
| `alert` | the method raised an alert (default: `y_pred != Benign`) | binary-only methods |
| `score` | attack score, higher = more attack-like. For a cascade use `1 - P_stage2(Benign)` on flagged flows and `0` elsewhere. | matched operating points |
| `flagged` | the cascade sent the flow to Stage 2 | per-stage loss counts |
| `covered` | the method has a decision for this row (Suricata: bridged flows) | partial coverage |

Method names the rule and tables expect: `single_stage_mlp`, `stage1_rf`, `cascade_tt`, `cascade_tt_noattn`,
`cascade_small_mlp`, `cascade_wide_mlp`, `cascade_calibrated`, `chen_style`, `single_stage_rf`, `single_stage_boost` (each also `_calibrated`), `cascade_tt_noattn_tuned` (also `_calibrated`), `suricata_*`.
The notebooks write these names for you: 01 writes `single_stage_mlp`, 03 writes the cascade methods, `chen_style` and `stage1_rf`, and 02 writes `suricata_*`.
The harness refuses a file whose rows differ from the split, with unknown class names, with no predictions, or with NaN scores.
It warns when many benign flows share one score, because the matched operating points of that model are then not real operating points.

## New results (after step 3 passes)

Run the notebooks in this order. Each reads `split_conn_disjoint.npz` and writes harness files to `~/NetSec-Project/predictions/`.

1. `01_baseline.ipynb` : 3 seeds of the single-stage MLP, and the scaler and feature list the others read.
2. `03_cascade.ipynb` : Stage 1, four Stage-2 models x 3 seeds, calibration, the Chen-style cascade. About 30 minutes on the lab server.
3. `04_single_stage_trees.ipynb` : single-stage multiclass Random Forest and boosted trees, with and without calibration (the stronger single-stage baseline).
4. `05_tune_stage2.ipynb` : tunes the no-attention Stage 2 with the same budget as the forest (3 configurations on validation), then 3 seeds.
5. `02_suricata_evaluation.ipynb` : bridge, Suricata matching, and its harness export (last cell).

Clear `predictions/` first if it still holds the legacy files from step 3, so old and new runs are not mixed.

## Equal-effort comparison with the forest

The forest and boosted trees were tuned on validation rows, so Stage 2 must get the same budget (05), and the forest should also be shown untuned.
For the untuned forest, set `TUNE = False`, `FAMILIES_TO_RUN = ["rf"]` and `NAME_SUFFIX = "_untuned"` in 04. It exports `single_stage_rf_untuned`
(the first grid configuration: 100 trees, depth 16, leaf 5). Then run 05. Compare tuned with tuned and untuned with untuned.

## Cross-day experiments

Train on one capture day and test on the other, so near-duplicate attacks from the same tool cannot help. Only flows with a known day are used.

```bash
python make_split.py --csv ../dataset/NF-UNSW-NB15-V2.csv --mode crossday --day-info ../day_info_row_day.npz \
    --train-capture 1 --test-capture 0 --out ../split_day1to0.npz
python make_split.py --csv ../dataset/NF-UNSW-NB15-V2.csv --mode crossday --day-info ../day_info_row_day.npz \
    --train-capture 0 --test-capture 1 --out ../split_day0to1.npz
```

For each direction: set `EXPERIMENT = "day1to0"` (or `"day0to1"`) in notebooks 01, 03, 04 and 02, and run them in that order. Results go to
`artifacts_<experiment>/` and `predictions_<experiment>/`, so the main results are never touched. To save time in 03, set
`ARMS_TO_RUN = ["cascade_tt_noattn"]`, `CALIBRATE_ARM = "cascade_tt_noattn"` and `RUN_CHEN_STYLE = False`. Then score:

```bash
python eval_harness.py score --csv ../dataset/NF-UNSW-NB15-V2.csv --split ../split_day1to0.npz \
    --pred-dir ../predictions_day1to0 --out ../results_day1to0 --macro-exclude Worms Analysis Backdoor
```

`macro_F1_main` is the macro-F1 over the remaining classes. The binary metrics still use every flow. The per-class table shows how many test
flows each class has, so say plainly that Worms, Analysis and Backdoor are too small (or too incomplete) for a reliable cross-day number.
Train on the attack-rich day (capture 1) first: the other direction trains on only about 14,000 attack flows, so a weak result there is partly a
lack of training data and says less about day-to-day shift.

## Slide table

Every `score` run writes `summary_slides.csv`: one row per method with `mean (standard deviation)` over the runs, plus speed if `--timing` is given.
With 3 runs the standard deviation is rough, so also quote the range from `summary.csv` (`_min`, `_max`) when a gap is close.

## Scoring and the decision rule

```bash
python eval_harness.py score --csv ../dataset/NF-UNSW-NB15-V2.csv --split ../split_conn_disjoint.npz \
       --pred-dir ../predictions --out ../results --rule rule_default.json --reference single_stage_mlp
```

- Each method is scored on its own coverage and again on the flows every method covers. Use the common-coverage
  table whenever Suricata is in the comparison.
- `--benign-flows-per-day` sets the assumed volume for alerts per day (default 1,000,000, so 1M).
- The rule needs at least 3 seeds for the candidate and every alternative. With fewer it prints `INCOMPLETE`.
  It keeps `cascade_tt` only if its mean macro-F1 beats the best alternative by at least 0.01 and by more than twice
  the larger seed s.d., at no more benign alerts, and no more latency once timing exists.
- Matched operating points (recall at the same benign-alert budget) need `score` in the prediction files.

## Timing

Speed depends on the machine, so both tools use the same cores. Find the machine first:

```bash
nproc; lscpu | grep -E "Model name|^CPU\(s\)|Thread|Socket"; free -h | head -2
nvidia-smi --query-gpu=name,memory.total --format=csv      # skip if there is no GPU
uptime                                                      # the load average should be well below the thread count
```

Pick the cores once and use them for everything, for example 8: `taskset -c 0-7 ...` (no sudo needed). Run when nobody else is on the machine.

```bash
mkdir -p ~/NetSec-Project/timing
taskset -c 0-7 python time_methods.py --csv ../dataset/NF-UNSW-NB15-V2.csv --split ../split_conn_disjoint.npz \
    --artifacts ../artifacts --out ../timing/timing.csv --threads 8 --device cpu --check-predictions ../predictions
taskset -c 0-7 python time_methods.py ... --device cuda --out ../timing/timing_gpu.csv     # neural models on the GPU, report separately
taskset -c 0-7 bash time_suricata.sh 3
```

- `--check-predictions` first confirms each timed model gives the same predictions as the files the harness scored (it must say
  `timed models match the scored models`).
- Batch throughput uses `--threads`. Per-flow latency uses 1 thread (`--single-threads`), because one flow cannot use many.
- `latency_p95_ms` is the p95 on the slowest path: for a cascade, a flow that Stage 1 flags and Stage 2 then classifies.
- Feed `timing.csv` to the rule: `python eval_harness.py score ... --rule rule_default.json --timing ../timing/timing.csv`.
- Not included: turning packets into NetFlow features. Suricata's time includes packet parsing, so the two are not a like-for-like
  ratio. Report each in its own unit, and say this next to the numbers.
- The GPU path of `time_methods.py` has not been run (the build machine had no GPU). Run it once and check the output looks sensible.

## Tested, and not yet tested

The self-test passes on synthetic data. It recomputes recall, false positives, macro-F1, per-stage losses and
the label-noise split independently, and the harness matches notebook 02's own numbers exactly. Five deliberate bugs
were all caught. It has not run on the real 2.39M-row file yet, so the first real run is steps 1 to 3 above.
