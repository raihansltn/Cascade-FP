#!/usr/bin/env python3
"""Self-test for make_split.py, day_class_counts.py, export_legacy.py and eval_harness.py.

Builds a small synthetic copy of the project (same layout and file formats), runs every tool, and
re-computes the expected numbers independently with plain numpy/pandas. Run it before trusting the
harness on a new machine:    python tests/selftest.py
"""
import json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from sklearn.metrics import f1_score as _f1

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
sys.path.insert(0, str(HARNESS))
import eval_harness as H                                   # noqa: E402

PY = sys.executable
def run(args, check=True):
    r = subprocess.run([PY] + [str(a) for a in args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SystemExit(f"FAILED: {' '.join(map(str, args))}\n{r.stdout}\n{r.stderr}")
    return r

ok_count = 0
def ok(msg):
    global ok_count; ok_count += 1; print(f"  [ok] {msg}")

tmp = Path(tempfile.mkdtemp(prefix="harness_selftest_"))
root = tmp / "NetSec-Project"
run([HERE / "make_fixtures.py", root, 0])
csv, A = root / "dataset/NF-UNSW-NB15-V2.csv", root / "artifacts"
df = pd.read_csv(csv)
classes = sorted(df["Attack"].unique()); benign_idx = classes.index("Benign")
yt_all = pd.Categorical(df["Attack"], categories=classes).codes.astype(int)
att_all = (df["Label"] == 1).to_numpy()
touch_all = (df["IPV4_SRC_ADDR"].str.startswith("175.45.") | df["IPV4_DST_ADDR"].str.startswith("175.45.")).to_numpy()

print("1. shared split")
run([HARNESS / "make_split.py", "--csv", csv, "--out", tmp / "split.npz", "--seed", 42])
z = np.load(tmp / "split.npz"); tr, va, te = z["idx_train"], z["idx_val"], z["idx_test"]
assert len(np.unique(np.concatenate([tr, va, te]))) == len(df) == len(tr) + len(va) + len(te); ok("every row used exactly once")
a = df.IPV4_SRC_ADDR + ":" + df.L4_SRC_PORT.astype(str); b = df.IPV4_DST_ADDR + ":" + df.L4_DST_PORT.astype(str)
key = pd.Series(np.where(a <= b, a + "|" + b, b + "|" + a)) + "|" + df.PROTOCOL.astype(str)
assert not (set(key[tr]) & set(key[te])) and not (set(key[tr]) & set(key[va])) and not (set(key[va]) & set(key[te])); ok("no connection spans two splits")
share = np.bincount(yt_all[te], minlength=len(classes)) / np.bincount(yt_all, minlength=len(classes))
assert np.all(np.abs(share - 0.2) < 0.06); ok("every class has a test share near 20%")
run([HARNESS / "make_split.py", "--csv", csv, "--out", tmp / "split2.npz", "--seed", 42])
assert np.array_equal(np.load(tmp / "split2.npz")["idx_test"], te); ok("same seed gives the identical split")

print("2. cross-day class counts")
r = run([HARNESS / "day_class_counts.py", "--csv", csv, "--orig-dir", root / "dataset/CSV Files", "--out-prefix", tmp / "day", "--min-flows", 30])
t = pd.read_csv(tmp / "day_class_by_day.csv", index_col=0)
assert t.loc["Worms", "capture_0"] == 0 and t.loc["Worms", "capture_1"] > 0 and "Worms: capture_0" in r.stdout
assert (t[["capture_0", "capture_1", "unbridged"]].sum(axis=1) == t["total"]).all(); ok("day table adds up; the class missing on one day is flagged")

print("2b. cross-day split")
cap = np.load(tmp / "day_row_day.npz")["capture"]
for tr_c, te_c in [(0, 1), (1, 0)]:
    out_f = tmp / f"cd{tr_c}{te_c}.npz"
    run([HARNESS / "make_split.py", "--csv", csv, "--mode", "crossday", "--day-info", tmp / "day_row_day.npz",
         "--train-capture", tr_c, "--test-capture", te_c, "--out", out_f])
    z = np.load(out_f); a_tr, a_va, a_te = z["idx_train"], z["idx_val"], z["idx_test"]
    assert (cap[a_tr] == tr_c).all() and (cap[a_va] == tr_c).all() and (cap[a_te] == te_c).all()
    assert set(a_tr).isdisjoint(a_va) and set(a_tr).isdisjoint(a_te) and set(a_va).isdisjoint(a_te)
    assert not (set(key[a_tr]) & set(key[a_te])) and not (set(key[a_va]) & set(key[a_te])) and not (set(key[a_tr]) & set(key[a_va]))
    assert len(a_te) == int((cap == te_c).sum()) and (cap[np.concatenate([a_tr, a_va, a_te])] >= 0).all()
ok("cross-day: train/val rows are all from the training day, test rows all from the other day, no connection is shared, unbridged flows are excluded")
# a connection that appears on both days must be removed from the training side
cap2 = cap.copy(); multi = pd.Series(range(len(df))).groupby(key.to_numpy()).apply(list)
multi = [rows for rows in multi if len(rows) >= 2 and cap[rows[0]] == 0][:25]
for rows in multi: cap2[rows[0]], cap2[rows[1]] = 0, 1
np.savez(tmp / "day_shared.npz", capture=cap2)
r = run([HARNESS / "make_split.py", "--csv", csv, "--mode", "crossday", "--day-info", tmp / "day_shared.npz", "--train-capture", 0,
         "--test-capture", 1, "--out", tmp / "cdshared.npz"])
z = np.load(tmp / "cdshared.npz")
assert not (set(key[z["idx_train"]]) & set(key[z["idx_test"]])) and not (set(key[z["idx_val"]]) & set(key[z["idx_test"]]))
removed = json.loads(str(z["meta"]))["train_side_flows_removed_for_shared_connections"]
assert removed >= len(multi), (removed, len(multi))
ok(f"connections present on both days are removed from the training side ({removed} flows removed for {len(multi)} planted shared connections)")

print("3. harness reproduces numbers computed independently from the raw artifacts")
pred = tmp / "pred"; run([HARNESS / "export_legacy.py", "--artifacts", A, "--out", pred])
legacy = pred / "split_legacy.npz"
exp = {"single_stage_mlp": None}
base = np.load(A / "predictions.npz"); cp = np.load(A / "cascade_predictions.npz")
idx_test = np.load(A / "idx_test.npy")
res = tmp / "res"; run([HARNESS / "eval_harness.py", "score", "--csv", csv, "--split", legacy, "--pred-dir", pred, "--out", res])
pr = pd.read_csv(res / "per_run.csv").set_index("method")
yt, att, touch = yt_all[idx_test], att_all[idx_test], touch_all[idx_test]
flag = cp["flag_test"].astype(bool)
cases = {"single_stage_mlp": (base["all_preds"], None), "cascade_tt": (cp["cascade_pred"], flag),
         "cascade_calibrated": (cp["cascade_calibrated_pred"], flag)}
for name, (p, fl) in cases.items():
    a_ = p != benign_idx
    tp, fp = (a_ & att).sum(), (a_ & ~att).sum(); fn, tn = (~a_ & att).sum(), (~a_ & ~att).sum()
    want = {"attack_recall": tp / (tp + fn), "FPR": fp / (fp + tn), "precision": tp / (tp + fp), "FP_count": fp,
            "macro_F1": f1_score(yt, p, average="macro", zero_division=0),
            "FP_on_attacker_range": (a_ & ~att & touch).sum(), "FPR_other_benign": (a_ & ~att & ~touch).sum() / (~att & ~touch).sum()}
    if fl is not None:
        want |= {"attacks_lost_stage1": (att & ~fl).sum(), "attacks_lost_stage2": (att & fl & ~a_).sum(), "flagged_fraction": fl.mean()}
    for k, v in want.items():
        assert abs(pr.loc[name, k] - v) < 1e-10, (name, k, pr.loc[name, k], v)
ok("recall, FPR, precision, FP count, macro-F1, per-stage losses and label-noise split match for 3 methods")
s1 = pr.loc["stage1_rf"]; assert s1["FP_count"] == ((flag) & ~att).sum() and abs(s1["attack_recall"] - flag[att].mean()) < 1e-12; ok("Stage-1-only run matches")
cm = pd.read_csv(res / "confusion/cascade_tt__seed0.csv", index_col=0)
assert (cm.to_numpy() == pd.crosstab(yt, cp["cascade_pred"]).reindex(index=range(len(classes)), columns=range(len(classes)), fill_value=0).to_numpy()).all(); ok("confusion matrix matches")

print("4. several seeds -> mean and s.d.")
rng = np.random.default_rng(1)
for sd in (1, 2):
    p = cp["cascade_pred"].copy(); idx = rng.choice(len(p), 150, replace=False); p[idx] = rng.integers(0, len(classes), 150)
    np.savez(pred / f"cascade_tt__seed{sd}.npz", row_id=idx_test, y_pred=p, class_names=np.array(classes_ := json.load(open(A / 'label_classes.json'))), flagged=flag)
run([HARNESS / "eval_harness.py", "score", "--csv", csv, "--split", legacy, "--pred-dir", pred, "--out", res])
pr = pd.read_csv(res / "per_run.csv"); sm = pd.read_csv(res / "summary.csv", index_col=0)
vals = pr[pr.method == "cascade_tt"]["macro_F1"].to_numpy()
assert len(vals) == 3 and abs(sm.loc["cascade_tt", "macro_F1_mean"] - vals.mean()) < 1e-12 and abs(sm.loc["cascade_tt", "macro_F1_sd"] - vals.std(ddof=1)) < 1e-12
ok("3 seeds aggregate to the same mean and sample s.d. as numpy")

print("4b. macro-F1 over the main classes, and the slide table")
r = run([HARNESS / "eval_harness.py", "score", "--csv", csv, "--split", legacy, "--pred-dir", pred, "--out", res, "--macro-exclude", "Worms", "Analysis", "Backdoor"])
prm = pd.read_csv(res / "per_run.csv").set_index(["method", "seed"])
keep = [i for i, c in enumerate(classes) if c not in ("Worms", "Analysis", "Backdoor")]
p0 = cp["cascade_pred"]; present = [k for k in keep if k in set(yt) | set(p0)]
assert abs(prm.loc[("cascade_tt", 0), "macro_F1_main"] - _f1(yt, p0, labels=present, average="macro", zero_division=0)) < 1e-12
sl = pd.read_csv(res / "summary_slides.csv").set_index("method")
mean_f1 = pr[pr.method == "cascade_tt"]["macro_F1"].mean(); sd_f1 = pr[pr.method == "cascade_tt"]["macro_F1"].std(ddof=1)
assert sl.loc["cascade_tt", "macro_F1"] == f"{mean_f1:.3f} ({sd_f1:.3f})" and sl.loc["cascade_tt", "runs"] == 3
ok("macro-F1 over the chosen classes matches an independent calculation, and the slide table shows 'mean (s.d.)' over 3 runs")

print("5. partial coverage (a method that only covers some flows, like Suricata)")
cov = rng.random(len(idx_test)) < 0.8; al = (rng.random(len(idx_test)) < 0.06) & cov
np.savez(pred / "suricata_test__seed0.npz", row_id=idx_test, alert=al, covered=cov)
run([HARNESS / "eval_harness.py", "score", "--csv", csv, "--split", legacy, "--pred-dir", pred, "--out", res])
cc = pd.read_csv(res / "common_coverage_per_run.csv").set_index(["method", "seed"])
for name, p in [("single_stage_mlp", base["all_preds"])]:
    a_ = (p != benign_idx)[cov]; at = att[cov]
    assert cc.loc[(name, 0), "n_flows"] == cov.sum() and cc.loc[(name, 0), "FP_count"] == (a_ & ~at).sum()
    assert abs(cc.loc[(name, 0), "attack_recall"] - (a_ & at).sum() / at.sum()) < 1e-12
sur = pd.read_csv(res / "per_run.csv").set_index("method").loc["suricata_test"]
assert sur["n_flows"] == cov.sum() and sur["FP_count"] == (al & ~att).sum() and abs(sur["attack_recall"] - (al & att).sum() / att[cov].sum()) < 1e-12
ok("every method is re-scored on the same covered flows; the partial method is scored only where it has a decision")

print("6. matched operating points against brute force")
mop = pd.read_csv(res / "matched_operating_points.csv"); r1 = mop[(mop.method == "stage1_rf") & mop.operating_point.str.startswith("FPR")]
sc = cp["p_attack_test"][cov]; at = att[cov]; bs = sc[~at]
for _, row in r1.iterrows():
    k = row["benign_alert_budget"]; assert row["benign_alerts"] <= k
    best = max(((sc[at] > thr).mean() for thr in np.unique(sc) if (bs > thr).sum() <= k), default=0.0)
    best = max(best, (sc[at] > -np.inf).mean() if k >= len(bs) else 0.0)
    assert abs(row["attack_recall"] - best) < 1e-12, (row.to_dict(), best)
ok("recall at each benign-alert budget equals the best achievable by scanning every threshold; alerts never exceed the budget")

print("7. decision rule")
def rows(method, vals, alerts):
    return [{"method": method, "seed": i, "macro_F1": v, "FP_count": alerts} for i, v in enumerate(vals)]
rule = {"candidate": "tt", "alternatives": ["noattn", "wide"], "min_gain": 0.01, "sd_multiple": 2.0, "min_seeds": 3}
def verdict(cand, alt, wide=(0.50, 0.50, 0.50), timing=None):
    d = pd.DataFrame(rows("tt", *cand) + rows("noattn", *alt) + rows("wide", wide, 700)); return H.apply_rule(d, rule, timing)
assert "VERDICT: KEEP" in verdict(([0.640, 0.642, 0.641], 450), ([0.600, 0.601, 0.599], 470)); ok("clear win at fewer alerts -> KEEP")
assert "SWAP to noattn" in verdict(([0.602, 0.603, 0.601], 450), ([0.600, 0.601, 0.599], 470)); ok("gain below 0.01 -> SWAP")
assert "SWAP to noattn" in verdict(([0.60, 0.62, 0.58], 450), ([0.585, 0.59, 0.58], 470)); ok("gain not above 2 s.d. -> SWAP")
assert "SWAP to noattn" in verdict(([0.640, 0.642, 0.641], 500), ([0.600, 0.601, 0.599], 470)); ok("more benign alerts -> SWAP")
assert "INCOMPLETE" in H.apply_rule(pd.DataFrame(rows("tt", [0.6, 0.6], 1) + rows("noattn", [0.5] * 3, 1) + rows("wide", [0.5] * 3, 1)), rule, None); ok("fewer than 3 seeds -> INCOMPLETE")
tm = pd.DataFrame({"method": ["tt", "noattn"], "latency_p95_ms": [12.0, 6.0]})
assert "SWAP to noattn" in verdict(([0.640, 0.642, 0.641], 450), ([0.600, 0.601, 0.599], 470), timing=tm); ok("slower than the alternative -> SWAP")
old = verdict(([0.598, 0.591, 0.580], 476), ([0.607, 0.608, 0.602], 480)); assert "SWAP to noattn" in old; ok("today's data (0.590 vs 0.606) -> SWAP, as in the dry run")

print("8. the harness refuses bad input")
def expect_fail(fn, text):
    d = tmp / "bad"; d.mkdir(exist_ok=True)
    for f in d.glob("*.npz"): f.unlink()
    fn(d); r = run([HARNESS / "eval_harness.py", "score", "--csv", csv, "--split", legacy, "--pred-dir", d, "--out", tmp / "badres"], check=False)
    assert r.returncode != 0 and text in (r.stdout + r.stderr), (text, r.stdout[-300:], r.stderr[-300:])
expect_fail(lambda d: np.savez(d / "m__seed0.npz", row_id=idx_test[:-1], y_pred=base["all_preds"][:-1]), "rows do not match the split")
expect_fail(lambda d: np.savez(d / "m__seed0.npz", row_id=idx_test + 1, y_pred=base["all_preds"]), "rows do not match the split")
expect_fail(lambda d: np.savez(d / "m__seed0.npz", row_id=idx_test, y_pred=base["all_preds"], class_names=np.array(["x"] * len(classes))), "unknown class names")
expect_fail(lambda d: np.savez(d / "m__seed0.npz", row_id=idx_test), "needs 'y_pred' or 'alert'")
expect_fail(lambda d: np.savez(d / "m__seed0.npz", row_id=idx_test, y_pred=base["all_preds"], score=np.where(np.arange(len(idx_test)) % 7 == 0, np.nan, 0.5)), "contains NaN")
ok("missing rows, wrong rows, unknown class names, missing predictions and NaN scores are all rejected")
d = tmp / "tied"; d.mkdir(exist_ok=True)
for f in d.glob("*.npz"): f.unlink()
np.savez(d / "sat__seed0.npz", row_id=idx_test, y_pred=base["all_preds"], score=np.ones(len(idx_test)))
r = run([HARNESS / "eval_harness.py", "score", "--csv", csv, "--split", legacy, "--pred-dir", d, "--out", tmp / "tiedres", "--fpr-targets", 0.05])
assert "WARNING" in r.stdout and "saturated" in r.stdout
ok("saturated scores (all equal) trigger a warning about the matched operating points")

print("9. reproduction check against expected numbers")
want = {"tolerance": 1e-9, "checks": [{"method": "single_stage_mlp", "metric": "FP_count", "value": float(pr.set_index('method').loc['single_stage_mlp', 'FP_count'])},
                                       {"method": "cascade_tt", "seed": 0, "metric": "macro_F1", "value": float(pr[(pr.method == 'cascade_tt') & (pr.seed == 0)].macro_F1.iloc[0])}]}
json.dump(want, open(tmp / "exp_ok.json", "w")); r = run([HARNESS / "eval_harness.py", "score", "--csv", csv, "--split", legacy, "--pred-dir", pred, "--out", res, "--expected", tmp / "exp_ok.json"])
assert "ALL PASS" in r.stdout
want["checks"][0]["value"] += 1; json.dump(want, open(tmp / "exp_bad.json", "w"))
r = run([HARNESS / "eval_harness.py", "score", "--csv", csv, "--split", legacy, "--pred-dir", pred, "--out", res, "--expected", tmp / "exp_bad.json"], check=False)
assert r.returncode == 1 and "1 FAILED" in r.stdout; ok("matching numbers pass; a wrong number fails with exit code 1")

print(f"\nALL {ok_count} CHECKS PASSED")
