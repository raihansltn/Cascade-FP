#!/usr/bin/env python3
"""Evaluation harness: scores every method on the same flows, the same way.

    python eval_harness.py score --csv NF-UNSW-NB15-V2.csv --split split_conn_disjoint.npz \
        --pred-dir predictions/ --out results/ [--rule rule.json] [--expected expected.json]

The harness owns the split and the labels. Methods only supply predictions, so nobody can score
on different flows or with a different definition of a false positive.

Prediction file, one per method and seed, named  <method>__seed<k>.npz  with arrays:
    row_id       int   (N,)  CSV row positions; must be EXACTLY the split's rows (any order)
    y_pred       int   (N,)  predicted class index                         [multiclass methods]
    class_names  str   (C,)  names for y_pred's indices                    [optional, recommended]
    alert        bool  (N,)  the method raised an alert (default: y_pred != Benign)
    score        float (N,)  attack score, higher = more attack-like       [for matched operating points]
    flagged      bool  (N,)  cascade: the flow was sent to Stage 2         [for per-stage loss accounting]
    covered      bool  (N,)  the method has a decision for this row        [e.g. Suricata: bridged flows only]
Binary-only methods (Suricata) supply `alert` and `covered` and no `y_pred`.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

PRED_NAME = re.compile(r"^(?P<method>.+)__seed(?P<seed>\d+)\.npz$")
METRICS = ["macro_F1", "macro_F1_main", "accuracy", "attack_recall", "FPR", "precision", "binary_F1", "FP_count",
           "alerts_per_10k_benign", "alerts_per_day", "flagged_fraction", "attacks_lost_stage1",
           "attacks_lost_stage2", "FPR_other_benign", "FP_on_attacker_range"]
DEFAULT_FPR_TARGETS = [0.0005, 0.001, 0.002]


# ------------------------------------------------------------------ loading
def _find(columns, candidates, required=True):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    if required:
        raise ValueError(f"None of {candidates} found in CSV columns")
    return None


def load_truth(csv_path, attacker_prefixes):
    csv_path = Path(csv_path).expanduser()
    head = pd.read_csv(csv_path, nrows=0).columns
    attack_col = _find(head, ["Attack", "attack_cat", "attack"])
    label_col = _find(head, ["Label", "label"])
    src_col = _find(head, ["IPV4_SRC_ADDR"], required=False)
    dst_col = _find(head, ["IPV4_DST_ADDR"], required=False)
    use = [c for c in [attack_col, label_col, src_col, dst_col] if c]
    df = pd.read_csv(csv_path, usecols=use, low_memory=False)
    classes = sorted(df[attack_col].astype(str).unique())
    benign_name = df.loc[df[label_col] == 0, attack_col].astype(str).mode().iloc[0]
    y_true = pd.Categorical(df[attack_col].astype(str), categories=classes).codes.astype(np.int16)
    touch = None
    if src_col and dst_col and attacker_prefixes:
        pat = "^(?:" + "|".join(re.escape(p) for p in attacker_prefixes) + ")"
        touch = (df[src_col].astype(str).str.match(pat) | df[dst_col].astype(str).str.match(pat)).to_numpy()
    return {"classes": classes, "benign_idx": classes.index(benign_name), "y_true": y_true,
            "is_attack": (df[label_col].to_numpy() == 1), "touch": touch, "n_rows": len(df)}


def load_split(path, name):
    z = np.load(Path(path).expanduser(), allow_pickle=False)
    key = f"idx_{name}"
    if key not in z.files or len(z[key]) == 0:
        raise ValueError(f"split file has no rows for '{name}' (arrays: {z.files})")
    ids = np.sort(z[key].astype(np.int64))
    if len(np.unique(ids)) != len(ids):
        raise ValueError("split contains duplicate row ids")
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return ids, meta


class Run:
    def __init__(self, method, seed, y_pred, alert, score, flagged, covered, path):
        self.method, self.seed, self.y_pred, self.alert = method, seed, y_pred, alert
        self.score, self.flagged, self.covered, self.path = score, flagged, covered, path

    @property
    def name(self):
        return f"{self.method}__seed{self.seed}"


def load_runs(pred_dir, truth, ids):
    classes, benign_idx = truth["classes"], truth["benign_idx"]
    runs, seen = [], set()
    for p in sorted(Path(pred_dir).expanduser().glob("*.npz")):
        if p.name.startswith("split"):
            continue                                  # a split file stored next to the predictions
        mt = PRED_NAME.match(p.name)
        if not mt:
            print(f"  skipping {p.name}: name must look like <method>__seed<k>.npz")
            continue
        method, seed = mt.group("method"), int(mt.group("seed"))
        if (method, seed) in seen:
            raise ValueError(f"duplicate run {method} seed {seed}")
        seen.add((method, seed))
        z = np.load(p, allow_pickle=False)
        if "row_id" not in z.files:
            raise ValueError(f"{p.name}: missing 'row_id'")
        rid = z["row_id"].astype(np.int64)
        if len(rid) != len(ids) or not np.array_equal(np.sort(rid), ids):
            missing, extra = np.setdiff1d(ids, rid), np.setdiff1d(rid, ids)
            raise ValueError(f"{p.name}: rows do not match the split ({len(rid)} rows given, {len(ids)} expected; "
                             f"{len(missing)} missing, {len(extra)} extra). Every method must predict exactly the "
                             f"split's rows.")
        pos = np.searchsorted(ids, rid)

        def align(arr, dtype):
            out = np.empty(len(ids), dtype=dtype)
            out[pos] = np.asarray(arr).astype(dtype)
            return out

        y_pred = None
        if "y_pred" in z.files:
            yp = z["y_pred"].astype(np.int64)
            if "class_names" in z.files:
                names = [str(x) for x in z["class_names"]]
                unknown = sorted(set(names) - set(classes))
                if unknown:
                    raise ValueError(f"{p.name}: unknown class names {unknown}")
                yp = np.array([classes.index(n) for n in names], dtype=np.int64)[yp]
            if yp.min() < 0 or yp.max() >= len(classes):
                raise ValueError(f"{p.name}: y_pred outside 0..{len(classes)-1}")
            y_pred = align(yp, np.int16)
        if "alert" in z.files:
            alert = align(z["alert"], bool)
        elif y_pred is not None:
            alert = y_pred != benign_idx
        else:
            raise ValueError(f"{p.name}: needs 'y_pred' or 'alert'")
        score = align(z["score"], float) if "score" in z.files else None
        if score is not None and not np.isfinite(score).all():
            raise ValueError(f"{p.name}: 'score' contains NaN or infinite values. A model that outputs these has failed; "
                             f"fix the model instead of scoring it.")
        runs.append(Run(method, seed, y_pred, alert,
                        score,
                        align(z["flagged"], bool) if "flagged" in z.files else None,
                        align(z["covered"], bool) if "covered" in z.files else np.ones(len(ids), dtype=bool), p))
    return runs


# ------------------------------------------------------------------ metrics
def evaluate(run, yt, att, touch, mask, benign_idx, n_classes, flows_per_day, main_labels=None):
    m = mask & run.covered
    a, at = run.alert[m], att[m]
    tp, fp = int((a & at).sum()), int((a & ~at).sum())
    fn, tn = int((~a & at).sum()), int((~a & ~at).sum())
    n_benign = max(fp + tn, 1)
    rec, fpr = tp / max(tp + fn, 1), fp / n_benign
    prec = tp / max(tp + fp, 1)
    out = {"method": run.method, "seed": run.seed, "n_flows": int(m.sum()), "n_attack": int(at.sum()),
           "attack_recall": rec, "FPR": fpr, "precision": prec,
           "binary_F1": 2 * prec * rec / max(prec + rec, 1e-12), "FP_count": fp,
           "alerts_per_10k_benign": 1e4 * fpr, "alerts_per_day": fpr * flows_per_day}
    per_class = confusion = None
    if run.y_pred is not None:
        yp = run.y_pred[m]
        out["macro_F1"] = f1_score(yt[m], yp, average="macro", zero_division=0)
        out["accuracy"] = float((yt[m] == yp).mean())
        if main_labels is not None:
            present = set(yt[m].tolist()) | set(yp.tolist())
            keep = [c for c in main_labels if c in present]
            out["macro_F1_main"] = f1_score(yt[m], yp, labels=keep, average="macro", zero_division=0)
        p, r, f, s = precision_recall_fscore_support(yt[m], yp, labels=list(range(n_classes)), zero_division=0)
        per_class = pd.DataFrame({"method": run.method, "seed": run.seed, "class_id": range(n_classes),
                                  "support": s, "recall": r, "precision": p, "F1": f})
        confusion = pd.crosstab(pd.Series(yt[m], name="true"), pd.Series(yp, name="predicted")) \
            .reindex(index=range(n_classes), columns=range(n_classes), fill_value=0)
    if run.flagged is not None:
        fl = run.flagged[m]
        out["flagged_fraction"] = float(fl.mean())
        out["attacks_lost_stage1"] = int((at & ~fl).sum())
        out["attacks_lost_stage2"] = int((at & fl & ~a).sum())
    if touch is not None:
        t = touch[m]
        out["FP_on_attacker_range"] = int((a & ~at & t).sum())
        out["FPR_other_benign"] = float((a & ~at & ~t).sum() / max((~at & ~t).sum(), 1))
    return out, per_class, confusion


def mean_sd(df, cols):
    g = df.groupby("method")
    out = g.size().rename("n_seeds").to_frame()
    for c in cols:
        if c in df.columns and df[c].notna().any():
            out[f"{c}_mean"] = g[c].mean()
            out[f"{c}_sd"] = g[c].std(ddof=1)
            out[f"{c}_min"] = g[c].min()
            out[f"{c}_max"] = g[c].max()
    return out


def matched_operating_points(runs, att, mask, fpr_targets, reference_alerts=None):
    """Recall at a fixed benign-alert budget. alerts = benign flows with score > threshold (never above the budget)."""
    rows = []
    for r in runs:
        if r.score is None:
            continue
        m = mask & r.covered
        sc, at = r.score[m], att[m]
        benign_scores = np.sort(sc[~at])[::-1]
        budgets = [("FPR=%.4f" % t, int(np.floor(t * len(benign_scores)))) for t in fpr_targets]
        if reference_alerts is not None:
            budgets.append(("alerts=%d (reference)" % reference_alerts, int(reference_alerts)))
        for label, k in budgets:
            thr = benign_scores[k] if k < len(benign_scores) else -np.inf
            alerts = int((benign_scores > thr).sum())
            rows.append({"method": r.method, "seed": r.seed, "operating_point": label, "benign_alert_budget": k,
                         "benign_alerts": alerts, "attack_recall": float((sc[at] > thr).mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ decision rule
def apply_rule(per_run, rule, timing):
    metric, alert_metric = rule.get("metric", "macro_F1"), rule.get("alert_metric", "FP_count")
    min_gain, sd_mult = rule.get("min_gain", 0.01), rule.get("sd_multiple", 2.0)
    min_seeds, tol = rule.get("min_seeds", 3), rule.get("alert_tolerance", 0)
    lat_col = rule.get("latency_metric", "latency_p95_ms")
    lines = ["DECISION RULE (fixed before the reruns)",
             f"  keep '{rule['candidate']}' only if its mean {metric} beats the best alternative by at least {min_gain} "
             f"and by more than {sd_mult} x the larger seed s.d., at no more benign alerts ({alert_metric}) and no more latency."]

    def stats(name):
        d = per_run[per_run["method"] == name]
        lat = None
        if timing is not None and name in set(timing["method"]) and lat_col in timing.columns:
            lat = float(timing.loc[timing["method"] == name, lat_col].iloc[0])
        return {"n": len(d), "mean": d[metric].mean() if len(d) else np.nan,
                "sd": d[metric].std(ddof=1) if len(d) > 1 else np.nan,
                "alerts": d[alert_metric].mean() if len(d) else np.nan, "lat": lat}

    names = [rule["candidate"]] + list(rule["alternatives"])
    st = {n: stats(n) for n in names}
    for n in names:
        s = st[n]
        lines.append(f"  {n:<24} seeds={s['n']}  {metric}={s['mean']:.4f} +/- {s['sd']:.4f}  {alert_metric}={s['alerts']:.1f}  "
                     f"latency={'%.2f' % s['lat'] if s['lat'] is not None else 'not measured'}")
    problems = [f"{n}: no runs" for n in names if st[n]["n"] == 0] + \
               [f"{n}: {st[n]['n']} seed(s), the rule needs {min_seeds}" for n in names if 0 < st[n]["n"] < min_seeds]
    if problems:
        lines += ["  VERDICT: INCOMPLETE", *[f"    - {p}" for p in problems]]
        return "\n".join(lines)

    alts = {n: st[n] for n in rule["alternatives"]}
    best = max(alts, key=lambda n: (round(alts[n]["mean"], 3), -(alts[n]["lat"] if alts[n]["lat"] is not None else alts[n]["alerts"])))
    c, b = st[rule["candidate"]], alts[best]
    gain, need_sd = c["mean"] - b["mean"], sd_mult * max(c["sd"], b["sd"])
    ok_gain = gain >= min_gain and gain > need_sd
    ok_alerts = c["alerts"] <= b["alerts"] + tol
    ok_lat = None if (c["lat"] is None or b["lat"] is None) else c["lat"] <= b["lat"]
    lines.append(f"  best alternative: {best}")
    lines.append(f"  gain {gain:+.4f} (needs >= {min_gain} and > {need_sd:.4f}): {'PASS' if ok_gain else 'FAIL'}")
    lines.append(f"  {alert_metric}: candidate {c['alerts']:.1f} vs {b['alerts']:.1f}: {'PASS' if ok_alerts else 'FAIL'}")
    lines.append("  latency: " + ("pending (not measured)" if ok_lat is None else f"candidate {c['lat']:.2f} vs {b['lat']:.2f}: {'PASS' if ok_lat else 'FAIL'}"))
    if ok_gain and ok_alerts and ok_lat is not False:
        lines.append("  VERDICT: KEEP" + (" (latency still to be checked)" if ok_lat is None else ""))
    else:
        lines.append(f"  VERDICT: SWAP to {best}")
    return "\n".join(lines)


# ------------------------------------------------------------------ expected-number check
def check_expected(spec, tables):
    tol_default, fails, lines = spec.get("tolerance", 1e-4), 0, []
    for chk in spec["checks"]:
        df = tables["common" if chk.get("view") == "common" and "common" in tables else "full"]
        d = df[df["method"] == chk["method"]]
        if "seed" in chk:
            d = d[d["seed"] == chk["seed"]]
        if d.empty or chk["metric"] not in d.columns or pd.isna(d[chk["metric"]].iloc[0]):
            lines.append(f"  FAIL  {chk['method']} {chk['metric']}: not found"); fails += 1; continue
        got, want, tol = float(d[chk["metric"]].iloc[0]), float(chk["value"]), float(chk.get("tol", tol_default))
        ok = abs(got - want) <= tol
        fails += (not ok)
        lines.append(f"  {'PASS' if ok else 'FAIL'}  {chk['method']:<26} {chk['metric']:<22} got {got:.6g}  expected {want:.6g}")
    return lines, fails


# ------------------------------------------------------------------ main
def fmt(v, kind):
    if pd.isna(v):
        return "n/a"
    return {"pct": f"{100*v:.2f}%", "f": f"{v:.4f}", "n": f"{v:,.1f}", "i": f"{v:,.0f}"}[kind]


def print_summary(title, summ):
    cols = [("macro_F1", "f"), ("macro_F1_main", "f"), ("attack_recall", "pct"), ("FPR", "pct"), ("FP_count", "i"), ("alerts_per_10k_benign", "n"),
            ("flagged_fraction", "pct"), ("attacks_lost_stage1", "i"), ("attacks_lost_stage2", "i")]
    rows = []
    for method, r in summ.iterrows():
        row = {"method": method, "seeds": int(r["n_seeds"])}
        for c, kind in cols:
            if f"{c}_mean" in r and not pd.isna(r[f"{c}_mean"]):
                sd = r.get(f"{c}_sd", np.nan)
                row[c] = fmt(r[f"{c}_mean"], kind) + ("" if pd.isna(sd) or r["n_seeds"] < 2 else f" +/- {fmt(sd, kind)}")
            else:
                row[c] = "n/a"
        rows.append(row)
    print(f"\n{title}")
    print(pd.DataFrame(rows).to_string(index=False))


def write_slides_table(summ, timing_path, path):
    """One row per method, 'mean (s.d.)' text for the numbers a slide needs. Percentages are written without symbols in the header."""
    def ms(r, c, scale=1.0, dec=3):
        if f"{c}_mean" not in r or pd.isna(r[f"{c}_mean"]):
            return ""
        sd = r.get(f"{c}_sd", np.nan)
        txt = f"{scale * r[f'{c}_mean']:.{dec}f}"
        return txt if pd.isna(sd) or r["n_seeds"] < 2 else f"{txt} ({scale * sd:.{dec}f})"
    rows = []
    for method, r in summ.iterrows():
        rows.append({"method": method, "runs": int(r["n_seeds"]), "macro_F1": ms(r, "macro_F1"),
                     "macro_F1_main_classes": ms(r, "macro_F1_main"), "attack_recall_pct": ms(r, "attack_recall", 100, 1),
                     "false_alarms_per_10k_benign": ms(r, "alerts_per_10k_benign", 1, 1), "false_alarm_count": ms(r, "FP_count", 1, 0)})
    df = pd.DataFrame(rows)
    if timing_path:
        t = pd.read_csv(timing_path).set_index("method")
        df["flows_per_second"] = df["method"].map(lambda m: f"{t.loc[m, 'batch_flows_per_s']:,.0f}" if m in t.index else "")
        df["p95_latency_ms"] = df["method"].map(lambda m: f"{t.loc[m, 'latency_p95_ms']:.2f}" if m in t.index else "")
    df = df.drop(columns=[c for c in df.columns if (df[c] == "").all()])
    df.to_csv(path, index=False)


def cmd_score(a):
    truth = load_truth(a.csv, a.attacker_prefix)
    ids, meta = load_split(a.split, a.split_name)
    runs = load_runs(a.pred_dir, truth, ids)
    if not runs:
        sys.exit("No prediction files found.")
    n, C = len(ids), len(truth["classes"])
    yt, att = truth["y_true"][ids], truth["is_attack"][ids]
    touch = truth["touch"][ids] if truth["touch"] is not None else None
    out = Path(a.out).expanduser(); (out / "confusion").mkdir(parents=True, exist_ok=True)
    print(f"Split '{a.split_name}': {n:,} flows ({int(att.sum()):,} attacks, {int((~att).sum()):,} benign) | "
          f"{len(runs)} runs from {len({r.method for r in runs})} methods")
    if meta:
        print(f"  split seed {meta.get('seed')}, created {meta.get('created_utc')}, csv sha256 {str(meta.get('csv_sha256'))[:12]}...")

    unknown = [c for c in a.macro_exclude if c not in truth["classes"]]
    if unknown:
        sys.exit(f"--macro-exclude: unknown class names {unknown}. Classes are: {truth['classes']}")
    main_labels = [i for i, c in enumerate(truth["classes"]) if c not in set(a.macro_exclude)] if a.macro_exclude else None
    if main_labels is not None:
        print(f"macro_F1_main is the macro-F1 over {len(main_labels)} classes, leaving out: {', '.join(a.macro_exclude)}")
    full = np.ones(n, dtype=bool)
    per_run, pcs = [], []
    for r in runs:
        row, pc, cm = evaluate(r, yt, att, touch, full, truth["benign_idx"], C, a.benign_flows_per_day, main_labels)
        per_run.append(row)
        if pc is not None:
            pcs.append(pc)
            cm.rename(index=dict(enumerate(truth["classes"])), columns=dict(enumerate(truth["classes"]))) \
                .to_csv(out / "confusion" / f"{r.name}.csv")
    per_run = pd.DataFrame(per_run)
    per_run.to_csv(out / "per_run.csv", index=False)
    summ = mean_sd(per_run, METRICS)
    summ.to_csv(out / "summary.csv")
    print_summary("SUMMARY on each method's own coverage (mean +/- s.d. over seeds)", summ)
    write_slides_table(summ, a.timing, out / "summary_slides.csv")

    tables = {"full": per_run}
    partial = any(not r.covered.all() for r in runs)
    common = np.logical_and.reduce([r.covered for r in runs]) if partial else full
    if partial:
        crow = [evaluate(r, yt, att, touch, common, truth["benign_idx"], C, a.benign_flows_per_day, main_labels)[0] for r in runs]
        cdf = pd.DataFrame(crow); cdf.to_csv(out / "common_coverage_per_run.csv", index=False)
        csum = mean_sd(cdf, METRICS); csum.to_csv(out / "common_coverage_summary.csv")
        tables["common"] = cdf
        print(f"\nSome methods do not cover every flow. Common coverage: {int(common.sum()):,} flows "
              f"({100*common.mean():.2f}% of the split), the same flows for every method.")
        print_summary("SUMMARY on the common-coverage flows (the like-for-like comparison with Suricata)", csum)

    if pcs:
        pc = pd.concat(pcs)
        pcs_summary = pc.groupby(["method", "class_id"]).agg(support=("support", "first"), recall=("recall", "mean"),
                                                             precision=("precision", "mean"), F1=("F1", "mean")).reset_index()
        pcs_summary["class"] = pcs_summary["class_id"].map(dict(enumerate(truth["classes"])))
        pcs_summary.to_csv(out / "per_class_summary.csv", index=False)
        wide = 100 * pcs_summary.pivot(index="class", columns="method", values="recall")
        wide.insert(0, "test_flows", pcs_summary.groupby("class")["support"].first().astype(int))
        print("\nPER-CLASS RECALL, % (mean over seeds; test_flows = how many flows of that class are in the test set; small counts are noisy)")
        print(wide.round(1).to_string())

    ref = None
    if a.reference:
        base = tables["common" if partial else "full"]
        rr = base[base["method"] == a.reference]
        ref = int(round(rr["FP_count"].mean())) if len(rr) else None
    mop = matched_operating_points(runs, att, common, a.fpr_targets, ref)
    if len(mop):
        mop.to_csv(out / "matched_operating_points.csv", index=False)
        tied = mop[(mop["benign_alert_budget"] >= 20) & (mop["benign_alerts"] < 0.5 * mop["benign_alert_budget"])]
        if len(tied):
            print("\nWARNING: for " + ", ".join(sorted(set(tied["method"]))) + " the matched operating points use far fewer benign alerts than the "
                  "budget. Many benign flows share the same score (saturated probabilities), so the recall shown there is not a real operating "
                  "point. Check that model before using its numbers.")
        agg = mop.groupby(["method", "operating_point"]).agg(seeds=("seed", "count"), benign_alerts=("benign_alerts", "mean"),
                                                             attack_recall=("attack_recall", "mean")).reset_index()
        agg["attack_recall"] = (100 * agg["attack_recall"]).round(2).astype(str) + "%"
        print("\nMATCHED OPERATING POINTS (recall at the same benign-alert budget; needs `score`)")
        print(agg.to_string(index=False))
    else:
        print("\nNo run supplied `score`, so matched operating points were skipped.")

    if a.rule:
        timing = pd.read_csv(a.timing) if a.timing else None
        text = apply_rule(per_run, json.load(open(Path(a.rule).expanduser())), timing)
        (out / "decision_rule.txt").write_text(text + "\n")
        print("\n" + text)

    code = 0
    if a.expected:
        lines, fails = check_expected(json.load(open(Path(a.expected).expanduser())), tables)
        print("\nREPRODUCTION CHECK against the expected numbers")
        print("\n".join(lines))
        print("  RESULT: " + ("ALL PASS, the harness reproduces the earlier numbers" if fails == 0 else f"{fails} FAILED"))
        code = 1 if fails else 0
    print(f"\nTables written to {out}/")
    sys.exit(code)


def cmd_time(_):
    print("Timing is done by two tools, run on the same machine, pinned to the same cores, when it is quiet:\n"
          "  taskset -c 0-7 python time_methods.py --csv ... --split ... --artifacts ... --out ../timing/timing.csv \\\n"
          "      --threads 8 --device cpu --check-predictions ../predictions\n"
          "  taskset -c 0-7 bash time_suricata.sh 3\n"
          "Then pass --timing ../timing/timing.csv to `eval_harness.py score` so the decision rule can read the latency.\n"
          "See README_harness.md, section Timing.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score every prediction file on the split")
    s.add_argument("--csv", required=True); s.add_argument("--split", required=True)
    s.add_argument("--split-name", default="test", choices=["train", "val", "test"])
    s.add_argument("--pred-dir", required=True); s.add_argument("--out", required=True)
    s.add_argument("--benign-flows-per-day", type=float, default=1_000_000, help="assumed volume for alerts/day")
    s.add_argument("--attacker-prefix", nargs="*", default=["175.45."], help="address prefixes of the attacker range")
    s.add_argument("--fpr-targets", nargs="*", type=float, default=DEFAULT_FPR_TARGETS)
    s.add_argument("--reference", help="method whose benign-alert count sets one matched operating point")
    s.add_argument("--macro-exclude", nargs="*", default=[], metavar="CLASS",
                   help="also report macro-F1 over the remaining classes (for example Worms Analysis Backdoor, which have too few flows "
                        "for a reliable cross-day number). The binary metrics still use every flow.")
    s.add_argument("--rule"); s.add_argument("--timing"); s.add_argument("--expected")
    s.set_defaults(func=cmd_score)
    t = sub.add_parser("time", help="how to time every method on one machine"); t.set_defaults(func=cmd_time)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
