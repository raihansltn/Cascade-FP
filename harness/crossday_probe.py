#!/usr/bin/env python3
"""Quick probe: how much does performance change when the split is by capture day instead of by connection?

Trains the same Random Forest three ways on the SAME population (flows that have a known capture day):
  1. connection-disjoint split (the shared split file)         <- reference
  2. train on capture 0, test on capture 1
  3. train on capture 1, test on capture 0
Every experiment trains on at most --max-train rows (all attack flows kept, benign flows sampled), so the
differences come from the split, not from the amount of training data. This is a diagnostic, not a final result.

    python crossday_probe.py --csv ../dataset/NF-UNSW-NB15-V2.csv --split ../split_conn_disjoint.npz \
        --day-info ../day_info_row_day.npz --features ../artifacts/feature_cols.json [--multiclass]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score


def pick_training_rows(rows, y_attack, max_train, rng):
    """Keep every attack row (up to max_train) and fill the rest with randomly sampled benign rows."""
    att, ben = rows[y_attack[rows]], rows[~y_attack[rows]]
    if len(att) >= max_train:
        return np.sort(rng.choice(att, max_train, replace=False))
    ben = rng.choice(ben, min(len(ben), max_train - len(att)), replace=False)
    return np.sort(np.concatenate([att, ben]))


def recall_at_fpr(score, is_attack, fpr):
    benign = np.sort(score[~is_attack])[::-1]
    k = int(np.floor(fpr * len(benign)))
    thr = benign[k] if k < len(benign) else -np.inf
    return float((score[is_attack] > thr).mean())


def run_experiment(name, X, y_cls, y_att, train_rows, test_rows, max_train, multiclass, classes, min_test, seed):
    rng = np.random.default_rng(seed)
    tr = pick_training_rows(train_rows, y_att, max_train, rng)
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    rf.fit(X[tr], y_att[tr].astype(int))
    p = rf.predict_proba(X[test_rows])[:, 1]
    at = y_att[test_rows]
    out = {"experiment": name, "n_train": len(tr), "train_attack_%": 100 * y_att[tr].mean(), "n_test": len(test_rows),
           "test_attack_%": 100 * at.mean(), "AUC": roc_auc_score(at, p),
           "recall@FPR0.1%": recall_at_fpr(p, at, 1e-3), "recall@FPR0.01%": recall_at_fpr(p, at, 1e-4),
           "recall@0.5": float((p[at] >= 0.5).mean()), "FPR@0.5": float((p[~at] >= 0.5).mean())}
    per_class = None
    if multiclass:
        rf2 = RandomForestClassifier(n_estimators=60, max_depth=18, min_samples_leaf=3, n_jobs=-1, random_state=seed)
        rf2.fit(X[tr], y_cls[tr])
        pred = rf2.predict(X[test_rows])
        yt = y_cls[test_rows]
        support = np.bincount(yt, minlength=len(classes))
        keep = np.flatnonzero(support >= min_test)
        out["macro_F1(classes>=%d)" % min_test] = f1_score(yt, pred, labels=keep, average="macro", zero_division=0)
        per_class = pd.DataFrame({"test_flows": support, "recall_%": [100 * ((pred == yt) & (yt == c)).sum() / support[c] if support[c] else np.nan
                                                                      for c in range(len(classes))]}, index=classes)
    print(f"  {name}: trained in {time.time()-t0:.0f}s")
    return out, per_class


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--day-info", required=True); ap.add_argument("--features", required=True)
    ap.add_argument("--max-train", type=int, default=600_000)
    ap.add_argument("--multiclass", action="store_true")
    ap.add_argument("--min-test-flows", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    feats = json.load(open(Path(a.features).expanduser()))
    head = pd.read_csv(Path(a.csv).expanduser(), nrows=0).columns
    attack_col = next(c for c in head if c.lower() in ("attack", "attack_cat"))
    label_col = next(c for c in head if c.lower() == "label")
    df = pd.read_csv(Path(a.csv).expanduser(), usecols=feats + [attack_col, label_col], low_memory=False)
    X = df[feats].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float32)
    classes = sorted(df[attack_col].astype(str).unique())
    y_cls = pd.Categorical(df[attack_col].astype(str), categories=classes).codes.astype(np.int64)
    y_att = (df[label_col] == 1).to_numpy()
    cap = np.load(Path(a.day_info).expanduser())["capture"]
    sp = np.load(Path(a.split).expanduser())
    assert len(cap) == len(df), "day-info file does not match this CSV"
    bridged = cap >= 0
    print(f"{len(df):,} flows | {bridged.sum():,} have a known capture day ({bridged.mean():.1%}); "
          f"captures: {sorted(set(cap[bridged].tolist()))}")
    rows = np.arange(len(df))
    exps = [("connection-disjoint split", sp["idx_train"][bridged[sp["idx_train"]]], sp["idx_test"][bridged[sp["idx_test"]]]),
            ("train capture 0 -> test capture 1", rows[cap == 0], rows[cap == 1]),
            ("train capture 1 -> test capture 0", rows[cap == 1], rows[cap == 0])]
    results, pcs = [], {}
    for name, tr, te in exps:
        assert len(np.intersect1d(tr, te)) == 0, f"{name}: a row is in both train and test"
        assert bridged[tr].all() and bridged[te].all(), f"{name}: rows without a known day slipped in"
        r, pc = run_experiment(name, X, y_cls, y_att, tr, te, a.max_train, a.multiclass, classes, a.min_test_flows, a.seed)
        results.append(r); pcs[name] = pc
    res = pd.DataFrame(results).set_index("experiment")
    print("\nSame model, three ways of splitting the same flows (flows with a known capture day only):")
    print(res.to_string(float_format=lambda v: f"{v:.4f}" if abs(v) < 10 else f"{v:,.1f}"))
    if a.multiclass:
        t = pd.concat({k: v["recall_%"] for k, v in pcs.items()}, axis=1).round(1)
        t.insert(0, "n_test(conn)", list(pcs["connection-disjoint split"]["test_flows"]))
        t["n_test(0->1)"] = list(pcs["train capture 0 -> test capture 1"]["test_flows"])
        t["n_test(1->0)"] = list(pcs["train capture 1 -> test capture 0"]["test_flows"])
        print("\nPer-class recall (%) by experiment; classes with few test flows are noisy:")
        print(t.to_string())
    print("\nReading it: AUC and recall at a fixed false-positive rate do not depend on how common attacks are, so compare those.")
    print("A large drop from the first row to the last two is what the connection-disjoint split still lets through.")


if __name__ == "__main__":
    main()
