#!/usr/bin/env python3
"""Build the shared train / validation / test split.

Every notebook and the evaluation harness use this one file, so all methods are trained and
scored on identical flows. Rows are grouped by connection (direction-independent 5-tuple), so a
connection never spans two splits. Within that constraint the split is stratified by attack class.

    python make_split.py --csv ~/NetSec-Project/dataset/NF-UNSW-NB15-V2.csv \
                         --out ~/NetSec-Project/split_conn_disjoint.npz

Cross-day (train on one capture day, test on the other; needs day_class_counts.py to have run):
    python make_split.py --csv ... --mode crossday --day-info ~/NetSec-Project/day_info_row_day.npz \
                         --train-capture 0 --test-capture 1 --out ~/NetSec-Project/split_day0to1.npz

Output (.npz): idx_train, idx_val, idx_test (row positions in the CSV, sorted) and meta (JSON text).
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold


def find_col(columns, candidates):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    raise ValueError(f"None of {candidates} found in CSV columns: {list(columns)}")


def connection_key(src_ip, src_port, dst_ip, dst_port, proto):
    """Direction-independent connection id: protocol + the two (ip:port) endpoints, sorted."""
    a = pd.Series(src_ip).astype(str) + ":" + pd.Series(src_port).astype(str)
    b = pd.Series(dst_ip).astype(str) + ":" + pd.Series(dst_port).astype(str)
    swap = a > b
    lo, hi = a.where(~swap, b), b.where(~swap, a)
    return (pd.Series(proto).astype(str) + "|" + lo + "|" + hi).to_numpy()


def held_out_fold(y, groups, n_folds, seed):
    """First fold of a stratified, group-aware K-fold. Returns (rest_indices, held_out_indices)."""
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rest, held = next(iter(sgkf.split(np.zeros(len(y)), y, groups)))
    return np.sort(rest), np.sort(held)


def sha256_of(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def prepare(df, attack_col, cols):
    port = lambda c: pd.to_numeric(df[c], errors="coerce").fillna(-1).astype("int64")
    key = connection_key(df[cols["src_ip"]], port(cols["src_port"]), df[cols["dst_ip"]],
                         port(cols["dst_port"]), df[cols["proto"]])
    groups, _ = pd.factorize(key)
    classes = sorted(df[attack_col].astype(str).unique())
    y = pd.Categorical(df[attack_col].astype(str), categories=classes).codes.astype(np.int64)
    return groups, classes, y


def build_crossday(df, attack_col, cols, cap, train_cap, test_cap, seed, val_folds):
    """Train on one capture day, test on the other. Flows without a known day are left out of every split.
    A connection that appears on both days is removed from the training side, so no connection spans train and test."""
    groups, classes, y = prepare(df, attack_col, cols)
    assert len(cap) == len(df), "the day-info file does not match this CSV"
    pool, idx_test = np.flatnonzero(cap == train_cap), np.flatnonzero(cap == test_cap)
    assert len(pool) and len(idx_test), "one of the captures has no flows"
    shared = np.isin(groups[pool], np.unique(groups[idx_test]))
    removed = int(shared.sum())
    pool = pool[~shared]
    rest, held = held_out_fold(y[pool], groups[pool], val_folds, seed)
    idx_train, idx_val = pool[rest], pool[held]
    g_tr, g_va, g_te = (set(groups[i]) for i in (idx_train, idx_val, idx_test))
    assert not (g_tr & g_va or g_tr & g_te or g_va & g_te), "a connection spans two splits"
    assert (cap[idx_train] == train_cap).all() and (cap[idx_val] == train_cap).all() and (cap[idx_test] == test_cap).all()
    return idx_train, idx_val, idx_test, classes, y, int(groups.max()) + 1, removed


def build_split(df, attack_col, cols, seed, test_folds, val_folds):
    groups, classes, y = prepare(df, attack_col, cols)

    rest, idx_test = held_out_fold(y, groups, test_folds, seed)
    tr_local, val_local = held_out_fold(y[rest], groups[rest], val_folds, seed)
    idx_train, idx_val = rest[tr_local], rest[val_local]

    # --- guarantees, checked every time ---
    n = len(df)
    assert len(idx_train) + len(idx_val) + len(idx_test) == n, "rows lost or duplicated"
    assert len(np.unique(np.concatenate([idx_train, idx_val, idx_test]))) == n, "a row is in two splits"
    g_tr, g_va, g_te = (set(groups[i]) for i in (idx_train, idx_val, idx_test))
    assert not (g_tr & g_va or g_tr & g_te or g_va & g_te), "a connection spans two splits"
    return idx_train, idx_val, idx_test, classes, y, int(groups.max()) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-folds", type=int, default=5, help="1/N of connections go to test (5 -> about 20%)")
    ap.add_argument("--val-folds", type=int, default=10, help="1/N of the remaining go to validation (10 -> about 10%)")
    ap.add_argument("--mode", choices=["connection", "crossday"], default="connection",
                    help="connection: the main split. crossday: train on one capture day and test on the other.")
    ap.add_argument("--day-info", help="crossday: the *_row_day.npz file written by day_class_counts.py")
    ap.add_argument("--train-capture", type=int, default=0)
    ap.add_argument("--test-capture", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "crossday":
        assert args.day_info, "--day-info is required for --mode crossday"
        assert args.train_capture != args.test_capture, "train and test captures must differ"

    csv = Path(args.csv).expanduser()
    head = pd.read_csv(csv, nrows=0).columns
    cols = {"attack": find_col(head, ["Attack", "attack_cat", "attack"]),
            "src_ip": find_col(head, ["IPV4_SRC_ADDR"]), "dst_ip": find_col(head, ["IPV4_DST_ADDR"]),
            "src_port": find_col(head, ["L4_SRC_PORT"]), "dst_port": find_col(head, ["L4_DST_PORT"]),
            "proto": find_col(head, ["PROTOCOL"])}
    df = pd.read_csv(csv, usecols=list(cols.values()), low_memory=False)
    print(f"Loaded {len(df):,} rows from {csv}")

    t0 = time.time()
    removed = None
    if args.mode == "crossday":
        cap = np.load(Path(args.day_info).expanduser())["capture"]
        idx_train, idx_val, idx_test, classes, y, n_groups, removed = build_crossday(
            df, cols["attack"], cols, cap, args.train_capture, args.test_capture, args.seed, args.val_folds)
        print(f"Cross-day split: train on capture {args.train_capture}, test on capture {args.test_capture}. "
              f"{int((cap < 0).sum()):,} flows with no known day are left out. {removed:,} training-side flows were removed "
              f"because their connection also appears on the test day.")
    else:
        idx_train, idx_val, idx_test, classes, y, n_groups = build_split(
            df, cols["attack"], cols, args.seed, args.test_folds, args.val_folds)
    print(f"Split built in {time.time()-t0:.0f}s | {n_groups:,} connections")

    table = pd.DataFrame({
        "total": np.bincount(y, minlength=len(classes)),
        "train": np.bincount(y[idx_train], minlength=len(classes)),
        "val": np.bincount(y[idx_val], minlength=len(classes)),
        "test": np.bincount(y[idx_test], minlength=len(classes))}, index=classes)
    print("\nRows per class and split:")
    if args.mode == "connection":
        table["test_share"] = table["test"] / table["total"].clip(lower=1)
        print(f"(test_share should be near {1/args.test_folds:.2f}; connections are kept whole, so rare classes can drift)")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nTotals: train {len(idx_train):,} | val {len(idx_val):,} | test {len(idx_test):,}")
    if args.mode == "connection":
        expect = 1 / args.test_folds
        bad = table[(table["total"] >= 100) & ((table["test_share"] < 0.5 * expect) | (table["test_share"] > 1.5 * expect))]
        if len(bad):
            print("\nWARNING: these classes are far from the target test share, probably because a few very large "
                  "connection groups landed on one side. Try another --seed and compare:\n", bad.index.tolist())
    else:
        thin = table[table["test"] < 30]
        if len(thin):
            print(f"\nNOTE: these classes have fewer than 30 test flows, so their cross-day metrics are unreliable: {thin.index.tolist()}")
        small = table[table["train"] < 100]
        if len(small):
            print(f"NOTE: these classes have fewer than 100 training flows, so a weak result for them is partly a lack of data: {small.index.tolist()}")
    for name, idx in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
        missing = [c for c, k in zip(classes, np.bincount(y[idx], minlength=len(classes))) if k == 0]
        if missing:
            print(f"WARNING: {name} has no rows of class(es) {missing}")

    meta = {"created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "seed": args.seed, "mode": args.mode,
            "test_folds": args.test_folds, "val_folds": args.val_folds, "n_rows": int(len(df)),
            "n_connections": n_groups, "csv_path": str(csv), "csv_bytes": csv.stat().st_size,
            "csv_sha256": sha256_of(csv), "class_names": classes, "sklearn": sklearn.__version__,
            "grouping": "direction-independent (protocol, ip:port, ip:port); ports as exported",
            "counts": {c: {"train": int(table.loc[c, "train"]), "val": int(table.loc[c, "val"]),
                           "test": int(table.loc[c, "test"])} for c in classes}}
    if args.mode == "crossday":
        meta.update({"train_capture": args.train_capture, "test_capture": args.test_capture,
                     "train_side_flows_removed_for_shared_connections": removed})
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, idx_train=idx_train, idx_val=idx_val, idx_test=idx_test, meta=np.array(json.dumps(meta)))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
