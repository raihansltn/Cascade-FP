#!/usr/bin/env python3
"""Count flows per attack class per capture day, to see whether a cross-day split is usable.

NetFlow-v2 has no timestamps, so each flow's time is recovered from the original UNSW-NB15 CSVs
(the same timestamp bridge as in 02_suricata_evaluation.ipynb). A "capture" is a block of
timestamps separated from the next by a large gap, so no calendar or timezone assumption is needed.

    python day_class_counts.py --csv ~/NetSec-Project/dataset/NF-UNSW-NB15-V2.csv \
        --orig-dir "~/NetSec-Project/dataset/CSV Files" --out-prefix ~/NetSec-Project/day_info

Writes <out-prefix>_row_day.npz (per row: capture id, -1 if the flow could not be bridged) and
<out-prefix>_class_by_day.csv, and prints which classes can be used for a cross-day split.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from helpers import PROTO_NUM_TO_NAME, attach_bridge_times, canonical_key

ORIGINAL_COLS = ["srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl", "dttl",
                 "sloss", "dloss", "service", "sload", "dload", "spkts", "dpkts", "swin", "dwin", "stcpb", "dtcpb",
                 "smeansz", "dmeansz", "trans_depth", "res_bdy_len", "sjit", "djit", "stime", "ltime", "sintpkt",
                 "dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd",
                 "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
                 "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label"]
BRIDGE_COLS = ["srcip", "sport", "dstip", "dsport", "proto", "dur", "stime", "ltime"]


def find_col(columns, candidates):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    raise ValueError(f"None of {candidates} found in: {list(columns)}")


def capture_ids(stime, gap_seconds):
    """Cluster timestamps into captures: a new capture starts after a gap larger than gap_seconds."""
    ok = np.isfinite(stime)
    out = np.full(len(stime), -1, dtype=np.int16)
    if not ok.any():
        return out, []
    s = np.sort(stime[ok])
    cuts = s[np.flatnonzero(np.diff(s) > gap_seconds) + 1]           # first timestamp of each later capture
    out[ok] = np.searchsorted(cuts, stime[ok], side="right")
    spans = []
    for k in range(len(cuts) + 1):
        lo = s[0] if k == 0 else cuts[k - 1]
        hi = (cuts[k] if k < len(cuts) else s[-1] + 1)
        sel = s[(s >= lo) & (s < hi)]
        spans.append((float(sel.min()), float(sel.max()), int(len(sel))))
    return out, spans


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--orig-dir", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--min-flows", type=int, default=30, help="a class needs at least this many flows on a capture")
    ap.add_argument("--gap-hours", type=float, default=6.0)
    args = ap.parse_args()

    head = pd.read_csv(Path(args.csv).expanduser(), nrows=0).columns
    c = {k: find_col(head, v) for k, v in {
        "attack": ["Attack", "attack_cat", "attack"], "label": ["Label", "label"],
        "src_ip": ["IPV4_SRC_ADDR"], "dst_ip": ["IPV4_DST_ADDR"], "src_port": ["L4_SRC_PORT"],
        "dst_port": ["L4_DST_PORT"], "proto": ["PROTOCOL"], "dur": ["FLOW_DURATION_MILLISECONDS"]}.items()}
    nf = pd.read_csv(Path(args.csv).expanduser(), usecols=list(c.values()), low_memory=False)

    frames = []
    orig_dir = Path(args.orig_dir).expanduser()
    for i in range(1, 5):
        frames.append(pd.read_csv(orig_dir / f"UNSW-NB15_{i}.csv", header=None, names=ORIGINAL_COLS,
                                  usecols=BRIDGE_COLS, low_memory=False, on_bad_lines="warn"))
    orig = pd.concat(frames, ignore_index=True)
    for col in ["sport", "dsport", "dur", "stime", "ltime"]:
        orig[col] = pd.to_numeric(orig[col], errors="coerce")
    orig = orig.dropna(subset=["srcip", "dstip", "proto", "dur", "stime", "ltime"]).copy()
    orig["proto"] = orig["proto"].astype(str).str.strip().str.lower()
    needs_ports = orig["proto"].isin({"tcp", "udp", "sctp"})
    orig = orig[~(needs_ports & (orig["sport"].isna() | orig["dsport"].isna()))].copy()
    orig[["sport", "dsport"]] = orig[["sport", "dsport"]].fillna(0).astype("int64")
    orig["key"] = canonical_key(orig["srcip"], orig["sport"], orig["dstip"], orig["dsport"], orig["proto"])

    num = lambda col: pd.to_numeric(nf[col], errors="coerce")
    proto_num = num(c["proto"]).fillna(-1).astype(int)
    proto_name = proto_num.map(PROTO_NUM_TO_NAME).fillna(proto_num.astype(str))
    nf["key"] = canonical_key(nf[c["src_ip"]], num(c["src_port"]).fillna(0).astype("int64"),
                              nf[c["dst_ip"]], num(c["dst_port"]).fillna(0).astype("int64"), proto_name)
    codes, _ = pd.factorize(np.concatenate([nf["key"].to_numpy(), orig["key"].to_numpy()]))
    f_code, b_code = codes[:len(nf)], codes[len(nf):]
    stime, ltime, bridged = attach_bridge_times(
        f_code, num(c["dur"]).fillna(0).round().to_numpy(dtype=np.int64), b_code,
        np.round(orig["dur"].to_numpy() * 1000).astype(np.int64), orig["stime"].to_numpy(), orig["ltime"].to_numpy())

    cap, spans = capture_ids(stime, args.gap_hours * 3600)
    print(f"Bridged {bridged.mean():.2%} of {len(nf):,} flows. Captures found: {len(spans)}")
    for k, (lo, hi, n) in enumerate(spans):
        f = lambda t: pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%d %H:%M")
        print(f"  capture {k}: {f(lo)} -> {f(hi)} UTC ({n:,} bridged flows)")

    classes = sorted(nf[c["attack"]].astype(str).unique())
    table = pd.DataFrame(0, index=classes, columns=[f"capture_{k}" for k in range(len(spans))] + ["unbridged"])
    for cls in classes:
        m = (nf[c["attack"]].astype(str) == cls).to_numpy()
        for k in range(len(spans)):
            table.loc[cls, f"capture_{k}"] = int((m & (cap == k)).sum())
        table.loc[cls, "unbridged"] = int((m & (cap == -1)).sum())
    table["total"] = table.sum(axis=1)
    table["bridged_%"] = 100 * (1 - table["unbridged"] / table["total"].clip(lower=1))
    print("\nFlows per class and capture (unbridged flows have no known time):")
    print(table.to_string(float_format=lambda v: f"{v:.1f}"))

    if len(spans) >= 2:
        cap_cols = [f"capture_{k}" for k in range(len(spans))]
        thin = {cls: [cc for cc in cap_cols if table.loc[cls, cc] < args.min_flows] for cls in classes}
        thin = {k: v for k, v in thin.items() if v}
        print(f"\nClasses with fewer than {args.min_flows} flows on some capture (cross-day metrics for them are unreliable "
              f"or undefined):")
        print("  " + ("; ".join(f"{k}: {', '.join(v)}" for k, v in thin.items()) if thin else "none"))
        usable = [k for k in classes if k not in thin]
        print(f"Classes usable on every capture ({len(usable)}/{len(classes)}): {usable}")
        print("Train on one capture and test on the other, then reverse, and report both directions.")
    else:
        print("\nOnly one capture was found; a cross-day split is not possible with these timestamps.")

    prefix = Path(args.out_prefix).expanduser()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(f"{prefix}_class_by_day.csv")
    np.savez(f"{prefix}_row_day.npz", capture=cap, stime=stime)
    print(f"\nSaved {prefix}_class_by_day.csv and {prefix}_row_day.npz")


if __name__ == "__main__":
    main()
