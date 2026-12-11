#!/usr/bin/env python3
"""Convert the artifacts that 01_baseline and 03_cascade already saved into harness prediction files.

Use this once to check that the harness reproduces the numbers you already trust, before any new
run depends on it.

    python export_legacy.py --artifacts ~/NetSec-Project/artifacts --out ~/NetSec-Project/predictions_legacy

Writes <out>/<method>__seed0.npz for each method found, and <out>/split_legacy.npz (the old random split).
Suricata is exported separately by the last cell of 02_suricata_evaluation.ipynb (it needs the bridge).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    A, out = Path(args.artifacts).expanduser(), Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    classes = np.array(json.load(open(A / "label_classes.json")))
    idx_test = np.load(A / "idx_test.npy", allow_pickle=True).astype(np.int64)
    idx_train = np.load(A / "idx_train.npy", allow_pickle=True).astype(np.int64)
    np.savez(out / "split_legacy.npz", idx_train=idx_train, idx_val=np.array([], dtype=np.int64), idx_test=idx_test,
             meta=np.array(json.dumps({"note": "legacy random 80/20 split from 01_baseline.ipynb", "seed": 42})))
    written = []

    def save(name, **arrays):
        np.savez(out / f"{name}__seed0.npz", row_id=idx_test, class_names=classes, **arrays)
        written.append(name)

    base = np.load(A / "predictions.npz")
    assert len(base["all_preds"]) == len(idx_test), "predictions.npz does not match idx_test"
    save("single_stage_mlp", y_pred=base["all_preds"])

    cp = A / "cascade_predictions.npz"
    if cp.exists():
        z = np.load(cp)
        assert np.array_equal(z["idx_test"].astype(np.int64), idx_test), "cascade artifacts use a different split"
        flag = z["flag_test"].astype(bool)
        save("cascade_tt", y_pred=z["cascade_pred"], flagged=flag)
        for key, name in [("cascade_mlp_pred", "cascade_small_mlp"), ("cascade_wide_mlp_pred", "cascade_wide_mlp"),
                          ("cascade_calibrated_pred", "cascade_calibrated")]:
            if key in z.files:
                save(name, y_pred=z[key], flagged=flag)
        # Stage 1 on its own: an alert is "flagged by the Random Forest"; its score is P(attack).
        np.savez(out / "stage1_rf__seed0.npz", row_id=idx_test, alert=flag, flagged=flag, score=z["p_attack_test"])
        written.append("stage1_rf")
    print(f"Wrote {len(written)} prediction files to {out}: {', '.join(written)}")
    print(f"Split file: {out / 'split_legacy.npz'}")


if __name__ == "__main__":
    main()
