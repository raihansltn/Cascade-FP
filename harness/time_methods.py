#!/usr/bin/env python3
"""Time every ML method on one machine with the same thread count and device.

    taskset -c 0-7 python time_methods.py --csv ../dataset/NF-UNSW-NB15-V2.csv --split ../split_conn_disjoint.npz \
        --artifacts ../artifacts --out ../timing/timing.csv --threads 8 --device cpu

Pin the cores with `taskset` (no sudo needed) so no method gets more cores than the others, and run it when the machine is quiet.

What is timed (all from the raw feature matrix, so scaling is included; flow feature extraction is NOT included):
  batch throughput      flows per second over --n-batch random test flows, median of --repeats runs (uses --threads)
  per-flow latency      one flow at a time, end to end, with --single-threads threads (default 1):
                        p50/p95/p99 over a natural mix of flows, and p95 on the slow path (a flow Stage 1 flags)
  Stage-2 cost          milliseconds per 1,000 flagged flows (cascades only)
`latency_p95_ms` in the output is the p95 on the slowest path, and is the column the decision rule reads (--timing).

The model classes below must match 01_baseline.ipynb and 03_cascade.ipynb, because the saved weights are loaded into them.
"""
import argparse
import json
import os
import platform
import socket
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from threadpoolctl import threadpool_limits

FFN_MULT = 4          # fixed in 03_cascade.ipynb


# ---------------------------------------------------------------- model classes (same as the notebooks)
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, n_heads, ffn_mult=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        ffn_dim = embed_dim * ffn_mult
        self.ffn = nn.Sequential(nn.Linear(embed_dim, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ffn_dim, embed_dim), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.ffn(x))


class TabTransformer(nn.Module):
    def __init__(self, n_features, embed_dim, n_heads, n_layers, n_classes, ffn_mult=4, dropout=0.1):
        super().__init__()
        self.feature_proj = nn.Linear(1, embed_dim)
        self.transformer = nn.Sequential(*[TransformerBlock(embed_dim, n_heads, ffn_mult, dropout) for _ in range(n_layers)])
        mlp_input = embed_dim * n_features
        h1, h2 = min(mlp_input * 4, 2048), min(mlp_input * 2, 1024)
        self.mlp = nn.Sequential(nn.Linear(mlp_input, h1), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(h1, h2), nn.GELU(), nn.Dropout(dropout), nn.Linear(h2, n_classes))

    def forward(self, x):
        h_ = self.transformer(self.feature_proj(x.unsqueeze(-1)))
        return self.mlp(h_.flatten(start_dim=1))


class SingleStageMLP(nn.Module):
    def __init__(self, n_features, n_classes, hidden=(128, 64)):
        super().__init__()
        layers, in_dim = [], n_features
        for h_ in hidden:
            layers += [nn.Linear(in_dim, h_), nn.ReLU(), nn.BatchNorm1d(h_), nn.Dropout(0.2)]
            in_dim = h_
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------- helpers
def pctl(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


class Timer:
    def __init__(self, device):
        self.cuda = device.type == "cuda"

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def once(self, fn):
        self.sync(); t0 = time.perf_counter(); out = fn(); self.sync()
        return time.perf_counter() - t0, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--artifacts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8, help="threads for batch throughput")
    ap.add_argument("--single-threads", type=int, default=1, help="threads for one-flow-at-a-time latency")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="device for the neural models (trees always use the CPU)")
    ap.add_argument("--n-batch", type=int, default=200_000); ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n-single", type=int, default=1000); ap.add_argument("--n-single-flagged", type=int, default=300)
    ap.add_argument("--n-stage2", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=0, help="which saved model seed to time")
    ap.add_argument("--skip-chen", action="store_true")
    ap.add_argument("--check-predictions", metavar="PRED_DIR", help="before timing, check that each timed model reproduces the harness file the notebooks exported")
    a = ap.parse_args()

    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda was requested but CUDA is not available here.")
    device = torch.device(a.device)
    A = Path(a.artifacts).expanduser()
    cfg = json.load(open(A / "cascade_config.json"))
    classes = json.load(open(A / "label_classes.json")); feature_cols = json.load(open(A / "feature_cols.json"))
    cols = json.load(open(A / "resolved_columns.json"))
    n_classes, n_features = len(classes), len(feature_cols)
    benign = classes.index(pd.read_csv(Path(a.csv).expanduser(), usecols=[cols["LABEL_COL"], cols["ATTACK_COL"]])
                           .pipe(lambda d: d.loc[d[cols["LABEL_COL"]] == 0, cols["ATTACK_COL"]].astype(str).mode().iloc[0]))
    scaler = joblib.load(A / "scaler.joblib")
    stage1 = joblib.load(A / "cascade_stage1_rf.joblib")
    tau = float(cfg["tau"])
    s2cfg = cfg["stage2"]
    seed = a.seed

    sp = np.load(Path(a.split).expanduser(), allow_pickle=False)
    idx_train, idx_test = np.sort(sp["idx_train"]), np.sort(sp["idx_test"])
    df = pd.read_csv(Path(a.csv).expanduser(), usecols=feature_cols, low_memory=False)
    X_all = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(0)
    batch_rows = idx_test[rng.choice(len(idx_test), size=min(a.n_batch, len(idx_test)), replace=False)]
    X_batch = X_all[batch_rows]

    torch.set_num_threads(a.threads)
    la0 = os.getloadavg()[0]
    env = {"host": socket.gethostname(), "date": time.strftime("%Y-%m-%d %H:%M:%S"), "cpu_model": cpu_model(),
           "logical_cpus": os.cpu_count(), "cpus_allowed_to_this_process": len(os.sched_getaffinity(0)),
           "batch_threads": a.threads, "single_flow_threads": a.single_threads, "device": a.device,
           "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None, "torch": torch.__version__,
           "python": platform.python_version(), "load_avg_1min_start": la0, "model_seed": seed,
           "n_batch": len(batch_rows), "repeats": a.repeats}
    if la0 > max(1.0, a.threads / 2):
        print(f"WARNING: the 1-minute load average is {la0:.1f}. Other jobs are running, so timings will be noisy. "
              f"Run again when the machine is quiet.")
    if len(os.sched_getaffinity(0)) < a.threads:
        print(f"WARNING: this process may only use {len(os.sched_getaffinity(0))} CPUs, fewer than --threads {a.threads}.")

    # ---- load the models ----
    def load_nn(model, path):
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:                                  # very old torch without the weights_only argument
            state = torch.load(path, map_location="cpu")
        model.load_state_dict(state); return model.to(device).eval()

    nets = {"single_stage_mlp": load_nn(SingleStageMLP(n_features, n_classes), A / f"single_stage_mlp_seed{seed}.pt")}
    arms = {"cascade_tt": TabTransformer(n_features, s2cfg["embed_dim"], s2cfg["heads"], s2cfg["layers"], n_classes, FFN_MULT, s2cfg["dropout"]),
            "cascade_tt_noattn": TabTransformer(n_features, s2cfg["embed_dim"], s2cfg["heads"], 0, n_classes, FFN_MULT, s2cfg["dropout"]),
            "cascade_small_mlp": SingleStageMLP(n_features, n_classes),
            "cascade_wide_mlp": SingleStageMLP(n_features, n_classes, hidden=tuple(s2cfg["wide_hidden"]))}
    for name, m in arms.items():
        nets[name] = load_nn(m, A / f"stage2_{name}_seed{seed}.pt")

    def scale(Xraw):
        return scaler.transform(Xraw).astype(np.float32)

    @torch.no_grad()
    def logits(net, Xs, bs=4096):
        if len(Xs) == 0:
            return np.zeros((0, n_classes), dtype=np.float32)
        return torch.cat([net(torch.from_numpy(Xs[i:i + bs]).to(device)).float().cpu() for i in range(0, len(Xs), bs)]).numpy()

    def p_attack(Xs):
        return stage1.predict_proba(Xs)[:, 1]

    methods = {}                               # name -> (predict(Xraw) -> (pred, flagged or None), stage2(Xs_flagged) or None)
    methods["single_stage_mlp"] = (lambda X: (logits(nets["single_stage_mlp"], scale(X)).argmax(1), None), None)

    def stage1_only(X):
        fl = p_attack(scale(X)) >= tau
        return np.where(fl, 1, benign), fl
    methods["stage1_rf"] = (stage1_only, None)

    def make_cascade(name):
        net = nets[name]

        def predict(X):
            Xs = scale(X); fl = p_attack(Xs) >= tau
            pred = np.full(len(Xs), benign, dtype=np.int64)
            if fl.any():
                pred[fl] = logits(net, Xs[fl]).argmax(1)
            return pred, fl
        return predict, (lambda Xs_fl: logits(net, Xs_fl))
    for name in arms:
        methods[name] = make_cascade(name)

    if not a.skip_chen:
        ck = A / f"chen_style_timing_seed{seed}.joblib"
        if ck.exists():
            m1, m2, att_classes = joblib.load(ck)
        else:
            print("Training the Chen-style models once for timing (cached afterwards)...")
            from sklearn.ensemble import HistGradientBoostingClassifier
            P = cfg["chen_style"]["params"]; backend = cfg["chen_style"]["backend"]

            def make(multiclass):
                if backend == "xgboost":
                    import xgboost as xgb
                    return xgb.XGBClassifier(objective="multi:softprob" if multiclass else "binary:logistic", tree_method="hist",
                                             n_jobs=-1, random_state=seed, subsample=0.8, colsample_bytree=0.8, **P)
                return HistGradientBoostingClassifier(max_iter=P["n_estimators"], max_depth=P["max_depth"],
                                                      learning_rate=P["learning_rate"], random_state=seed)
            lab = pd.read_csv(Path(a.csv).expanduser(), usecols=[cols["LABEL_COL"], cols["ATTACK_COL"]])
            y_all = pd.Categorical(lab[cols["ATTACK_COL"]].astype(str), categories=classes).codes.astype(np.int64)
            att_all = lab[cols["LABEL_COL"]].to_numpy() == 1
            Xtr = scale(X_all[idx_train]); att_tr = att_all[idx_train]
            att_classes = [c for c in range(n_classes) if c != benign]; to_local = {c: i for i, c in enumerate(att_classes)}
            m1 = make(False).fit(Xtr, att_tr.astype(int))
            rows = np.flatnonzero(att_tr)
            m2 = make(True).fit(Xtr[rows], np.array([to_local[c] for c in y_all[idx_train][rows]]))
            joblib.dump((m1, m2, att_classes), ck)

        def chen_predict(X):
            Xs = scale(X); fl = m1.predict_proba(Xs)[:, 1] >= 0.5
            pred = np.full(len(Xs), benign, dtype=np.int64)
            if fl.any():
                pred[fl] = np.array(att_classes)[m2.predict(Xs[fl]).astype(int)]
            return pred, fl
        methods["chen_style"] = (chen_predict, lambda Xs_fl: m2.predict(Xs_fl))
        env["chen_style_backend"] = cfg["chen_style"]["backend"]

    extra_trees = []                                  # single-stage tree models from 04_single_stage_trees.ipynb
    for name in ("single_stage_rf", "single_stage_boost"):
        fpath = A / f"{name}_seed{seed}.joblib"
        if fpath.exists():
            mdl = joblib.load(fpath); extra_trees.append(mdl)
            methods[name] = ((lambda X, mdl=mdl: (mdl.predict_proba(scale(X)).argmax(1), None)), None)
        else:
            print(f"  note: {fpath.name} not found, so {name} is not timed (run 04_single_stage_trees.ipynb first)")

    if a.check_predictions:
        print("Checking that the timed models reproduce the exported predictions (full test set)...")
        pdir = Path(a.check_predictions).expanduser(); all_ok = True
        Xt = X_all[idx_test]
        for name, (predict, _) in methods.items():
            f = pdir / f"{name}__seed{seed}.npz"
            if not f.exists():
                print(f"  {name:<20} no exported file {f.name}, skipped"); continue
            z = np.load(f); pred, fl = predict(Xt)
            same = float(np.mean(fl == z["alert"])) if name == "stage1_rf" else float(np.mean(pred == z["y_pred"]))
            all_ok &= same > 0.999
            print(f"  {name:<20} agrees with the exported file on {same:.4%} of flows")
        print("  -> " + ("timed models match the scored models" if all_ok else "SOME DIFFER: do not trust these timings until this is explained") + "\n")
        env_check = bool(all_ok)
    else:
        env_check = None
    env["models_match_exported_predictions"] = env_check

    # ---- thread settings ----
    def set_threads(n):
        torch.set_num_threads(n)
        stage1.set_params(n_jobs=n)
        for mdl in extra_trees:
            try:
                mdl.set_params(n_jobs=n)
            except ValueError:
                pass
        if not a.skip_chen:
            for m in (m1, m2):
                try:
                    m.set_params(n_jobs=n)
                except ValueError:
                    pass

    T = Timer(device)
    _, fl_batch = methods["stage1_rf"][0](X_batch)
    flagged_pool = X_batch[fl_batch]
    pool = flagged_pool[rng.choice(len(flagged_pool), size=min(a.n_stage2, max(len(flagged_pool), 1)), replace=len(flagged_pool) < a.n_stage2)] \
        if len(flagged_pool) else flagged_pool
    single_rows = X_batch[rng.choice(len(X_batch), size=min(a.n_single, len(X_batch)), replace=False)]
    single_flagged = pool[: a.n_single_flagged] if len(pool) else pool
    print(f"{len(X_batch):,} batch flows | {fl_batch.mean():.2%} flagged by Stage 1 | {len(single_rows)} single flows "
          f"({len(single_flagged)} on the flagged path)\n")

    rows_out = []
    for name, (predict, stage2) in methods.items():
        row = {"method": name, "device": a.device, "batch_threads": a.threads, "single_flow_threads": a.single_threads}
        # batch throughput
        with threadpool_limits(limits=a.threads):
            set_threads(a.threads)
            predict(X_batch[:2000])                                                # warm-up
            ts = [T.once(lambda: predict(X_batch))[0] for _ in range(a.repeats)]
            row["batch_flows_per_s"] = len(X_batch) / float(np.median(ts))
            row["batch_time_s_min"], row["batch_time_s_max"] = float(min(ts)), float(max(ts))
            if stage2 is not None and len(pool):
                Xs_pool = scale(pool); stage2(Xs_pool[:512])
                ts2 = [T.once(lambda: stage2(Xs_pool))[0] for _ in range(a.repeats)]
                row["stage2_ms_per_1000_flagged"] = 1000 * float(np.median(ts2)) / len(Xs_pool) * 1000
        # one flow at a time
        with threadpool_limits(limits=a.single_threads):
            set_threads(a.single_threads)
            for r in single_rows[:20]:
                predict(r[None, :])                                                # warm-up
            lat = np.array([T.once(lambda r=r: predict(r[None, :]))[0] for r in single_rows]) * 1000
            row.update({"latency_p50_ms_all": pctl(lat, 50), "latency_p95_ms_all": pctl(lat, 95), "latency_p99_ms_all": pctl(lat, 99)})
            if name.startswith("cascade") or name in ("chen_style", "stage1_rf"):
                lat_fl = np.array([T.once(lambda r=r: predict(r[None, :]))[0] for r in single_flagged]) * 1000 if len(single_flagged) else lat
                row["latency_p50_ms_flagged_path"], row["latency_p95_ms_flagged_path"] = pctl(lat_fl, 50), pctl(lat_fl, 95)
                row["latency_p95_ms"] = row["latency_p95_ms_flagged_path"]
            else:
                row["latency_p95_ms"] = row["latency_p95_ms_all"]
        rows_out.append(row)
        print(f"  {name:<20} {row['batch_flows_per_s']:>12,.0f} flows/s | p95 latency (slow path) {row['latency_p95_ms']:.2f} ms"
              + (f" | Stage 2: {row['stage2_ms_per_1000_flagged']:.1f} ms per 1,000 flagged" if "stage2_ms_per_1000_flagged" in row else ""))

    env["load_avg_1min_end"] = os.getloadavg()[0]
    out = Path(a.out).expanduser(); out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows_out)
    res.to_csv(out, index=False)
    json.dump(env, open(out.with_name(out.stem + "_env.json"), "w"), indent=1)
    print(f"\nWrote {out} and {out.with_name(out.stem + '_env.json')}")
    print("Not included: flow feature extraction (packets -> NetFlow features). Report that limit next to these numbers.")


if __name__ == "__main__":
    main()
