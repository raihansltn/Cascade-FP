"""Synthetic stand-in for ~/NetSec-Project, with the same layout and file formats as the real one."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

root = Path(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
rng = np.random.default_rng(seed)
for d in ["dataset/CSV Files", "artifacts", "suricata-logs", "suricata-logs-homenet"]:
    (root / d).mkdir(parents=True, exist_ok=True)

classes = ["Analysis", "Backdoor", "Benign", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]
n_conn = 5000
p = np.array([0.012, 0.012, 0.85, 0.02, 0.03, 0.025, 0.02, 0.02, 0.006, 0.003]); p /= p.sum()
conn_cls = rng.choice(len(classes), size=n_conn, p=p)
for c in range(len(classes)):
    if c != 2: conn_cls[c * 7: c * 7 + 40] = c            # guarantee a minimum per attack class
BASE0 = 1421927414; BASE1 = BASE0 + 26 * 86400
rows, orig_rows, alerts = [], [], []
fmt = lambda t: pd.to_datetime(t, unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+0000"
for cid, c in enumerate(conn_cls):
    attack = classes[c] != "Benign"
    sip = f"175.45.176.{rng.integers(0,4)}" if attack else (f"59.166.0.{rng.integers(0,10)}" if rng.random() > 0.03 else f"175.45.176.{rng.integers(0,4)}")
    dip = f"149.171.126.{rng.integers(10,20)}" if attack else f"149.171.126.{rng.integers(0,10)}"
    sport, dport = int(rng.integers(1024, 65000)), int(rng.choice([21, 22, 80, 443, 53, 25]))
    proto = int(rng.choice([6, 17]))
    day = 1 if classes[c] == "Worms" else int(rng.integers(0, 2))          # Worms only on day 1: tests the day check
    stime = (BASE1 if day else BASE0) + int(rng.integers(0, 36000))
    n_rows = int(rng.integers(1, 6)); dur_ms = int(rng.integers(50, 8000))
    base = rng.normal(0, 1, 10) + (0.0 if not attack else 1.8) * (np.arange(10) % 3 == (c % 3))
    for r in range(n_rows):
        f = base + rng.normal(0, 0.4, 10)
        rows.append({"IPV4_SRC_ADDR": sip, "L4_SRC_PORT": sport, "IPV4_DST_ADDR": dip, "L4_DST_PORT": dport,
                     "PROTOCOL": proto, "FLOW_DURATION_MILLISECONDS": max(1, dur_ms // n_rows * (r + 1)),
                     **{f"F{i}": f[i] for i in range(10)}, "Label": int(attack), "Attack": classes[c]})
    bridged = rng.random() > (0.14 if attack else 0.02)                   # a few connections cannot be bridged
    if bridged:
        orig_rows.append([sip, str(sport), dip, str(dport), "tcp" if proto == 6 else "udp", "FIN", dur_ms / 1000.0]
                         + [0] * 21 + [stime, stime + max(1, dur_ms // 1000)] + [0] * 17 + [classes[c], int(attack)])
    if attack and bridged and rng.random() < 0.35:
        alerts.append({"timestamp": fmt(stime + 1), "event_type": "alert", "src_ip": dip, "src_port": dport,
                       "dest_ip": sip, "dest_port": sport, "proto": "TCP" if proto == 6 else "UDP",
                       "alert": {"signature": "ET SCAN test rule", "category": "Attempted Recon", "severity": 2}})
    if (not attack) and bridged and rng.random() < 0.01:
        alerts.append({"timestamp": fmt(stime + 1), "event_type": "alert", "src_ip": sip, "src_port": sport,
                       "dest_ip": dip, "dest_port": dport, "proto": "TCP" if proto == 6 else "UDP",
                       "alert": {"signature": "SURICATA STREAM test engine event", "category": "x", "severity": 3}})
nf = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)   # shuffled like a real export
nf.to_csv(root / "dataset/NF-UNSW-NB15-V2.csv", index=False)

ORIG = ["srcip","sport","dstip","dsport","proto","state","dur","sbytes","dbytes","sttl","dttl","sloss","dloss","service","sload","dload","spkts","dpkts","swin","dwin","stcpb","dtcpb","smeansz","dmeansz","trans_depth","res_bdy_len","sjit","djit","stime","ltime","sintpkt","dintpkt","tcprtt","synack","ackdat","is_sm_ips_ports","ct_state_ttl","ct_flw_http_mthd","is_ftp_login","ct_ftp_cmd","ct_srv_src","ct_srv_dst","ct_dst_ltm","ct_src_ltm","ct_src_dport_ltm","ct_dst_sport_ltm","ct_dst_src_ltm","attack_cat","label"]
od = pd.DataFrame(orig_rows, columns=ORIG)
bounds = np.linspace(0, len(od), 5).astype(int)
for i in range(1, 5):
    part = od.iloc[bounds[i-1]:bounds[i]]
    part.to_csv(root / f"dataset/CSV Files/UNSW-NB15_{i}.csv", index=False, header=False)
with open(root / "suricata-logs-homenet/eve_combined.json", "w") as f:
    f.write("\n".join(json.dumps(a) for a in alerts))
with open(root / "suricata-logs/eve_combined.json", "w") as f:        # "default HOME_NET": engine events only
    f.write("\n".join(json.dumps(a) for a in alerts if a["alert"]["signature"].startswith("SURICATA")) or "")

# ---- artifacts in the exact formats the notebooks write (legacy random 80/20 split) ----
A = root / "artifacts"
idx = np.arange(len(nf)); y = nf["Attack"].to_numpy()
idx_train, idx_test = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
feat = [f"F{i}" for i in range(10)]
X = nf[feat].to_numpy()
cls_idx = {c: i for i, c in enumerate(classes)}; yi = np.array([cls_idx[c] for c in y])
mlp = RandomForestClassifier(n_estimators=15, max_depth=8, random_state=0).fit(X[idx_train], yi[idx_train])
all_preds = mlp.predict(X[idx_test])
s1 = RandomForestClassifier(n_estimators=15, max_depth=8, random_state=1).fit(X[idx_train], (yi[idx_train] != 2).astype(int))
p_att = s1.predict_proba(X[idx_test])[:, 1]; tau = 0.15
flag = p_att >= tau
tr_fl = idx_train[s1.predict_proba(X[idx_train])[:, 1] >= tau]
s2 = RandomForestClassifier(n_estimators=15, max_depth=10, random_state=2).fit(X[tr_fl], yi[tr_fl])
def cascade(model):
    out = np.full(len(idx_test), 2, dtype=np.int64); out[flag] = model.predict(X[idx_test][flag]); return out
casc = cascade(s2)
casc_cal = casc.copy(); casc_cal[flag & (casc == 3)] = 6                      # arbitrary change, valid labels
np.save(A / "idx_train.npy", idx_train); np.save(A / "idx_test.npy", idx_test)
np.savez(A / "predictions.npz", all_preds=all_preds, all_true=yi[idx_test])
json.dump(classes, open(A / "label_classes.json", "w"))
json.dump({"LABEL_COL": "Label", "ATTACK_COL": "Attack", "SRC_IP_COL": "IPV4_SRC_ADDR", "DST_IP_COL": "IPV4_DST_ADDR",
           "SRC_PORT_COL": "L4_SRC_PORT", "DST_PORT_COL": "L4_DST_PORT", "PROTO_COL": "PROTOCOL",
           "DURATION_COL": "FLOW_DURATION_MILLISECONDS"}, open(A / "resolved_columns.json", "w"))
np.savez(A / "cascade_predictions.npz", idx_test=idx_test, cascade_pred=casc, flag_test=flag, p_attack_test=p_att,
         tau=np.array(tau), cascade_mlp_pred=cascade(RandomForestClassifier(n_estimators=5, random_state=3).fit(X[tr_fl], yi[tr_fl])),
         cascade_wide_mlp_pred=casc.copy(), cascade_calibrated_pred=casc_cal, stage2_bias=np.zeros(len(classes)))
print(f"fixture ready: {len(nf)} rows, {n_conn} connections, {len(alerts)} alerts, test rows {len(idx_test)}")
