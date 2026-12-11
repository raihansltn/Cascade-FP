"""Small vectorized helpers shared with 02_suricata_evaluation.ipynb (kept identical on purpose)."""
import numpy as np
import pandas as pd

PORT_PROTOS = {"tcp", "udp", "sctp"}
PROTO_NUM_TO_NAME = {1: "icmp", 6: "tcp", 17: "udp", 47: "gre", 50: "esp", 51: "ah",
                     58: "ipv6-icmp", 89: "ospf", 132: "sctp"}


def _as_str_series(x):
    return pd.Series(np.asarray(x)).astype(str).str.strip()


def canonical_key(ip_a, port_a, ip_b, port_b, proto):
    """Direction-independent flow key: protocol + the two endpoints in sorted order.
    Ports are ignored (set to 0) for protocols that have none."""
    proto_s = _as_str_series(proto).str.lower()
    uses_ports = proto_s.isin(PORT_PROTOS).to_numpy()
    pa = np.where(uses_ports, np.asarray(port_a, dtype=np.int64), 0)
    pb = np.where(uses_ports, np.asarray(port_b, dtype=np.int64), 0)
    ea = _as_str_series(ip_a) + ":" + pd.Series(pa).astype(str)
    eb = _as_str_series(ip_b) + ":" + pd.Series(pb).astype(str)
    swap = ea > eb
    lo, hi = ea.where(~swap, eb), eb.where(~swap, ea)
    return (proto_s + "|" + lo + "|" + hi).to_numpy()


def attach_bridge_times(flow_code, flow_dur_ms, b_code, b_dur_ms, b_stime, b_ltime):
    """For each flow, take the bridge row with the same key and the nearest duration.
    Returns (stime, ltime, matched)."""
    SCALE = 10 ** 8
    b_dur_ms = np.clip(np.asarray(b_dur_ms, dtype=np.int64), 0, SCALE - 1)
    flow_dur_ms = np.clip(np.asarray(flow_dur_ms, dtype=np.int64), 0, SCALE - 1)
    b_code = np.asarray(b_code, dtype=np.int64)
    flow_code = np.asarray(flow_code, dtype=np.int64)
    n_b, n_f = len(b_code), len(flow_code)
    if n_b == 0:
        nan = np.full(n_f, np.nan)
        return nan, nan.copy(), np.zeros(n_f, dtype=bool)
    b_comp = b_code * SCALE + b_dur_ms
    order = np.argsort(b_comp, kind="stable")
    b_sorted = b_comp[order]
    f_comp = flow_code * SCALE + flow_dur_ms
    pos = np.searchsorted(b_sorted, f_comp, side="left")
    lo, hi = np.clip(pos - 1, 0, n_b - 1), np.clip(pos, 0, n_b - 1)
    lo_row, hi_row = order[lo], order[hi]
    lo_ok = (pos - 1 >= 0) & (b_code[lo_row] == flow_code)
    hi_ok = (pos < n_b) & (b_code[hi_row] == flow_code)
    big = np.iinfo(np.int64).max
    d_lo = np.where(lo_ok, np.abs(b_dur_ms[lo_row] - flow_dur_ms), big)
    d_hi = np.where(hi_ok, np.abs(b_dur_ms[hi_row] - flow_dur_ms), big)
    chosen = np.where(d_hi < d_lo, hi_row, lo_row)
    matched = lo_ok | hi_ok
    stime = np.where(matched, np.asarray(b_stime, dtype=float)[chosen], np.nan)
    ltime = np.where(matched, np.asarray(b_ltime, dtype=float)[chosen], np.nan)
    return stime, ltime, matched
