#!/usr/bin/env bash
# run_suricata_fixed.sh — run Suricata (ET Open ruleset) against the UNSW-NB15 pcaps
# (nested day folders, spaces in names) and produce one combined, alerts-only eve.json
# for 02_suricata_evaluation.ipynb.
#
# Usage:
#   nohup bash run_suricata_fixed.sh > suricata_run.log 2>&1 &
#   tail -f suricata_run.log
#
# Re-runnable: pcaps that already have an eve.json in LOG_DIR are skipped, so if the
# run is interrupted you can start it again and it resumes where it left off.

set -euo pipefail

# ---- EDIT THESE PATHS to match your layout on seclab-gpu ----
SURICATA_BIN="$HOME/.local/suricata/bin/suricata"
SURICATA_CONF="$HOME/.local/suricata/etc/suricata/suricata.yaml"
PCAP_DIR="${CASCADE_FP_ROOT:-$HOME/NetSec-Project}/dataset/PCAP"
LOG_DIR="${CASCADE_FP_ROOT:-$HOME/NetSec-Project}/suricata-logs-homenet"   # new folder so earlier results are not mixed in or skipped
COMBINED_EVE="$LOG_DIR/eve_combined.json"   # <- point SURICATA_EVE_JSON in 02_suricata_evaluation.ipynb here

# HOME_NET = the network Suricata is told to defend. ET Open rules are written as
# "$EXTERNAL_NET -> $HOME_NET", so if the victims sit outside HOME_NET almost no signature can match.
# Suricata's default HOME_NET is private ranges only, which does NOT include UNSW-NB15's servers.
# CONFIRM these ranges against your own data before the full run (see the check in the chat).
HOME_NET="[149.171.0.0/16,59.166.0.0/16,10.0.0.0/8]"
# ---------------------------------------------------------------

if [ ! -x "$SURICATA_BIN" ]; then
    echo "ERROR: Suricata binary not found or not executable at $SURICATA_BIN" >&2
    exit 1
fi
if [ ! -f "$SURICATA_CONF" ]; then
    echo "ERROR: Suricata config not found at $SURICATA_CONF" >&2
    exit 1
fi
if [ ! -d "$PCAP_DIR" ]; then
    echo "ERROR: PCAP_DIR does not exist: $PCAP_DIR" >&2
    exit 1
fi

mkdir -p "$LOG_DIR"

# Find pcaps recursively; -print0 / mapfile -d '' keeps spaces in folder names intact.
mapfile -d '' pcaps < <(find "$PCAP_DIR" -type f \( -iname '*.pcap' -o -iname '*.pcapng' \) -print0 | sort -z)

if [ ${#pcaps[@]} -eq 0 ]; then
    echo "ERROR: no .pcap/.pcapng files found under $PCAP_DIR" >&2
    exit 1
fi

echo "Found ${#pcaps[@]} pcap file(s) under $PCAP_DIR"
echo "Started: $(date)"
echo "HOME_NET for this run: $HOME_NET"
echo

i=0
for pcap in "${pcaps[@]}"; do
    i=$((i + 1))

    # Unique output dir per pcap: include the parent folder so 1.pcap from day A
    # and 1.pcap from day B don't overwrite each other.
    rel="${pcap#"$PCAP_DIR"/}"
    safe_name="$(echo "${rel%.*}" | tr ' /' '__')"
    out_dir="$LOG_DIR/$safe_name"

    if [ -f "$out_dir/eve.json" ] && [ -f "$out_dir/.done" ]; then
        echo "[$i/${#pcaps[@]}] SKIP (already done): $rel"
        continue
    fi

    mkdir -p "$out_dir"
    echo "[$i/${#pcaps[@]}] Running Suricata on: $rel"
    "$SURICATA_BIN" -c "$SURICATA_CONF" -r "$pcap" -l "$out_dir" -k none \
        --set "vars.address-groups.HOME_NET=$HOME_NET"

    n_alerts=$(grep -c '"event_type":"alert"' "$out_dir/eve.json" || true)
    echo "    -> ${n_alerts} alert(s)"
    touch "$out_dir/.done"
done

echo
echo "Building combined alerts-only file: $COMBINED_EVE"
: > "$COMBINED_EVE"
for pcap in "${pcaps[@]}"; do
    rel="${pcap#"$PCAP_DIR"/}"
    safe_name="$(echo "${rel%.*}" | tr ' /' '__')"
    eve="$LOG_DIR/$safe_name/eve.json"
    if [ -f "$eve" ]; then
        # grep exits non-zero when a pcap has zero alerts; that's fine, not an error.
        grep '"event_type":"alert"' "$eve" >> "$COMBINED_EVE" || true
    fi
done

total_alerts=$(wc -l < "$COMBINED_EVE")
echo
echo "Done: $(date)"
echo "Combined alerts file: $COMBINED_EVE"
echo "Total alerts across all pcaps: $total_alerts"
echo
echo "Default SURICATA_EVE_JSON in 02_suricata_evaluation.ipynb already points here."
