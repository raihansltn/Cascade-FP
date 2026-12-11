#!/usr/bin/env bash
# run_suricata.sh — run Suricata (ET Open ruleset) against the UNSW-NB15 pcap(s)
# and produce a single combined eve.json for 02_suricata_evaluation.ipynb to read.
#
# This is a shell script, not a notebook, because Suricata is a CLI tool you already
# built/installed — there's nothing Python needs to do here except call it.
#
# Usage:
#   chmod +x run_suricata.sh
#   ./run_suricata.sh

set -euo pipefail

# ---- EDIT THESE PATHS to match your layout on seclab-gpu ----
SURICATA_BIN="$HOME/.local/suricata/bin/suricata"
SURICATA_CONF="$HOME/.local/suricata/etc/suricata/suricata.yaml"
PCAP_DIR="${CASCADE_FP_ROOT:-$HOME/NetSec-Project}/dataset/PCAP"
LOG_DIR="${CASCADE_FP_ROOT:-$HOME/NetSec-Project}/suricata-logs"
COMBINED_EVE="$LOG_DIR/eve_combined.json"     # <- this is what the evaluation notebook reads
# ---------------------------------------------------------------

# Optional: refresh rules before the real run, so the baseline reflects a current
# out-of-the-box ruleset rather than whatever shipped with the tarball. Uncomment if
# you haven't run suricata-update recently.
# suricata-update \
#     --suricata "$SURICATA_BIN" \
#     --suricata-conf "$SURICATA_CONF"

if [ ! -x "$SURICATA_BIN" ]; then
    echo "ERROR: Suricata binary not found or not executable at $SURICATA_BIN" >&2
    exit 1
fi
if [ ! -f "$SURICATA_CONF" ]; then
    echo "ERROR: Suricata config not found at $SURICATA_CONF" >&2
    exit 1
fi

mkdir -p "$LOG_DIR"

shopt -s nullglob
pcaps=("$PCAP_DIR"/*.pcap "$PCAP_DIR"/*.pcapng)
shopt -u nullglob

if [ ${#pcaps[@]} -eq 0 ]; then
    echo "ERROR: no .pcap/.pcapng files found in $PCAP_DIR" >&2
    echo "Edit PCAP_DIR at the top of this script to point at your downloaded pcap(s)." >&2
    exit 1
fi

echo "Found ${#pcaps[@]} pcap file(s) in $PCAP_DIR:"
printf '  %s\n' "${pcaps[@]}"
echo

: > "$COMBINED_EVE"   # truncate/create the combined output file

for pcap in "${pcaps[@]}"; do
    name=$(basename "$pcap")
    out_dir="$LOG_DIR/${name%.*}"
    mkdir -p "$out_dir"

    echo "==> Running Suricata on $name ..."
    "$SURICATA_BIN" -c "$SURICATA_CONF" -r "$pcap" -l "$out_dir" -k none

    if [ -f "$out_dir/eve.json" ]; then
        cat "$out_dir/eve.json" >> "$COMBINED_EVE"
        n_alerts=$(grep -c '"event_type":"alert"' "$out_dir/eve.json" || true)
        echo "    -> ${n_alerts} alert(s) in $name (full log: $out_dir/eve.json)"
    else
        echo "    WARNING: no eve.json produced for $name" >&2
    fi
    echo
done

total_alerts=$(grep -c '"event_type":"alert"' "$COMBINED_EVE" || true)
echo "Done."
echo "Combined eve.json: $COMBINED_EVE"
echo "Total alerts across all pcaps: $total_alerts"
echo
echo "This path is already the default SURICATA_EVE_JSON in 02_suricata_evaluation.ipynb —"
echo "no notebook edit needed unless you changed LOG_DIR/COMBINED_EVE above."
