#!/usr/bin/env bash
# time_suricata.sh: time Suricata on a few pcaps, using the SAME command as run_suricata_fixed.sh.
#
# Run it pinned to the same cores as the ML timing, when the machine is quiet:
#   taskset -c 0-7 bash time_suricata.sh 3
# The argument is how many pcaps to time (default 3, spread evenly over the list).
#
# Output: timing/suricata_timing.csv, one row per pcap, and a summary in the same units as the ML timing.
# Logs go to a temporary folder, so your real suricata-logs-homenet results are not touched.
set -euo pipefail

SURICATA_BIN="${SURICATA_BIN:-$HOME/.local/suricata/bin/suricata}"
SURICATA_CONF="${SURICATA_CONF:-$HOME/.local/suricata/etc/suricata/suricata.yaml}"
PCAP_DIR="${PCAP_DIR:-$HOME/NetSec-Project/dataset/PCAP}"
HOME_NET="${HOME_NET:-[149.171.0.0/16,59.166.0.0/16,10.0.0.0/8]}"
OUT="${OUT:-$HOME/NetSec-Project/timing/suricata_timing.csv}"
FLOWS_TOTAL="${FLOWS_TOTAL:-2390275}"          # flows in NF-UNSW-NB15-v2, for the per-million-flows figure
N="${1:-3}"

[ -x "$SURICATA_BIN" ] || { echo "ERROR: Suricata binary not found at $SURICATA_BIN" >&2; exit 1; }
[ -f "$SURICATA_CONF" ] || { echo "ERROR: Suricata config not found at $SURICATA_CONF" >&2; exit 1; }
mkdir -p "$(dirname "$OUT")"

mapfile -d '' pcaps < <(find "$PCAP_DIR" -type f \( -iname '*.pcap' -o -iname '*.pcapng' \) -print0 | sort -z)
total=${#pcaps[@]}
[ "$total" -gt 0 ] || { echo "ERROR: no pcaps under $PCAP_DIR" >&2; exit 1; }
[ "$N" -le "$total" ] || N=$total
total_bytes=$(find "$PCAP_DIR" -type f \( -iname '*.pcap' -o -iname '*.pcapng' \) -printf '%s\n' | awk '{s+=$1} END {printf "%.0f", s}')
la=$(cut -d' ' -f1 /proc/loadavg 2>/dev/null || echo "?")
echo "Machine: $(hostname) | CPUs allowed to this process: $(nproc) | 1-minute load average: $la"
echo "Timing $N of $total pcaps (total pcap data: $(awk -v b="$total_bytes" 'BEGIN {printf "%.1f", b/1e9}') GB)"
echo "pcap,bytes,packets,real_s,user_s,sys_s,cpu_s,cores_used,packets_per_s,mbit_per_s,cpu_s_per_gb" > "$OUT"

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
TIMEFORMAT='%R %U %S'
for ((k = 0; k < N; k++)); do
    idx=$(( k * total / N ))
    pcap="${pcaps[$idx]}"
    d="$tmp/run_$k"; mkdir -p "$d"
    bytes=$(stat -c %s "$pcap")
    echo "[$((k + 1))/$N] $pcap"
    t=$( { time "$SURICATA_BIN" -c "$SURICATA_CONF" -r "$pcap" -l "$d" -k none \
              --set "vars.address-groups.HOME_NET=$HOME_NET" > "$d/console.txt" 2>&1 ; } 2>&1 )
    read -r real user sys <<< "$t"
    # packet count from Suricata's own counters (last 'decoder.pkts' line in stats.log)
    pkts=$(awk -F'|' '/^decoder\.pkts[ ]/ {gsub(/ /, "", $3); v=$3} END {print (v == "" ? "NA" : v)}' "$d/stats.log" 2>/dev/null || echo NA)
    awk -v pcap="$pcap" -v bytes="$bytes" -v pkts="$pkts" -v real="$real" -v user="$user" -v sys="$sys" 'BEGIN {
        cpu = user + sys; gb = bytes / 1e9
        pps = (pkts == "NA") ? "NA" : sprintf("%.0f", pkts / real)
        printf "\"%s\",%d,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%s,%.1f,%.1f\n", pcap, bytes, pkts, real, user, sys, cpu, cpu / real, pps, bytes * 8 / 1e6 / real, cpu / gb }' >> "$OUT"
    tail -n 1 "$OUT" | awk -F, '{printf "    %.1f s wall, %.1f CPU-s, %.2f cores, %.1f Mbit/s\n", $4, $7, $8, $10}'
done

echo
awk -F, -v total_bytes="$total_bytes" -v flows="$FLOWS_TOTAL" 'NR > 1 { n++; cps[n] = $11; pps[n] = $9; cores += $8 }
  END {
    # median CPU-seconds per GB over the timed pcaps
    for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++) if (cps[j] < cps[i]) { t = cps[i]; cps[i] = cps[j]; cps[j] = t }
    med = (n % 2) ? cps[(n + 1) / 2] : (cps[n / 2] + cps[n / 2 + 1]) / 2
    est_cpu = med * total_bytes / 1e9
    printf "Median over %d pcaps: %.1f CPU-seconds per GB of pcap, %.2f cores used on average\n", n, med, cores / n
    printf "Extrapolated to all %.1f GB of pcaps: about %.0f CPU-seconds, i.e. %.0f CPU-seconds per 1M flows (%d flows)\n", total_bytes / 1e9, est_cpu, est_cpu / (flows / 1e6), flows
    print "Assumptions: the timed pcaps are representative of the rest, and one NetFlow record per connection."
    print "Suricata times PACKET parsing plus rule matching. The ML timing starts from flow features, so it excludes feature extraction."
    print "Do not present the two as a like-for-like speed ratio. Present each in its own unit and state this difference."
  }' "$OUT"
echo "Wrote $OUT"
