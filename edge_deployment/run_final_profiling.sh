#!/bin/bash
# Runs the hardware profiling reported in the paper's Table 17, across the
# three tiers used there: arduino-nano-33-ble (Basic MCU) and raspberry-pi-4
# (MPU) via profile_all.py, then ambiq-apollo5 (High-end MCU) via
# profile_device.py.
#
# Steps run strictly sequentially: concurrent profile() calls against the
# same Edge Impulse project are not reliable.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

mkdir -p outputs/_pre_final_backup
ts=$(date +%s 2>/dev/null || echo "prev")
for f in profile_all_results.csv profile_ambiq_apollo5_results.csv; do
  if [ -f "outputs/$f" ]; then
    mv "outputs/$f" "outputs/_pre_final_backup/${f}.${ts}.bak"
    echo "[run_final_profiling] backed up outputs/$f"
  fi
done

echo "[run_final_profiling] ===== Step 1/2: profile_all.py (arduino-nano-33-ble + raspberry-pi-4) ====="
poetry run python -u profile_all.py

echo "[run_final_profiling] ===== Step 2/2: profile_device.py ambiq-apollo5 ====="
poetry run python -u profile_device.py ambiq-apollo5

echo "[run_final_profiling] ALL DONE."
echo "--- final row counts ---"
for f in outputs/profile_all_results.csv outputs/profile_ambiq_apollo5_results.csv; do
  echo "$f: $(($(wc -l < "$f") - 1)) data rows"
done
