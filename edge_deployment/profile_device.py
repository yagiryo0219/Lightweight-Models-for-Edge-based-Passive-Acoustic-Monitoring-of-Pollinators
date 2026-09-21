"""Profile all 6 model presets (fp32 + INT8) on an arbitrary Edge Impulse
device string, given as a CLI argument, so exploring a new device tier
doesn't require a new hardcoded-device file each time.

Usage: poetry run python profile_device.py <device-id>
Output: outputs/profile_<device-id>_results.csv (device-id with "-" -> "_")

Reuses PRESETS/extract_metrics from profile_all.py. Same resumable +
per-row error handling pattern as profile_all.py.
"""

import csv
import os
import sys
from pathlib import Path

import edgeimpulse as ei
from dotenv import load_dotenv

from profile_all import PRESETS, extract_metrics

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
API_KEY = os.environ["edge_impulse_api_key"]

PROFILE_TIMEOUT_SEC = 900

FIELDNAMES = [
    "model", "variant", "device", "tflite_file_size_bytes",
    "ram_bytes_tflite", "rom_bytes_tflite", "arena_bytes_tflite",
    "ram_bytes_eon", "rom_bytes_eon", "arena_bytes_eon",
    "ram_bytes_eonRamOptimized", "rom_bytes_eonRamOptimized", "arena_bytes_eonRamOptimized",
    "latency_ms", "supported", "error",
]


def load_completed_rows(out_csv: Path) -> dict:
    completed = {}
    if not out_csv.exists():
        return completed
    with open(out_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("latency_ms"):
                completed[(row["model"], row["variant"])] = row
    return completed


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: profile_device.py <device-id>")
    device = sys.argv[1]

    out_csv = HERE / "outputs" / f"profile_{device.replace('-', '_')}_results.csv"
    completed = load_completed_rows(out_csv)
    if completed:
        print(f"Resuming: {len(completed)} rows already completed in {out_csv}, will be skipped.", flush=True)

    all_rows = []
    for model_name, variants in PRESETS.items():
        for variant, path in variants.items():
            file_path = HERE / path
            if not file_path.exists():
                raise FileNotFoundError(file_path)
            key = (model_name, variant)
            if key in completed:
                all_rows.append(completed[key])
                continue

            print(f"Profiling {model_name} [{variant}] on {device} ...", flush=True)
            try:
                result = ei.model.profile(
                    model=str(file_path), device=device, api_key=API_KEY,
                    timeout_sec=PROFILE_TIMEOUT_SEC,
                )
                m = extract_metrics(result, "float32" if variant == "fp32" else "int8")
                row = {"model": model_name, "variant": variant, "device": device, **m}
                print(f"  -> ram(tflite)={m['ram_bytes_tflite']} rom(tflite)={m['rom_bytes_tflite']} "
                      f"latency_ms={m['latency_ms']} supported={m['supported']} "
                      f"error={m['error']!r}", flush=True)
            except Exception as e:
                print(f"  -> FAILED: {type(e).__name__}: {e}", flush=True)
                row = {k: None for k in FIELDNAMES}
                row.update({"model": model_name, "variant": variant, "device": device,
                            "error": f"{type(e).__name__}: {e}"})

            all_rows.append(row)
            with open(out_csv, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writeheader()
                writer.writerows(all_rows)

    # Unconditional final write: if the last item(s) in the loop were
    # resumed (skipped via `continue`), no write happens on that iteration,
    # so without this, resumed trailing rows silently never reach disk even
    # though they're in all_rows and get counted in the summary below.
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_rows)

    n_ok = sum(1 for r in all_rows if r.get("latency_ms"))
    print(f"\nSaved {len(all_rows)} rows to {out_csv} ({n_ok} succeeded, {len(all_rows) - n_ok} failed)", flush=True)


if __name__ == "__main__":
    main()
