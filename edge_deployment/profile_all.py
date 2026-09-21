"""Profile all 6 model presets (fp32 + INT8) on two devices via Edge Impulse.

Resumable: rows already present in outputs/profile_all_results.csv (from a
prior run) are skipped, so a restart after a transient network failure
doesn't redo already-completed profiling calls. A missing model file still
raises immediately (that is a real bug, not a transient issue).

Per-row failures (job timeout, network error, etc.) do NOT crash the whole
sweep - they are caught, printed in full, and written to the CSV as an
explicit error row (latency_ms etc. left blank, the exception message in the
"error" column) so a failure is always visible in the output, never silently
dropped. Re-running the script will retry any row recorded as an error,
since only rows with a non-null latency_ms count as "already done" for the
skip-resume logic above.
"""

import csv
import os
from pathlib import Path

import edgeimpulse as ei
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
API_KEY = os.environ["edge_impulse_api_key"]

PROFILE_TIMEOUT_SEC = 900

# The two hardware tiers actually reported in the paper (Table 17: Basic MCU,
# MPU); the High-end MCU tier (ambiq-apollo5) is profiled separately via
# profile_device.py.
DEVICES = ["arduino-nano-33-ble", "raspberry-pi-4"]

PRESETS = {
    "resnet9": {
        "fp32": "outputs/resnet9/saved_model/model_sim_float32.tflite",
        "int8": "outputs/resnet9/model_int8.tflite",
    },
    "mobilenetv2": {
        "fp32": "outputs/mobilenetv2/saved_model/model_sim_float32.tflite",
        "int8": "outputs/mobilenetv2/model_int8.tflite",
    },
    "shufflenetv2": {
        "fp32": "outputs/shufflenetv2/saved_model/model_sim_float32.tflite",
        "int8": "outputs/shufflenetv2/model_int8.tflite",
    },
    "beenetnormal": {
        "fp32": "outputs/beenetnormal/saved_model/model_sim_float32.tflite",
        "int8": "outputs/beenetnormal/model_int8.tflite",
    },
    "mobilenetv2_pruned10": {
        "fp32": "outputs/mobilenetv2_pruned10/saved_model/model_sim_float32.tflite",
        "int8": "outputs/mobilenetv2_pruned10/model_int8.tflite",
    },
    "beenetnormal_pruned10": {
        "fp32": "outputs/beenetnormal_pruned10/saved_model/model_sim_float32.tflite",
        "int8": "outputs/beenetnormal_pruned10/model_int8.tflite",
    },
}


def extract_metrics(result, variant: str) -> dict:
    d = result.to_dict()
    info = d["model"]["profileInfo"][variant]
    memory = info.get("memory", {})
    m = {
        "tflite_file_size_bytes": info.get("tfliteFileSizeBytes"),
        "latency_ms": info.get("timePerInferenceMs"),
        "supported": info.get("isSupportedOnMcu"),
        "error": info.get("mcuSupportError"),
    }
    # Edge Impulse reports 3 compiled variants with different RAM/ROM/arena
    # tradeoffs: plain "tflite" (interpreter-based), "eon" (their compiler,
    # no interpreter overhead), "eonRamOptimized" (eon + smaller peak RAM,
    # usually at some ROM/latency cost). Capture all 3, not just "tflite".
    for compiler in ("tflite", "eon", "eonRamOptimized"):
        c = memory.get(compiler, {})
        m[f"ram_bytes_{compiler}"] = c.get("ram")
        m[f"rom_bytes_{compiler}"] = c.get("rom")
        m[f"arena_bytes_{compiler}"] = c.get("arenaSize")
    return m


FIELDNAMES = [
    "model", "variant", "device", "tflite_file_size_bytes",
    "ram_bytes_tflite", "rom_bytes_tflite", "arena_bytes_tflite",
    "ram_bytes_eon", "rom_bytes_eon", "arena_bytes_eon",
    "ram_bytes_eonRamOptimized", "rom_bytes_eonRamOptimized", "arena_bytes_eonRamOptimized",
    "latency_ms", "supported", "error",
]


def load_completed_rows(out_csv: Path) -> dict:
    """Return {(model, variant, device): row} for rows that have a real
    latency_ms (i.e. actually succeeded), from a prior run's CSV."""
    completed = {}
    if not out_csv.exists():
        return completed
    with open(out_csv, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("latency_ms"):
                completed[(row["model"], row["variant"], row["device"])] = row
    return completed


def main():
    out_csv = HERE / "outputs" / "profile_all_results.csv"
    completed = load_completed_rows(out_csv)
    if completed:
        print(f"Resuming: {len(completed)} rows already completed in {out_csv}, will be skipped.", flush=True)

    all_rows = []
    for model_name, variants in PRESETS.items():
        for variant, path in variants.items():
            file_path = HERE / path
            if not file_path.exists():
                raise FileNotFoundError(file_path)
            for device in DEVICES:
                key = (model_name, variant, device)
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
                          f"latency_ms={m['latency_ms']} supported={m['supported']}", flush=True)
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
