import copy
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import edgeimpulse_api as ei
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

OUT_DIR = HERE / "mfe_results"
LOG_CSV = OUT_DIR / "mfe_latency_log.csv"
SAMPLE_FILENAME = "ei_test_buzz_16k_4s"

PARAMS = {
    "frame_length": "0.125",
    "frame_stride": "0.03125",
    "num_filters": "128",
    "fft_length": "2048",
    "low_frequency": "50",
    "high_frequency": "1450",
    "noise_floor_db": "-52",
    "win_size": "101",
}

# Hardware tiers of Table 17.
DEVICES = {
    "arduino-nano-33-ble": "Basic MCU",
    "ambiq-apollo5": "High-end MCU",
    "raspberry-pi-4": "MPU",
}


def main():
    key = os.environ.get("edge_impulse_mfe_api_key")
    if not key:
        sys.exit("edge_impulse_mfe_api_key is not set in .env")
    cfg = ei.Configuration(host="https://studio.edgeimpulse.com/v1")
    cfg.api_key["ApiKeyAuthentication"] = key
    client = ei.ApiClient(cfg)
    projects_api, dsp_api = ei.ProjectsApi(client), ei.DSPApi(client)

    try:
        projects = projects_api.list_projects().projects
        if len(projects) != 1:
            sys.exit(f"the API key gives access to {len(projects)} projects; expected 1")
        project = projects[0]
        info = projects_api.get_project_info(project.id).to_dict()
    except ei.exceptions.ForbiddenException as e:
        sys.exit(f"403 Forbidden: {e.body}\nCreate an Admin-role key: Dashboard -> Keys.")

    impulse = ei.ImpulseApi(client).get_impulse(project.id).to_dict()["impulse"]
    mfe = [b for b in impulse["dspBlocks"] if b["type"] == "mfe"]
    if len(mfe) != 1:
        sys.exit(f"expected one MFE block in the impulse, found {len(mfe)}")
    samples = ei.RawDataApi(client).list_samples(project.id, category="training").to_dict()["samples"]
    sample = next((s for s in samples if s["filename"] == SAMPLE_FILENAME), None)
    if sample is None:
        sys.exit(f"upload {SAMPLE_FILENAME}.wav to the training set first")
    original_target = info.get("targetConstraints")
    if not (original_target and original_target.get("targetDevices")):
        sys.exit("select a target device on the project's Dashboard first")

    results = []
    try:
        for device, tier in DEVICES.items():
            target = copy.deepcopy(original_target)
            target["targetDevices"][0]["latencyDevice"] = device
            projects_api.set_target_constraints(project.id, ei.TargetConstraints.from_dict(target))
            run = dsp_api.run_dsp_sample_slice(
                project.id, mfe[0]["id"], sample["id"], 0,
                ei.DspRunRequestWithoutFeatures(params=PARAMS, store=False),
            )
            results.append({
                "tier": tier,
                "device": device,
                "latency_ms": run.performance.latency,
                "ram_bytes": run.performance.ram,
                "n_features": len(run.features),  # frames x filters
            })
    finally:
        projects_api.set_target_constraints(project.id, ei.TargetConstraints.from_dict(original_target))

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_file = OUT_DIR / "raw" / f"mfe_{timestamp.replace('-', '').replace(':', '')}.json"
    raw_file.parent.mkdir(parents=True, exist_ok=True)
    raw_file.write_text(json.dumps({
        "timestamp_utc": timestamp,
        "edgeimpulse_api_version": ei.__version__,
        "project": {"id": project.id, "name": project.name},
        "input_block": impulse["inputBlocks"],
        "mfe_block": mfe[0],
        "sample": {k: sample.get(k) for k in ("id", "filename", "totalLengthMs", "frequency")},
        "params": PARAMS,
        "results": results,
    }, indent=2, default=str) + "\n")

    new_log = not LOG_CSV.exists()
    with open(LOG_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["timestamp_utc", *results[0], "raw_file"])
        if new_log:
            writer.writeheader()
        for r in results:
            writer.writerow({"timestamp_utc": timestamp, **r,
                             "raw_file": raw_file.relative_to(HERE).as_posix()})

    for r in results:
        print(f"{r['tier']:12s} {r['device']:20s} {r['latency_ms']:5d} ms  "
              f"{r['ram_bytes'] / 1024:.0f} KB  ({r['n_features']} features)")
    print(f"Saved {raw_file.relative_to(HERE)}")


if __name__ == "__main__":
    main()
