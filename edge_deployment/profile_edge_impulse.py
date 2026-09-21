"""Profile a converted TFLite model on Edge Impulse, from the command line.

Reads the API key from edge_deployment/.env (key: edge_impulse_api_key) and
profiles a TFLite model produced by convert_to_tflite.py. No fallback on
missing config or API errors: if the key is missing or the request fails,
this raises and stops rather than silently skipping the profile.

edgeimpulse.model.profile() (the documented convenience function) always
uploads with representative_data=None - it has no parameter for supplying
real data. The lower-level functions it wraps (upload_pretrained_model_and_data
+ LearnApi.profile_pretrained_model) do accept a representative_data array,
so --real-data reimplements profile()'s internals with that filled in.
"""

import argparse
import os
import tempfile
from pathlib import Path

import edgeimpulse
import numpy as np
from dotenv import load_dotenv
from edgeimpulse.model._functions.profile import ProfileResponse
from edgeimpulse.util import (
    check_response_errors,
    configure_generic_client,
    default_project_id_for,
    get_profile_devices,
    poll,
    upload_pretrained_model_and_data,
)
from edgeimpulse_api import JobsApi, LearnApi

from convert_to_tflite import load_real_spectrograms

HERE = Path(__file__).resolve().parent


def profile_with_data(model_path: Path, device, api_key: str,
                       representative_data) -> ProfileResponse:
    """Reimplementation of edgeimpulse.model.profile() that forwards
    representative_data instead of hardcoding it to None."""
    client = configure_generic_client(key=api_key, host=edgeimpulse.API_ENDPOINT)
    jobs = JobsApi(client)
    learn = LearnApi(client)
    project_id = default_project_id_for(client)

    if device:
        profile_devices = get_profile_devices(client, project_id)
        if device not in profile_devices:
            raise ValueError(f"unknown device {device!r}; valid devices: {profile_devices}")

    with tempfile.TemporaryDirectory() as tempdir:
        upload_pretrained_model_and_data(
            tempdir=tempdir,
            client=client,
            project_id=project_id,
            model=str(model_path),
            device=device,
            representative_data=representative_data,
        )

    profile_response = learn.profile_pretrained_model(project_id)
    check_response_errors(profile_response)
    job_id = profile_response.id

    poll(jobs_client=jobs, project_id=project_id, job_id=job_id, timeout_sec=None)

    get_pretrained_model_response = learn.get_pretrained_model_info(project_id)
    check_response_errors(get_pretrained_model_response)
    return ProfileResponse.from_dict(get_pretrained_model_response.to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="path to a .tflite file")
    parser.add_argument("--device", default=None,
                         help="device id from edgeimpulse.model.list_profile_devices(); "
                              "omit to profile across the default device categories")
    parser.add_argument("--real-data", type=Path, default=None,
                         help="path to a gnezdilnice_databuilder.py-format .dat file to use as "
                              "representative_data instead of no data at all")
    parser.add_argument("--real-data-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    load_dotenv(HERE / ".env")
    api_key = os.environ["edge_impulse_api_key"]

    if not args.model.exists():
        raise FileNotFoundError(args.model)

    representative_data = None
    if args.real_data is not None:
        data_nchw = load_real_spectrograms(args.real_data)  # (N, 1, 128, 128)
        rng = np.random.default_rng(args.seed)
        indices = rng.permutation(data_nchw.shape[0])[: args.real_data_samples]
        representative_data = np.transpose(data_nchw[indices], (0, 2, 3, 1))  # -> NHWC
        print(f"Using {representative_data.shape[0]} real spectrograms from {args.real_data} "
              f"as representative_data, shape={representative_data.shape}")

    print(f"Profiling {args.model} on device={args.device!r} ...")
    if representative_data is None:
        result = edgeimpulse.model.profile(model=str(args.model), device=args.device, api_key=api_key)
    else:
        result = profile_with_data(args.model, args.device, api_key, representative_data)
    result.summary()


if __name__ == "__main__":
    main()
