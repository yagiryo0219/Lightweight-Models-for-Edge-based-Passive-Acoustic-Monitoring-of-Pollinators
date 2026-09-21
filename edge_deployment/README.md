# edge_deployment

Code used to produce the hardware-deployment results in the paper (Table 17:
simulated ROM/RAM and per-inference latency on a Basic MCU, a High-end MCU,
and an MPU). It converts the trained PyTorch checkpoints to TFLite, applies
INT8 post-training quantization, validates numerical parity against the
original PyTorch models, and profiles the resulting `.tflite` files via the
[Edge Impulse](https://edgeimpulse.com) API.

## Setup

Requires Python 3.13 (pinned in `pyproject.toml`; newer `numpy`/`tensorflow`
releases require 3.13+, while `torchvision` caps below 3.14).

```bash
cd edge_deployment
poetry install
```

Profiling against Edge Impulse requires an API key. Create `.env` with:

```
edge_impulse_api_key=<your key>
```

## 1. Convert checkpoints to TFLite

```bash
poetry run python convert_to_tflite.py --preset resnet9              --real-data ../data/ulaval.dat
poetry run python convert_to_tflite.py --preset mobilenetv2          --real-data ../data/ulaval.dat
poetry run python convert_to_tflite.py --preset shufflenetv2         --real-data ../data/ulaval.dat
poetry run python convert_to_tflite.py --preset beenetnormal         --real-data ../data/ulaval.dat
poetry run python convert_to_tflite.py --preset mobilenetv2_pruned10 --real-data ../data/ulaval.dat
poetry run python convert_to_tflite.py --preset beenetnormal_pruned10 --real-data ../data/ulaval.dat
```

Each run does: load checkpoint -> export ONNX -> simplify (onnxsim) ->
convert to a TensorFlow SavedModel (onnx2tf) -> INT8 post-training
quantization (representative dataset from `--real-data`) -> validate the
fp32 and INT8 TFLite outputs against the original PyTorch model (`--tol`,
default 0.05 max abs diff). The checkpoint presets are defined in
`checkpoints.py`. Outputs go to `outputs/<preset>/` (gitignored; rerun the
commands above to regenerate).

Run `poetry run python convert_to_tflite.py --help` for all options.

## 2. Profile on target hardware

`run_final_profiling.sh` reproduces the exact profiling used for the paper's
Table 17, across the three hardware tiers actually reported there
(`arduino-nano-33-ble` = Basic MCU, `ambiq-apollo5` = High-end MCU,
`raspberry-pi-4` = MPU):

```bash
./run_final_profiling.sh
```

This calls `profile_all.py` (Basic MCU + MPU) and `profile_device.py
ambiq-apollo5` (High-end MCU), writing `outputs/profile_all_results.csv` and
`outputs/profile_ambiq_apollo5_results.csv`. Both scripts are resumable:
already-completed rows are skipped on a rerun, and per-model failures are
recorded as an explicit error row rather than crashing the whole sweep.

`profile_device.py <device-id>` also works standalone for any other Edge
Impulse device string (see `edgeimpulse.model.list_profile_devices()`), e.g.
to explore a hardware tier beyond the three used in the paper.

## Known limitations

- ShuffleNetV2's INT8 model fails to run under Edge Impulse's XNNPACK
  delegate on-device (unrelated to conversion correctness); see the paper's
  Table 17 footnotes.
- Preprocessing (mel-spectrogram generation) is not included in the
  simulated latency figures - only the neural-network inference stage is
  profiled.
