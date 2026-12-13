# edge_deployment

Code for the hardware-deployment results in the paper (Table 17). It converts the trained PyTorch models to TFLite (FP32 and INT8) and estimates ROM, RAM, and latency on a Basic MCU, a High-end MCU, and an MPU with [Edge Impulse](https://edgeimpulse.com).

## Setup

Requires Python 3.13 and Poetry.

```bash
cd edge_deployment
poetry install
```

Put the Edge Impulse API keys in `.env`:

```
edge_impulse_api_key=<key>        # model profiling
edge_impulse_mfe_api_key=<key>    # mel-spectrogram estimate (Admin role)
```

## Convert models to TFLite

```bash
poetry run python convert_to_tflite.py --preset <preset> --real-data ../data/ulaval.dat
```

The presets are defined in `checkpoints.py`: `resnet9`, `mobilenetv2`, `shufflenetv2`, `beenetnormal`, `mobilenetv2_pruned10`, and `beenetnormal_pruned10`. Each run exports the model to TFLite, applies INT8 quantization, and checks the outputs against the PyTorch model. Outputs go to `outputs/<preset>/`.

## Profile the models (Table 17)

```bash
./run_final_profiling.sh
```

This profiles each model on `arduino-nano-33-ble` (Basic MCU), `ambiq-apollo5` (High-end MCU), and `raspberry-pi-4` (MPU), and writes the results to `outputs/profile_*_results.csv`.

## Estimate mel-spectrogram latency

Table 17 covers inference only. The cost of computing the mel-spectrogram is estimated with Edge Impulse's built-in MFE block. First, set up a separate project in Edge Impulse Studio:

- Select any target device on the Dashboard.
- Upload `ei_test_buzz_16k_4s.wav` (a 4 s synthetic signal) to the training set.
- Create an impulse with a 4000 ms window, a 2000 ms increase, 16 kHz, an Audio (MFE) block, and a Classification block (never trained).

Then run:

```bash
poetry run python profile_mfe.py
```

The script runs the MFE block on the sample with the parameters in `PARAMS`, which match our preprocessing except for the FFT length (2048 instead of 2000, because the block requires a power of two). The parameters are not saved to the project. For each hardware tier of Table 17, it records the estimated processing time and peak RAM for one 4 s window to `mfe_results/`, and then restores the project's target device.

## Known limitations

- ShuffleNetV2 INT8 fails to run under Edge Impulse's XNNPACK delegate