"""PyTorch -> ONNX -> TensorFlow -> TFLite conversion pipeline.

Converts a trained PyTorch checkpoint (fp32, non-pruned or structurally
pruned) from the paper's model zoo into a float32 and an INT8
post-training-quantized TFLite model, and validates that the converted
models numerically match the original PyTorch model before trusting them
for any downstream hardware profiling.

Runs inside the edge_deployment/ Poetry environment, fully isolated from
the repository's training environment (Python 3.8 / PyTorch 1.13.1). Only
``gnezdilnice_models.py`` is imported directly from the repository root
(via sys.path), since it is needed to reconstruct model architectures and
to unpickle structurally-pruned full-model checkpoints.

--real-data must point at a preprocessed spectrogram .dat file (the
zlib+pickle format produced by gnezdilnice_databuilder.py, a dict with a
``data`` key holding an (N, 128, 128) float32 array); it is used for both
INT8 calibration and validation.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import gnezdilnice_models as gm  # noqa: E402  (needed for factory calls and to unpickle pruned checkpoints)

INPUT_SHAPE_NCHW = (1, 1, 128, 128)  # matches torch_pruning's example_inputs in compression/pruning.py

FACTORIES = {
    "resnet9": lambda: gm.ResNet9(num_classes=2, quantize=False),
    "mobilenetv2": lambda: gm.MobileNetV2Model(num_classes=2, quantize=False),
    "shufflenetv2": lambda: gm.ShuffleNetV2Model(num_classes=2, quantize=False),
    "beenetnormal": lambda: gm.BeeNetNormalModel(num_classes=2, quantize=False),
}


def strip_module_prefix(state_dict):
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def load_model(model_name: str, checkpoint_path: Path, pruned: bool) -> nn.Module:
    if pruned:
        model = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(model, nn.DataParallel):
            model = model.module
    else:
        if model_name not in FACTORIES:
            raise ValueError(f"Unknown model: {model_name}")
        model = FACTORIES[model_name]()
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if not isinstance(state_dict, dict):
            raise ValueError(
                f"{checkpoint_path} did not contain a state_dict. "
                "Pass --pruned if this is a model_pruned_full.pth / full pickled model."
            )
        model.load_state_dict(strip_module_prefix(state_dict))
    model.eval()
    return model


def export_onnx(model: nn.Module, onnx_path: Path) -> None:
    dummy = torch.randn(*INPUT_SHAPE_NCHW)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,  # keep the legacy single-file exporter; onnx2tf is not yet validated against
    )                   # the newer dynamo exporter's external-data (.onnx + .onnx.data) output format


def simplify_onnx(onnx_path: Path, onnx_sim_path: Path) -> None:
    import onnx
    from onnxsim import simplify

    model = onnx.load(str(onnx_path))
    model_simplified, ok = simplify(model)
    if not ok:
        raise RuntimeError(f"onnxsim could not validate the simplified graph for {onnx_path}")
    onnx.save(model_simplified, str(onnx_sim_path))


def convert_onnx_to_tf(onnx_sim_path: Path, tf_dir: Path) -> None:
    import onnx2tf

    onnx2tf.convert(
        input_onnx_file_path=str(onnx_sim_path),
        output_folder_path=str(tf_dir),
        tflite_backend="tf_converter",  # produces a real SavedModel (not just flatbuffer_direct .tflite),
        non_verbose=True,               # so we can drive our own INT8 post-training quantization below
    )


def load_real_spectrograms(dat_path: Path) -> np.ndarray:
    import pickle
    import zlib

    raw = dat_path.read_bytes()
    obj = pickle.loads(zlib.decompress(raw))
    if not isinstance(obj, dict) or "data" not in obj:
        raise ValueError(f"{dat_path} did not unpickle to a dict with a 'data' key")
    data = np.asarray(obj["data"], dtype=np.float32)
    if data.ndim != 3:
        raise ValueError(f"expected an (N, H, W) spectrogram array in {dat_path}, got shape {data.shape}")
    return data[:, np.newaxis, :, :]  # (N, 1, H, W) NCHW


def build_batches(n: int, seed: int, real_data: np.ndarray, offset: int) -> list:
    n_total = real_data.shape[0]
    if offset + n > n_total:
        raise ValueError(
            f"requested {n} samples at offset {offset} but the real dataset only has "
            f"{n_total} samples ({offset + n} needed in total); reduce "
            "--calibration-samples/--validation-samples or provide a larger dataset"
        )
    order = np.random.default_rng(seed).permutation(n_total)
    indices = order[offset:offset + n]
    return [real_data[i:i + 1] for i in indices]


def quantize_int8(tf_dir: Path, int8_tflite_path: Path, calibration_batches_nchw: list) -> None:
    import tensorflow as tf

    def representative_dataset():
        for x_nchw in calibration_batches_nchw:
            yield [np.transpose(x_nchw, (0, 2, 3, 1))]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(tf_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite_model = converter.convert()
    int8_tflite_path.parent.mkdir(parents=True, exist_ok=True)
    int8_tflite_path.write_bytes(tflite_model)


def _make_interpreter(model_path: Path):
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    return interp


def validate(model: nn.Module, fp32_tflite_path: Path, int8_tflite_path: Path,
             validation_batches_nchw: list, tol: float) -> dict:
    interp_fp32 = _make_interpreter(fp32_tflite_path)
    in_fp32 = interp_fp32.get_input_details()[0]
    out_fp32 = interp_fp32.get_output_details()[0]

    interp_int8 = _make_interpreter(int8_tflite_path)
    in_int8 = interp_int8.get_input_details()[0]
    out_int8 = interp_int8.get_output_details()[0]
    in_scale, in_zp = in_int8["quantization"]
    out_scale, out_zp = out_int8["quantization"]

    diffs_fp32 = []
    diffs_int8 = []
    input_clip_count = 0
    input_total_count = 0
    output_clip_count = 0
    output_total_count = 0
    for x_nchw in validation_batches_nchw:
        with torch.no_grad():
            pt_out = model(torch.from_numpy(x_nchw)).numpy()[0]

        x_nhwc = np.transpose(x_nchw, (0, 2, 3, 1))

        interp_fp32.set_tensor(in_fp32["index"], x_nhwc)
        interp_fp32.invoke()
        tf_out = interp_fp32.get_tensor(out_fp32["index"])[0]
        diffs_fp32.append(float(np.max(np.abs(pt_out - tf_out))))

        # Saturating quantization: real hardware clips out-of-range values to
        # the int8 domain rather than wrapping around, so this must clip too
        # (an unclipped np.round(...).astype(np.int8) silently wraps on
        # overflow, e.g. 130 -> -126, instead of raising or saturating).
        x_q_unclipped = np.round(x_nhwc / in_scale + in_zp)
        input_clip_count += int(np.sum((x_q_unclipped < -128) | (x_q_unclipped > 127)))
        input_total_count += x_q_unclipped.size
        x_q = np.clip(x_q_unclipped, -128, 127).astype(np.int8)

        interp_int8.set_tensor(in_int8["index"], x_q)
        interp_int8.invoke()
        out_q = interp_int8.get_tensor(out_int8["index"])[0]
        out_deq = (out_q.astype(np.float32) - out_zp) * out_scale
        diffs_int8.append(float(np.max(np.abs(pt_out - out_deq))))

        # The interpreter's raw int8 output already saturated internally if
        # pt_out fell outside the calibrated range; detect that here so it is
        # visible rather than folded silently into the diff number.
        output_clip_count += int(np.sum((out_q == -128) | (out_q == 127)))
        output_total_count += out_q.size

    return {
        "max_abs_diff_fp32": max(diffs_fp32),
        "mean_abs_diff_fp32": float(np.mean(diffs_fp32)),
        "median_abs_diff_fp32": float(np.median(diffs_fp32)),
        "max_abs_diff_int8": max(diffs_int8),
        "mean_abs_diff_int8": float(np.mean(diffs_int8)),
        "median_abs_diff_int8": float(np.median(diffs_int8)),
        "input_clip_count": input_clip_count,
        "input_total_count": input_total_count,
        "output_clip_count": output_clip_count,
        "output_total_count": output_total_count,
        "pass_fp32": max(diffs_fp32) < tol,
        "pass_int8": max(diffs_int8) < tol,
    }


def run(model_name: str, checkpoint: Path, pruned: bool, output_dir: Path,
        calibration_samples: int, validation_samples: int, tol: float, seed: int,
        real_data_path: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{output_dir.name}] loading checkpoint: {checkpoint}")
    model = load_model(model_name, checkpoint, pruned)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[{output_dir.name}] loaded {type(model).__name__}, params={n_params:,}")

    real_data = load_real_spectrograms(real_data_path)
    print(f"[{output_dir.name}] loaded {real_data.shape[0]} real spectrograms from {real_data_path}")

    calibration_batches = build_batches(calibration_samples, seed, real_data, offset=0)
    validation_batches = build_batches(validation_samples, seed, real_data, offset=calibration_samples)

    onnx_path = output_dir / "model.onnx"
    onnx_sim_path = output_dir / "model_sim.onnx"
    tf_dir = output_dir / "saved_model"
    fp32_tflite_path = tf_dir / "model_sim_float32.tflite"  # named by onnx2tf from the input file stem
    int8_tflite_path = output_dir / "model_int8.tflite"

    export_onnx(model, onnx_path)
    simplify_onnx(onnx_path, onnx_sim_path)
    convert_onnx_to_tf(onnx_sim_path, tf_dir)
    quantize_int8(tf_dir, int8_tflite_path, calibration_batches)

    result = validate(model, fp32_tflite_path, int8_tflite_path, validation_batches, tol)
    result.update({
        "model_name": model_name,
        "pruned": pruned,
        "params": n_params,
        "fp32_tflite_size_bytes": fp32_tflite_path.stat().st_size,
        "int8_tflite_size_bytes": int8_tflite_path.stat().st_size,
    })
    return result


def main():
    from checkpoints import PRESETS

    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preset", choices=sorted(PRESETS), help="use a known checkpoint from checkpoints.py")
    group.add_argument("--checkpoint", type=Path, help="explicit checkpoint path")
    parser.add_argument("--model", choices=sorted(FACTORIES), help="required when using --checkpoint")
    parser.add_argument("--pruned", action="store_true", help="required when using --checkpoint on a pruned model")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--calibration-samples", type=int, default=300)
    parser.add_argument("--validation-samples", type=int, default=50)
    parser.add_argument("--tol", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--real-data", type=Path, required=True,
                         help="path to a gnezdilnice_databuilder.py-format .dat file, "
                              "used for both INT8 calibration and validation")
    args = parser.parse_args()

    if args.preset:
        preset = PRESETS[args.preset]
        model_name = preset["model"]
        checkpoint = REPO_ROOT / preset["checkpoint"]
        pruned = preset["pruned"]
        name = args.preset
    else:
        if not args.model:
            parser.error("--model is required when using --checkpoint")
        model_name = args.model
        checkpoint = args.checkpoint
        pruned = args.pruned
        name = f"{model_name}{'_pruned' if pruned else ''}"

    output_dir = args.output_dir or (Path(__file__).resolve().parent / "outputs" / name)

    result = run(model_name, checkpoint, pruned, output_dir,
                 args.calibration_samples, args.validation_samples, args.tol, args.seed,
                 args.real_data)

    print(f"\n=== {name} ===")
    for k, v in result.items():
        print(f"  {k}: {v}")

    if not (result["pass_fp32"] and result["pass_int8"]):
        print(f"\nVALIDATION FAILED for {name} (tol={args.tol})")
        sys.exit(1)
    print(f"\nValidation passed for {name} (tol={args.tol})")


if __name__ == "__main__":
    main()
