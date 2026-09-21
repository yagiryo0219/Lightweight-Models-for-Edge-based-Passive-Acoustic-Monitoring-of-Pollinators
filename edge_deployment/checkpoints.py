"""Known source checkpoints for the TFLite conversion pipeline.

All paths are relative to the repository root and point at the ULaval
("bande") within-dataset base runs, matching the RQ5 pruning/quantization
sweep's training setup. Non-pruned entries load ``model.pth`` (fp32
state_dict, saved before any pruning/quantization mutates the model).
Pruned entries load ``model_pruned_full.pth`` (the whole pickled model
object, saved right after structured pruning + fine-tuning, before any
PyTorch-native quantization is applied).
"""

_BASE = (
    "results/bande_{model}_base_cross=None_split=cv_fnt=False_high=False_"
    "epochs=20_bs=64_sched=True_lrmax=0.001_quantize=int8_pruning={pruning}_"
    "kd=False_thres_0.5_weights_1.0_1.0/seed_data_1/{filename}"
)

PRESETS = {
    "resnet9": {
        "model": "resnet9",
        "checkpoint": _BASE.format(model="resnet9", pruning="False", filename="model.pth"),
        "pruned": False,
    },
    "mobilenetv2": {
        "model": "mobilenetv2",
        "checkpoint": _BASE.format(model="mobilenetv2", pruning="False", filename="model.pth"),
        "pruned": False,
    },
    "shufflenetv2": {
        "model": "shufflenetv2",
        "checkpoint": _BASE.format(model="shufflenetv2", pruning="False", filename="model.pth"),
        "pruned": False,
    },
    "beenetnormal": {
        "model": "beenetnormal",
        "checkpoint": _BASE.format(model="beenetnormal", pruning="False", filename="model.pth"),
        "pruned": False,
    },
    "mobilenetv2_pruned10": {
        "model": "mobilenetv2",
        "checkpoint": _BASE.format(model="mobilenetv2", pruning="10.1", filename="model_pruned_full.pth"),
        "pruned": True,
    },
    "beenetnormal_pruned10": {
        "model": "beenetnormal",
        "checkpoint": _BASE.format(model="beenetnormal", pruning="10.1", filename="model_pruned_full.pth"),
        "pruned": True,
    },
}
