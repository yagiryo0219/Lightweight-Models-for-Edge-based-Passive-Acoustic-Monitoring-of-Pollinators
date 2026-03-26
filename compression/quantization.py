import torch
import torch.nn as nn
import torch.quantization
from torch.quantization import get_default_qconfig
# from torchvision.models.mobilenet import InvertedResidual



def prepare_model_for_fusion_only(model, model_name):
    """Execute fusion only for quantization (defer quantization preparation)"""
    if isinstance(model, nn.DataParallel):
        model = model.module
    model = model.cpu()
    model.eval()
    
    # Execute module fusion only
    try:
        if model_name == "resnet9":
            torch.quantization.fuse_modules(model, [['conv1.0', 'conv1.1', 'conv1.2']], inplace=True)
            torch.quantization.fuse_modules(model, [['conv2.0', 'conv2.1', 'conv2.2']], inplace=True)
            torch.quantization.fuse_modules(model, [['conv3.0', 'conv3.1', 'conv3.2']], inplace=True)
            torch.quantization.fuse_modules(model, [['conv4.0', 'conv4.1', 'conv4.2']], inplace=True)
            
            # Fuse res1
            torch.quantization.fuse_modules(model, [['res1.0.0', 'res1.0.1', 'res1.0.2']], inplace=True)
            torch.quantization.fuse_modules(model, [['res1.1.0', 'res1.1.1', 'res1.1.2']], inplace=True)
            
            # Fuse res2
            torch.quantization.fuse_modules(model, [['res2.0.0', 'res2.0.1', 'res2.0.2']], inplace=True)
            torch.quantization.fuse_modules(model, [['res2.1.0', 'res2.1.1', 'res2.1.2']], inplace=True)
            
        elif model_name == "beenet":
            print("Preparing BeenetTiny for quantization fusion")
            # Fuse Conv+BN+ReLU
            fusion_list = [
                # Stem
                ['stem.0',  'stem.1',  'stem.2'],

                # block1: DW(0-2), PW(3-5)
                ['block1.0','block1.1','block1.2'],
                ['block1.3','block1.4','block1.5'],

                # block2
                ['block2.0','block2.1','block2.2'],
                ['block2.3','block2.4','block2.5'],

                # block3
                ['block3.0','block3.1','block3.2'],
                ['block3.3','block3.4','block3.5'],
            ]
            for layers in fusion_list:
                torch.quantization.fuse_modules(model, layers, inplace=True)
        elif model_name == "beenettiny":
            print("Preparing BeenetTiny for quantization fusion")
            # Fuse Conv+BN+ReLU
            fusion_list = [
                # Stem
                ['stem.0',  'stem.1',  'stem.2'],

                # block1
                ['block1.0','block1.1','block1.2'],
                ['block1.3','block1.4','block1.5'],

                # block2
                ['block2.0','block2.1','block2.2'],
                ['block2.3','block2.4','block2.5'],
            ]
            for layers in fusion_list:
                torch.quantization.fuse_modules(model, layers, inplace=True)
        elif model_name == "beenetnormal":
            print("Preparing BeenetNormal for quantization fusion")
            # Fuse Conv+BN+ReLU
            fusion_list = [
                # Stem
                ['stem.0',  'stem.1',  'stem.2'],

                # block1
                ['block1.0','block1.1','block1.2'],
                ['block1.3','block1.4','block1.5'],

                # block2
                ['block2.0','block2.1','block2.2'],
                ['block2.3','block2.4','block2.5'],

                # block3
                ['block3.0','block3.1','block3.2'],
                ['block3.3','block3.4','block3.5'],

                # block4
                ['block4.0','block4.1','block4.2'],
                ['block4.3','block4.4','block4.5'],
            ]
            for layers in fusion_list:
                torch.quantization.fuse_modules(model, layers, inplace=True)
        elif model_name == "beenet1d":
            print("Preparing BeeNet1D for quantization fusion")
            fusion_list = [
                # Stem: Conv1d + BN + ReLU
                ['stem.0', 'stem.1', 'stem.2'],
                
                # Fuse each dw_pw_block in Features
                # Block 1 (features.0) - dw_pw_block_1d
                ['features.0.0', 'features.0.1', 'features.0.2'],  # DW Conv+BN+ReLU
                ['features.0.3', 'features.0.4', 'features.0.5'],  # PW Conv+BN+ReLU
                
                # Block 2 (features.2) - MaxPool1d is at features.1
                ['features.2.0', 'features.2.1', 'features.2.2'],  # DW Conv+BN+ReLU
                ['features.2.3', 'features.2.4', 'features.2.5'],  # PW Conv+BN+ReLU
                
                # Block 3 (features.4)
                ['features.4.0', 'features.4.1', 'features.4.2'],  # DW Conv+BN+ReLU
                ['features.4.3', 'features.4.4', 'features.4.5'],  # PW Conv+BN+ReLU
                
                # Block 4 (features.6)
                ['features.6.0', 'features.6.1', 'features.6.2'],  # DW Conv+BN+ReLU
                ['features.6.3', 'features.6.4', 'features.6.5'],  # PW Conv+BN+ReLU
            ]
            
            for layers in fusion_list:
                torch.quantization.fuse_modules(model, layers, inplace=True)
        elif model_name == "mobilenetv2":
            model.mobilenet.fuse_model()
            #     # 0. Stem: features[0] = Sequential(Conv, BN, ReLU6)
            # torch.quantization.fuse_modules(model.features[0], ['0', '1', '2'], inplace=True)

            # # 1. InvertedResidual blocks
            # for idx in range(1, len(model.features)):
            #     blk = model.features[idx]
            #     if not isinstance(blk, InvertedResidual):
            #         continue

            #     # a) Expansion Conv (absent when t=1)
            #     #    [0]Conv1×1 → [1]BN → [2]ReLU6
            #     if isinstance(blk.conv[0], nn.Conv2d) and blk.conv[0].kernel_size == (1, 1):
            #         torch.quantization.fuse_modules(blk.conv, ['0', '1', '2'], inplace=True)
            #         depthwise_start = 3   # Index of the next layer
            #     else:
            #         # Block with t = 1 (no expansion)
            #         depthwise_start = 0   # conv[0] is Depthwise
            #         torch.quantization.fuse_modules(blk.conv, ['0', '1', '2'], inplace=True)

            #     # b) Depthwise Conv
            #     #    DW Conv → BN → ReLU6
            #     torch.quantization.fuse_modules(
            #         blk.conv,
            #         [f'{depthwise_start}', f'{depthwise_start+1}', f'{depthwise_start+2}'],
            #         inplace=True
            #     )

            #     # c) Pointwise Linear Conv (no ReLU at the end)
            #     #    PW Conv → BN
            #     pw_start = depthwise_start + 3
            #     torch.quantization.fuse_modules(
            #         blk.conv,
            #         [f'{pw_start}', f'{pw_start+1}'],
            #         inplace=True
            #     )
        elif model_name == "shufflenetv2":
            # print("=== ShuffleNetV2 structure check ===")
            # print(list(model.shufflenet.named_children()))
            # print("=== ShuffleNetV2 structure check ===")

            # # Stem
            # print("stem:", list(model.shufflenet.conv1.named_children()))

            # # Expand branches for each stage
            # for stage_name in ["stage2", "stage3", "stage4"]:
            #     stage = getattr(model.shufflenet, stage_name)
            #     print(f"\n[{stage_name}]")
            #     for idx, block in enumerate(stage):
            #         print(f"  block {idx}:")
            #         if hasattr(block, "branch1"):
            #             print("    branch1:", list(block.branch1.named_children()))
            #         print("    branch2:", list(block.branch2.named_children()))

            # # Final conv5
            # print("\nconv5:", list(model.shufflenet.conv5.named_children()))
            # return model
            # model.shufflenet.fuse_model()
            # 0. Stem (conv1)
            torch.quantization.fuse_modules(model.shufflenet.conv1, ['0','1','2'], inplace=True)

            # 1. Blocks per stage
            for stage_name in ['stage2', 'stage3', 'stage4']:
                stage = getattr(model.shufflenet, stage_name)
                for idx, block in enumerate(stage):
                    # branch1 exists only in block 0 (stride=2 downsample)
                    if len(list(block.branch1.children())) > 0:
                        # branch1: depthwise conv + BN (no ReLU), followed by pointwise conv + BN + ReLU
                        torch.quantization.fuse_modules(block.branch1, ['0','1'], inplace=True)        # DW Conv + BN
                        torch.quantization.fuse_modules(block.branch1, ['2','3','4'], inplace=True)    # PW Conv + BN + ReLU

                    # branch2: common to all blocks: Conv->BN->ReLU -> DW Conv->BN -> PW Conv->BN->ReLU
                    torch.quantization.fuse_modules(block.branch2, ['0','1','2'], inplace=True)        # 1×1 Conv + BN + ReLU
                    torch.quantization.fuse_modules(block.branch2, ['3','4'], inplace=True)            # Depthwise Conv + BN (no ReLU)
                    torch.quantization.fuse_modules(block.branch2, ['5','6','7'], inplace=True) 
        else:
            raise ValueError(f"Model fusion not implemented for model: {model_name}")
        print("Module fusion completed (quantization preparation deferred)")

        
    except Exception as e:
        raise e
    
    return model

def complete_quantization_process(model, train_loader, device, args):
    """Complete quantization for fused model"""
    backend = getattr(args, "quantize_backend", None)
    if backend not in ("qnnpack", "fbgemm"):
        backend = "qnnpack"  # Default for ARM architecture
    torch.backends.quantized.engine = backend
        
    if args.quantize == "int8":
        # Set qconfig
        # model.qconfig = torch.quantization.QConfig(
        #     activation=torch.quantization.MinMaxObserver.with_args(dtype=torch.quint8),
        #     weight=torch.quantization.MinMaxObserver.with_args(dtype=torch.qint8, qscheme=torch.per_channel_symmetric)
        # )
        model.qconfig = get_default_qconfig(backend)

    elif args.quantize == "int4":
        model.qconfig = torch.quantization.QConfig(
            activation=torch.quantization.MinMaxObserver.with_args(
                dtype=torch.quint8, quant_min=0, quant_max=15),
            weight=torch.quantization.MinMaxObserver.with_args(
                dtype=torch.qint8, qscheme=torch.per_channel_symmetric,
                quant_min=-8, quant_max=7)
        )
        
    else:
        raise ValueError(f"Unsupported quantization type: {args.quantize}")
    # Prepare quantization
    prepared_model = torch.quantization.prepare(model, inplace=False)
    
    # Calibration
    calibrated_model = calibrate_quantized_model(prepared_model, train_loader, device, args.calibration_batches)
    
    # Convert to INT8
    quantized_model = torch.quantization.convert(calibrated_model, inplace=False)
    
    return quantized_model

def calibrate_quantized_model(model, calibration_loader, device, num_batches):
    """Perform calibration using Min-Max observer"""
    print(f"Starting calibration: using {num_batches} batches")
    
    model = model.cpu().eval()
    batch_count = 0
    
    with torch.no_grad():
        for data, target, _, _, _, _ in calibration_loader:
            if batch_count >= num_batches:
                break
                
            # Run calibration on CPU
            data = data.cpu()
            
            # Forward pass for calibration
            _ = model(data)
            
            batch_count += 1
            if batch_count % 20 == 0:
                print(f"Calibration progress: {batch_count}/{num_batches} batches")
    
    print("Calibration completed")
    return model

def convert_to_quantized_model(model):
    """Convert calibrated model to INT8"""
    print("Starting INT8 quantization conversion")
    quantized_model = torch.quantization.convert(model, inplace=False)
    print("INT8 quantization conversion completed")
    return quantized_model
