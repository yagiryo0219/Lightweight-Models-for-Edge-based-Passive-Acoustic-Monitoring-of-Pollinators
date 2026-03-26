import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.quantization import QuantStub, DeQuantStub
from torchvision.models import shufflenet_v2_x0_5
from torchvision.models.quantization import mobilenet_v2 
import torchvision.models.quantization as qmodels


def conv_block(in_channels, out_channels, pool=False):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1), 
              nn.BatchNorm2d(out_channels), 
              nn.ReLU(inplace=True)]
    if pool: layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)

class ResNet9_myrtle(nn.Module):
    def __init__(self, in_channels, num_classes, quantize=False):
        super().__init__()
        
        self.quantize = True if quantize == "int8" or quantize == "int4" else False
        
        # Define quantization stubs
        if self.quantize:
            self.quant = QuantStub()
            self.dequant = DeQuantStub()
            # Quantization-aware operations for residual connections
            self.skip_add1 = nn.quantized.FloatFunctional()
            self.skip_add2 = nn.quantized.FloatFunctional()
        
        # Existing layer definitions
        self.conv1 = conv_block(in_channels, 64)
        self.conv2 = conv_block(64, 128, pool=True)
        self.res1 = nn.Sequential(conv_block(128, 128), conv_block(128, 128))
        
        self.conv3 = conv_block(128, 256, pool=True)
        self.conv4 = conv_block(256, 512, pool=True)
        self.res2 = nn.Sequential(conv_block(512, 512), conv_block(512, 512))
        
        self.pool2d = nn.MaxPool2d(4)
        self.flat = nn.Flatten()
        self.linear = nn.Linear(8192, num_classes)

    def forward(self, out):
        # Start quantization
        if self.quantize:
            out = self.quant(out)
        
        out = self.conv1(out)
        out = self.conv2(out)
        
        # Residual connection 1 (quantization-aware)
        if self.quantize:
            out = self.skip_add1.add(self.res1(out), out)
        else:
            out = self.res1(out) + out
        
        out = self.conv3(out)
        out = self.conv4(out)
        
        # Residual connection 2 (quantization-aware)
        if self.quantize:
            out = self.skip_add2.add(self.res2(out), out)
        else:
            out = self.res2(out) + out
        
        out = self.pool2d(out)
        out = self.flat(out)
        out = self.linear(out)
        
        # End quantization
        if self.quantize:
            out = self.dequant(out)
        
        return out

        
        
def ResNet9(num_classes=2, quantize=False):
    return ResNet9_myrtle(in_channels=1, num_classes=num_classes, quantize=quantize)


def dw_pw_block(in_c: int, out_c: int) -> nn.Sequential:
    """
    ≈ 3×3 → Point-wise 1×1 → BN → ReLU
    """
    return nn.Sequential(
        nn.Conv2d(in_c, in_c, 3, padding=1,
                  groups=in_c, bias=False),           # Depthwise
        nn.BatchNorm2d(in_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_c, out_c, 1, bias=False),        # Point-wise
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


# ------------------------------------------------------------
# Model Body
# ------------------------------------------------------------
class BeeNetTiny(nn.Module):
    """
    Ultra-lightweight CNN composed of Depthwise blocks ×3
      - Parameters: ≈11 k
      - MACs: ≈1.3 MF (input 1×40×100)
    """
    def __init__(
        self,
        num_classes: int = 2,
        in_channels : int = 1,
        quantize    : bool = False,
    ):
        super().__init__()

        # Quantization stubs
        self.quantize = quantize
        if self.quantize:
            self.quant   = QuantStub()
            self.dequant = DeQuantStub()

        # Network definition
        # 0. Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.pool1 = nn.MaxPool2d(2)
        self.pool2 = nn.MaxPool2d(2)
        self.pool3 = nn.MaxPool2d(2)
        

        # 1–3. Depthwise Separable Blocks
        self.block1 = dw_pw_block(32, 32)    # 32 → 32
        self.block2 = dw_pw_block(32, 64)    # 32 → 64

        # 4. Head
        self.pool2d = nn.MaxPool2d(8)
        self.flat = nn.Flatten()
        self.linear = nn.Linear(1024, num_classes)

    def forward(self, x):
        # Quantized input
        if self.quantize:
            x = self.quant(x)

        x = self.stem(x)
        x = self.pool1(x)
        
        x = self.block1(x)
        x = self.pool2(x)
        x = self.block2(x)
        

        # Output head
        x = self.pool2d(x)
        x = self.flat(x)
        x = self.linear(x)

        # Quantized output
        if self.quantize:
            x = self.dequant(x)
        return x
    

class BeeNet(nn.Module):
    """
    Ultra-lightweight CNN composed of Depthwise blocks ×3
      - Parameters: ≈11 k
      - MACs: ≈1.3 MF (input 1×40×100)
    """
    def __init__(
        self,
        num_classes: int = 2,
        in_channels : int = 1,
        quantize    : bool = False,
    ):
        super().__init__()

        # Quantization stubs
        self.quantize = quantize
        if self.quantize:
            self.quant   = QuantStub()
            self.dequant = DeQuantStub()

        # Network definition
        # 0. Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.pool1 = nn.MaxPool2d(2)
        self.pool2 = nn.MaxPool2d(2)
        self.pool3 = nn.MaxPool2d(2)
        

        # 1–3. Depthwise Separable Blocks
        self.block1 = dw_pw_block(32, 32)    # 32 → 32
        self.block2 = dw_pw_block(32, 64)    # 32 → 64
        self.block3 = dw_pw_block(64, 128)   # 64 → 128

        # 4. Head
        self.pool2d = nn.MaxPool2d(4)
        self.flat = nn.Flatten()
        self.linear = nn.Linear(2048, num_classes)

    def forward(self, x):
        # Quantized input
        if self.quantize:
            x = self.quant(x)

        x = self.stem(x)
        x = self.pool1(x)
        
        x = self.block1(x)
        x = self.pool2(x)
        x = self.block2(x)
        x = self.pool3(x)

        # Depthwise Block 3 with lightweight Residual
        x = self.block3(x)    
        

        # Output head
        x = self.pool2d(x)
        x = self.flat(x)
        x = self.linear(x)

        # Quantized output
        if self.quantize:
            x = self.dequant(x)
        return x
    


class BeeNetNormal(nn.Module):
    """
    Ultra-lightweight CNN composed of Depthwise blocks ×3
      - Parameters: ≈11 k
      - MACs: ≈1.3 MF (input 1×40×100)
    """
    def __init__(
        self,
        num_classes: int = 2,
        in_channels : int = 1,
        quantize    : bool = False,
    ):
        super().__init__()

        # Quantization stubs
        self.quantize = quantize
        if self.quantize:
            self.quant   = QuantStub()
            self.dequant = DeQuantStub()

        # Network definition
        # 0. Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        self.pool1 = nn.MaxPool2d(2)
        self.pool2 = nn.MaxPool2d(2)
        self.pool3 = nn.MaxPool2d(2)
        self.pool4 = nn.MaxPool2d(2)
        

        # 1–3. Depthwise Separable Blocks
        self.block1 = dw_pw_block(32, 32)    # 32 → 32
        self.block2 = dw_pw_block(32, 64)    # 32 → 64
        self.block3 = dw_pw_block(64, 128)   # 64 → 128
        self.block4 = dw_pw_block(128, 256)   # 64 → 128

        # 4. Head
        self.pool2d = nn.MaxPool2d(4)
        self.flat = nn.Flatten()
        self.linear = nn.Linear(1024, num_classes)

    def forward(self, x):
        # Quantized input
        if self.quantize:
            x = self.quant(x)

        x = self.stem(x)
        x = self.pool1(x)
        
        x = self.block1(x)
        x = self.pool2(x)
        x = self.block2(x)
        x = self.pool3(x)

        # Depthwise Block 3 with lightweight Residual
        x = self.block3(x)    
        x = self.pool4(x)
        x = self.block4(x)
        

        # Output head
        x = self.pool2d(x)
        x = self.flat(x)
        x = self.linear(x)

        # Quantized output
        if self.quantize:
            x = self.dequant(x)
        return x


# ------------------------------------------------------------
# Factory functions (existing style compatible)
# ------------------------------------------------------------
def BeeNetTinyModel(
    num_classes: int = 2,
    in_channels: int = 1,
    quantize   : bool = False,
) -> BeeNetTiny:
    """
    Wrapper compatible with existing calling conventions
    """
    return BeeNetTiny(
        num_classes=num_classes,
        in_channels=in_channels,
        quantize=quantize,
    )



def BeeNetModel(
    num_classes: int = 2,
    in_channels: int = 1,
    quantize   : bool = False,
) -> BeeNet:
    """
    Wrapper compatible with existing calling conventions
    """
    return BeeNet(
        num_classes=num_classes,
        in_channels=in_channels,
        quantize=quantize,
    )
    
def BeeNetNormalModel(
    num_classes: int = 2,
    in_channels: int = 1,
    quantize   : bool = False,
) -> BeeNetNormal:
    """
    Wrapper compatible with existing calling conventions
    """
    return BeeNetNormal(
        num_classes=num_classes,
        in_channels=in_channels,
        quantize=quantize,
    )

'''
ResNet in PyTorch.
BasicBlock and Bottleneck module is from the original ResNet paper:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
PreActBlock and PreActBottleneck module is from the later paper:
[2] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Identity Mappings in Deep Residual Networks. arXiv:1603.05027
'''

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False) # output image size: (W-F+2P)/S + 1; W initial image size, F filter size, P padding, S stride


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class PreActBlock(nn.Module):
    '''Pre-activation version of the BasicBlock.'''
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(PreActBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out += shortcut
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class PreActBottleneck(nn.Module):
    '''Pre-activation version of the original Bottleneck module.'''
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(PreActBottleneck, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out)
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out = self.conv3(F.relu(self.bn3(out)))
        out += shortcut
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = conv3x3(3, 64) # number 1 indicate how many channels
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)
        self.c_linear = nn.Linear(512 * block.expansion,1)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x, lin=0, lout=5):
        out = x
        if lin < 1 and lout > -1:
            out = self.conv1(out)
            out = self.bn1(out)
            out = F.relu(out)
        if lin < 2 and lout > 0:
            out = self.layer1(out)
        if lin < 3 and lout > 1:
            out = self.layer2(out)
        if lin < 4 and lout > 2:
            out = self.layer3(out)
        if lin < 5 and lout > 3:
            out = self.layer4(out)
        if lout > 4:
            out = F.avg_pool2d(out, 4)
            out = out.view(out.size(0), -1)
            feature = out
            out_c = self.c_linear(out)
            out = self.linear(out)
        return out, feature, out_c
        
#def ResNet9(num_classes=10):
#    return ResNet(BasicBlock, [1, 1, 1, 1], num_classes=num_classes)

def ResNet34(num_classes=10):
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes)
def ResNet18(num_classes=10):
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
def PreResNet18(num_classes=10):
    return ResNet(PreActBlock, [2, 2, 2, 2], num_classes=num_classes)
def PreResNet34(num_classes=10):
    return ResNet(PreActBlock, [2, 2, 2, 2], num_classes=num_classes)



class ShuffleNetV2Acoustic(nn.Module):
    """
    ShuffleNetV2 adapted for acoustic classification
    - Uses pre-trained ImageNet weights as starting point
    - Modified for single-channel input (spectrograms)
    - Supports quantization and existing pipeline integration
    """
    def __init__(self, num_classes=2, quantize=False):
        super().__init__()
        # Save quantization flag
        self.quantize = True if quantize == "int8" or quantize == "int4" else False
        if self.quantize:
            self.quant   = QuantStub()
            self.dequant = DeQuantStub()
        # FP32 model
        self.shufflenet = shufflenet_v2_x0_5(pretrained=True)

        # Modify first conv layer for single-channel input (1 channel instead of 3)
        original_conv = self.shufflenet.conv1[0]  # Conv2d(3, 24, ...)
        self.shufflenet.conv1[0] = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=1,
            padding=original_conv.padding,
            bias=(original_conv.bias is not None),
        )

        # Modify classifier for our number of classes
        # ShuffleNetV2 uses `fc`
        in_features = self.shufflenet.fc.in_features
        self.shufflenet.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        if self.quantize:
            x = self.quant(x)
        x = self.shufflenet(x)
        if self.quantize:
            x = self.dequant(x)
        return x
    
def ShuffleNetV2Model(num_classes=2, quantize=False):
    return ShuffleNetV2Acoustic(num_classes=num_classes, quantize=quantize)

# ------------------------------------------------------------
# MobileNetV2 for Acoustic Classification
# ------------------------------------------------------------
class MobileNetV2Acoustic(nn.Module):
    """
    MobileNetV2 adapted for acoustic classification
    - Uses pre-trained ImageNet weights as starting point
    - Modified for single-channel input (spectrograms)
    - Supports quantization and existing pipeline integration
    """
    def __init__(self, num_classes=2, quantize=False, width_mult=1.0):
        super().__init__()
        
        # Save quantization flag
        self.quantize = True if quantize == "int8" or quantize == "int4" else False
        
        # Define quantization stubs
        # if self.quantize:
        #     self.quant = QuantStub()
        #     self.dequant = DeQuantStub()
        
        # Load pre-trained MobileNetV2
        is_load_pretrained = True if width_mult == 1.0 else False
        self.mobilenet = mobilenet_v2(pretrained=is_load_pretrained, quantize=False, width_mult=width_mult)

        block0 = self.mobilenet.features[0]
        conv0 = block0[0]   # Conv already reflects width_mult
        bn0   = block0[1]   # BN already reflects width_mult

        # Modify first conv layer for single-channel input (1 channel instead of 3)
        original_conv = self.mobilenet.features[0][0]
        self.mobilenet.features[0][0] = nn.Conv2d(
            in_channels=1,
            out_channels=conv0.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=1,
            padding=original_conv.padding,
            bias=original_conv.bias
        )
    
        # Modify classifier for our number of classes
        self.mobilenet.classifier[1] = nn.Linear(1280, num_classes)

    def forward(self, x):
        # Start quantization
        # if self.quantize:
        #     x = self.quant(x)
        
        # Forward through MobileNetV2
        # Forward through MobileNetV2
        x = self.mobilenet(x)
        
        # End quantization
        # if self.quantize:
        #     x = self.dequant(x)
        
        return x



def MobileNetV2Model(num_classes=2, quantize=False, width_mult=1.0):
    """
    Factory function for MobileNetV2Acoustic model
    Compatible with existing model loading pattern
    """
    return MobileNetV2Acoustic(num_classes=num_classes, quantize=quantize, width_mult=width_mult)



def dw_pw_block_1d(in_c: int, out_c: int) -> nn.Sequential:
    """
    Depthwise (k) → Point-wise (1) → BN → ReLU (×2)
    Block that replaces 2D version (dw_pw_block) with 1D.
    """

    return nn.Sequential(
        nn.Conv1d(in_c, in_c, 3, padding=1, groups=in_c, bias=False),  # Depthwise
        nn.BatchNorm1d(in_c),
        nn.ReLU(inplace=True),
        nn.Conv1d(in_c, out_c, 1, bias=False),                                           # Point-wise
        nn.BatchNorm1d(out_c),
        nn.ReLU(inplace=True),
    )


class BeeNet1D(nn.Module):
    """
    1D CNN for acoustic classification
    - Input: 2D mel-spectrogram [batch, 1, freq, time]
    - Process: Time-axis averaging -> 1D CNN -> Classification
    - Output: [batch, num_classes]
    """
    def __init__(self, num_classes=2, quantize=False):
        super().__init__()
        
        # Quantization support
        self.quantize = True if quantize == "int8" or quantize == "int4" else False
        if self.quantize:
            self.quant = QuantStub()
            self.dequant = DeQuantStub()
        
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )

        # 1D CNN backbone (depthwise separable)
        self.features = nn.Sequential(
            # Block 1: 128 -> 64
            dw_pw_block_1d(32, 32),
            nn.MaxPool1d(2),  # 128 -> 64

            # Block 2: 64 -> 32
            dw_pw_block_1d(32, 64),
            nn.MaxPool1d(2),  # 64 -> 32

            # Block 3: 32 -> 16
            dw_pw_block_1d(64, 128),
            nn.MaxPool1d(2),  # 32 -> 16

            # Block 4: 16 -> 8
            dw_pw_block_1d(128, 256),
            nn.MaxPool1d(2),  # 16 -> 8
        )
        
        # Global Average Pooling + Classifier
        self.classifier = nn.Sequential(
            nn.MaxPool1d(2),
            nn.Flatten(),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x):
        # Debug: Check input shape
        # print(f"BeeNet1D input shape: {x.shape}")
        
        # Start quantization
        if self.quantize:
            x = self.quant(x)
        
        # 2D -> 1D conversion: Average over time axis (dim=3)
        # x: [batch, 1, freq, time] -> [batch, 1, freq]
        x = torch.mean(x, dim=3)
        # print(f"After time-axis averaging shape: {x.shape}")
        
        # 1D CNN processing
        x = self.stem(x)
        x = self.features(x)
        x = self.classifier(x)
        
        # End quantization
        if self.quantize:
            x = self.dequant(x)
        
        return x


def BeeNet1DModel(num_classes=2, quantize=False):
    """
    Factory function for BeeNet1D model
    Compatible with existing model loading pattern
    """
    return BeeNet1D(num_classes=num_classes, quantize=quantize)
