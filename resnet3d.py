import torch
import torch.nn as nn

from torchsummary import summary
from typing import Optional, Type, Union


class BasicBlock(nn.Module):
    """
    定义 BasicBlock 模块 => ['resnet10', 'resnet18', 'resnet34']
    """
    expansion: int = 1

    def __init__(
            self,
            in_channels: int,
            channels: int,
            stride: int = 1,
            dilation: int = 1,
            downsample: Optional[nn.Module] = None
    ) -> None:
        super(BasicBlock, self).__init__()

        self.conv1 = nn.Conv3d(
            in_channels=in_channels,
            out_channels=channels,
            kernel_size=(3, 3, 3),
            dilation=dilation,
            stride=stride,
            padding=dilation,
            bias=False
        )
        self.bn1 = nn.BatchNorm3d(num_features=channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(3, 3, 3),
            dilation=dilation,
            stride=1,
            padding=dilation,
            bias=False
        )
        self.bn2 = nn.BatchNorm3d(num_features=channels)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """
    定义 Bottleneck 模块 => ['resnet50', 'resnet101', 'resnet152', 'resnet200']
    """
    expansion: int = 4

    def __init__(
            self,
            in_channels: int,
            channels: int,
            stride: int = 1,
            dilation: int = 1,
            downsample: Optional[nn.Module] = None
    ) -> None:
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv3d(
            in_channels=in_channels,
            out_channels=channels,
            kernel_size=(1, 1, 1),
            bias=False
        )
        self.bn1 = nn.BatchNorm3d(num_features=channels)
        self.conv2 = nn.Conv3d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=(3, 3, 3),
            stride=stride,
            dilation=dilation,
            padding=dilation,
            bias=False
        )
        self.bn2 = nn.BatchNorm3d(num_features=channels)
        self.conv3 = nn.Conv3d(
            in_channels=channels,
            out_channels=channels * self.expansion,
            kernel_size=(1, 1, 1),
            bias=False
        )
        self.bn3 = nn.BatchNorm3d(num_features=channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet3D(nn.Module):
    """
    定义 ResNet3D 模型
    """

    def __init__(
            self,
            in_channels: int = 1,
            num_classes: int = 2,
            type: str = 'resnet10'
    ) -> None:
        super(ResNet3D, self).__init__()

        assert type in ['resnet10', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'resnet200']
        block = None
        layers = []
        if type == 'resnet10':
            block = BasicBlock
            layers = [1, 1, 1, 1]
        elif type == 'resnet18':
            block = BasicBlock
            layers = [2, 2, 2, 2]
        elif type == 'resnet34':
            block = BasicBlock
            layers = [3, 4, 6, 3]
        elif type == 'resnet50':
            block = Bottleneck
            layers = [3, 4, 6, 3]
        elif type == 'resnet101':
            block = Bottleneck
            layers = [3, 4, 23, 3]
        elif type == 'resnet152':
            block = Bottleneck
            layers = [3, 8, 36, 3]
        elif type == 'resnet200':
            block = Bottleneck
            layers = [3, 24, 36, 3]

        self.in_channels = 64
        self.features = nn.Sequential(
            nn.Conv3d(
                in_channels=in_channels,
                out_channels=64,
                kernel_size=(7, 7, 7),
                stride=(2, 2, 2),
                padding=(3, 3, 3),
                bias=False
            ),
            nn.BatchNorm3d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(
                kernel_size=(3, 3, 3),
                stride=(2, 2, 2),
                padding=(1, 1, 1)
            ),
            self.make_layers(
                block=block,
                channels=64,
                blocks=layers[0]
            ),
            self.make_layers(
                block=block,
                channels=128,
                blocks=layers[1],
                stride=2
            ),
            self.make_layers(
                block=block,
                channels=256,
                blocks=layers[2],
                stride=1,
                dilation=2
            ),
            self.make_layers(
                block=block,
                channels=512,
                blocks=layers[3],
                stride=1,
                dilation=4
            )
        )
        self.avgpool = nn.AdaptiveAvgPool3d(output_size=(1, 1, 1))
        self.classifier = nn.Linear(
            in_features=512 * block.expansion,
            out_features=num_classes
        )
        self.initialize_weights()

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        x = self.features(x)  # 提取特征：[batch_size, 512, 16, 16, 16] 或 [batch_size, 2048, 16, 16, 16]
        x = self.avgpool(x)  # 池化：[batch_size, 512, 1, 1, 1] 或 [batch_size, 2048, 1, 1, 1]
        x = torch.flatten(x, start_dim=1)  # 展平：[batch_size, 512] 或 [batch_size, 2048]
        x = self.classifier(x)  # 分类：[batch_size, 2]

        return x

    def make_layers(
            self,
            block: Type[Union[BasicBlock, Bottleneck]],
            channels: int,
            blocks: int,
            stride: int = 1,
            dilation: int = 1
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_channels != channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(
                    in_channels=self.in_channels,
                    out_channels=channels * block.expansion,
                    kernel_size=(1, 1, 1),
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm3d(num_features=channels * block.expansion)
            )

        layers = []
        layers.append(
            block(
                in_channels=self.in_channels,
                channels=channels,
                stride=stride,
                dilation=dilation,
                downsample=downsample
            )
        )
        self.in_channels = channels * block.expansion
        for _ in range(1, blocks):
            layers.append(
                block(
                    in_channels=self.in_channels,
                    channels=channels,
                    dilation=dilation
                )
            )

        return nn.Sequential(*layers)

    def initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            if isinstance(m, Bottleneck) and m.bn3.weight is not None:
                nn.init.constant_(m.bn3.weight, 0)
            elif isinstance(m, BasicBlock) and m.bn2.weight is not None:
                nn.init.constant_(m.bn2.weight, 0)


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = ResNet3D(
        type='resnet10'  # ['resnet10', 'resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152', 'resnet200']
    ).to(device)
    batch_size = 1
    channels = 1
    depth = 128
    height = 128
    width = 128
    summary(
        model=model,
        input_size=(channels, depth, height, width),
        batch_size=batch_size,
        device='cuda'
    )
    #  [N, C, D, H, W]
    input = torch.randn(batch_size, channels, depth, height, width).requires_grad_(True).to(device)
    output = model(input)
    print(input.shape)
    print(output.shape)
