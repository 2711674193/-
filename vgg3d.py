import torch
import torch.nn as nn

from typing import cast
from torchsummary import summary


class VGG3D(nn.Module):
    """
    定义 VGG3D 模型
    """

    def __init__(
            self,
            in_channels: int = 1,
            num_classes: int = 2,
            type: str = 'vgg11'
    ) -> None:
        super(VGG3D, self).__init__()

        assert type in ['vgg11', 'vgg13', 'vgg16', 'vgg19']
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.type = type
        self.features = self.make_layers()
        self.avgpool = nn.AdaptiveAvgPool3d(output_size=(1, 1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(
                in_features=512,
                out_features=4096
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(
                in_features=4096,
                out_features=4096
            ),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(
                in_features=4096,
                out_features=num_classes
            )
        )
        self.initialize_weights()

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        x = self.features(x)  # 提取特征：[batch_size, 512, 4, 4, 4]
        x = self.avgpool(x)  # 池化：[batch_size, 512, 1, 1, 1]
        x = torch.flatten(x, start_dim=1)  # 展平：[batch_size, 512]
        x = self.classifier(x)  # 分类：[batch_size, 2]

        return x

    def make_layers(self) -> nn.Sequential:
        configuration = []
        if self.type == 'vgg11':
            configuration = [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']
        elif self.type == 'vgg13':
            configuration = [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']
        elif self.type == 'vgg16':
            configuration = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M']
        elif self.type == 'vgg19':
            configuration = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M']

        layers = []
        in_channels = self.in_channels
        for out_channels in configuration:
            if out_channels == 'M':
                layers += [
                    nn.MaxPool3d(
                        kernel_size=(2, 2, 2),
                        stride=(2, 2, 2)
                    )
                ]
            else:
                out_channels = cast(int, out_channels)
                layers += [
                    nn.Conv3d(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=(3, 3, 3),
                        padding=(1, 1, 1)
                    ),
                    nn.BatchNorm3d(num_features=out_channels),
                    nn.ReLU(inplace=True)
                ]
                in_channels = out_channels

        return nn.Sequential(*layers)

    def initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = VGG3D(
        type='vgg11'  # ['vgg11', 'vgg13', 'vgg16', 'vgg19']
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
