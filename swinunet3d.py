import torch
import numpy as np

from torch import nn, einsum
from einops import rearrange
from torchsummary import summary
from timm.layers import trunc_normal_
from typing import Union, List, Tuple
from einops.layers.torch import Rearrange


class CyclicShift3D(nn.Module):
    """
    定义 3D 循环位移模块
    """

    def __init__(
            self,
            displacement: Union[int, List[int]]
    ) -> None:
        super(CyclicShift3D, self).__init__()

        assert type(displacement) is int or len(displacement) == 3
        if type(displacement) is int:
            displacement = np.array([displacement, displacement, displacement])
        self.displacement = displacement

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        x = torch.roll(x, shifts=(self.displacement[0], self.displacement[1], self.displacement[2]), dims=(1, 2, 3))

        return x


class Residual3D(nn.Module):
    """
    定义 3D 残差连接模块
    """

    def __init__(
            self,
            fn: nn.Module
    ) -> None:
        super(Residual3D, self).__init__()

        self.fn = fn

    def forward(
            self,
            x: torch.Tensor,
            **kwargs
    ) -> torch.Tensor:
        x = self.fn(x, **kwargs) + x

        return x


class PreNorm3D(nn.Module):
    """
    定义 3D 前置层归一化模块
    """

    def __init__(
            self,
            dim: int,
            fn: nn.Module
    ) -> None:
        super(PreNorm3D, self).__init__()

        self.norm = nn.LayerNorm(normalized_shape=dim)
        self.fn = fn

    def forward(
            self,
            x: torch.Tensor,
            **kwargs
    ) -> torch.Tensor:
        x = self.norm(x)
        x = self.fn(x, **kwargs)

        return x


class FeedForward3D(nn.Module):
    """
    定义 3D 前馈层模块
    """

    def __init__(
            self,
            dim: int,
            hidden_dim: int,
            dropout: float = 0.0
    ) -> None:
        super(FeedForward3D, self).__init__()

        self.net = nn.Sequential(
            nn.Linear(
                in_features=dim,
                out_features=hidden_dim
            ),
            nn.GELU(),
            nn.Linear(
                in_features=hidden_dim,
                out_features=dim
            ),
        )
        self.drop = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        x = self.net(x)
        x = self.drop(x)

        return x


def create_mask_3D(
        window_size: Union[int, List[int]],
        displacement: Union[int, List[int]],
        x_shift: bool,
        y_shift: bool,
        z_shift: bool
) -> torch.Tensor:
    """
    创建 3D 注意力掩码
    """
    assert type(window_size) is int or len(window_size) == 3
    if type(window_size) is int:
        window_size = np.array([window_size, window_size, window_size])

    assert type(displacement) is int or len(displacement) == 3
    if type(displacement) is int:
        displacement = np.array([displacement, displacement, displacement])

    assert len(window_size) == len(displacement)
    for i in range(len(window_size)):
        assert 0 < displacement[i] < window_size[i]

    mask = torch.zeros(window_size[0] * window_size[1] * window_size[2], window_size[0] * window_size[1] * window_size[2])
    mask = rearrange(
        mask, '(x1 y1 z1) (x2 y2 z2) -> x1 y1 z1 x2 y2 z2',
        x1=window_size[0],
        y1=window_size[1],
        x2=window_size[0],
        y2=window_size[1]
    )

    x_dist, y_dist, z_dist = displacement[0], displacement[1], displacement[2]
    if x_shift:
        mask[-x_dist:, :, :, :-x_dist, :, :] = float('-inf')
        mask[:-x_dist, :, :, -x_dist:, :, :] = float('-inf')
    if y_shift:
        mask[:, -y_dist:, :, :, :-y_dist, :] = float('-inf')
        mask[:, :-y_dist, :, :, -y_dist:, :] = float('-inf')
    if z_shift:
        mask[:, :, -z_dist:, :, :, :-z_dist] = float('-inf')
        mask[:, :, :-z_dist, :, :, -z_dist:] = float('-inf')

    mask = rearrange(mask, 'x1 y1 z1 x2 y2 z2 -> (x1 y1 z1) (x2 y2 z2)')

    return mask


class WindowAttention3D(nn.Module):
    """
    定义 3D 窗口注意力机制模块
    """

    def __init__(
            self,
            dim: int,
            heads: int,
            head_dim: int,
            shifted: bool,
            window_size: Union[int, List[int]],
            relative_pos_embedding: bool = True
    ) -> None:
        super(WindowAttention3D, self).__init__()

        assert type(window_size) is int or len(window_size) == 3
        if type(window_size) is int:
            window_size = np.array([window_size, window_size, window_size])
        else:
            window_size = np.array(window_size)

        inner_dim = head_dim * heads
        self.heads = heads
        self.scale = head_dim ** -0.5
        self.window_size = window_size
        self.shifted = shifted

        if self.shifted:
            displacement = window_size // 2
            self.cyclic_shift = CyclicShift3D(-displacement)
            self.cyclic_back_shift = CyclicShift3D(displacement)
            self.x_mask = nn.Parameter(
                data=create_mask_3D(
                    window_size=window_size,
                    displacement=displacement,
                    x_shift=True,
                    y_shift=False,
                    z_shift=False
                ),
                requires_grad=False
            )
            self.y_mask = nn.Parameter(
                data=create_mask_3D(
                    window_size=window_size,
                    displacement=displacement,
                    x_shift=False,
                    y_shift=True,
                    z_shift=False
                ),
                requires_grad=False
            )
            self.z_mask = nn.Parameter(
                data=create_mask_3D(
                    window_size=window_size,
                    displacement=displacement,
                    x_shift=False,
                    y_shift=False,
                    z_shift=True
                ),
                requires_grad=False
            )

        self.to_qkv = nn.Linear(
            in_features=dim,
            out_features=inner_dim * 3,
            bias=False)
        self.softmax = nn.Softmax(dim=-1)
        self.to_out = nn.Linear(
            in_features=inner_dim,
            out_features=dim
        )

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        if self.shifted:
            x = self.cyclic_shift(x)

        b, n_x, n_y, n_z, _, h = *x.shape, self.heads

        qkv = self.to_qkv(x).chunk(3, dim=-1)
        nw_x = n_x // self.window_size[0]
        nw_y = n_y // self.window_size[1]
        nw_z = n_z // self.window_size[2]

        q, k, v = map(
            lambda t: rearrange(
                t,
                'b (nw_x w_x) (nw_y w_y) (nw_z w_z) (h d) -> b h (nw_x nw_y nw_z) (w_x w_y w_z) d',
                h=h,
                w_x=self.window_size[0],
                w_y=self.window_size[1],
                w_z=self.window_size[2]
            ), qkv
        )

        dots = einsum('b h w i d, b h w j d -> b h w i j', q, k) * self.scale

        if self.shifted:
            dots = rearrange(
                dots,
                'b h (n_x n_y n_z) i j -> b h n_y n_z n_x i j',
                n_x=nw_x,
                n_y=nw_y
            )
            dots[:, :, :, :, -1] += self.x_mask

            dots = rearrange(dots, 'b h n_y n_z n_x i j -> b h n_x n_z n_y i j')
            dots[:, :, :, :, -1] += self.y_mask

            dots = rearrange(dots, 'b h n_x n_z n_y i j -> b h n_x n_y n_z i j')
            dots[:, :, :, :, -1] += self.z_mask

            dots = rearrange(dots, 'b h n_y n_z n_x i j -> b h (n_x n_y n_z) i j')

        attn = self.softmax(dots)
        out = einsum('b h w i j, b h w j d -> b h w i d', attn, v)

        out = rearrange(
            out,
            'b h (nw_x nw_y nw_z) (w_x w_y w_z) d -> b (nw_x w_x) (nw_y w_y) (nw_z w_z) (h d)',
            h=h,
            w_x=self.window_size[0],
            w_y=self.window_size[1],
            w_z=self.window_size[2],
            nw_x=nw_x,
            nw_y=nw_y,
            nw_z=nw_z
        )
        out = self.to_out(out)

        if self.shifted:
            out = self.cyclic_back_shift(out)

        return out


class SwinBlock3D(nn.Module):
    """
    定义 3D SwinBlock 模块
    """

    def __init__(
            self,
            dim: int,
            heads: int,
            head_dim: int,
            mlp_dim: int,
            shifted: bool,
            window_size: Union[int, List[int]],
            relative_pos_embedding: bool = True,
            dropout: float = 0.0
    ) -> None:
        super(SwinBlock3D, self).__init__()

        self.attention_block = Residual3D(
            fn=PreNorm3D(
                dim=dim,
                fn=WindowAttention3D(
                    dim=dim,
                    heads=heads,
                    head_dim=head_dim,
                    shifted=shifted,
                    window_size=window_size,
                    relative_pos_embedding=relative_pos_embedding
                )
            )
        )
        self.mlp_block = Residual3D(
            fn=PreNorm3D(
                dim=dim,
                fn=FeedForward3D(
                    dim=dim,
                    hidden_dim=mlp_dim,
                    dropout=dropout
                )
            )
        )

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        x = self.attention_block(x)
        x = self.mlp_block(x)

        return x


class Norm(nn.Module):
    """
    定义归一化模块
    """

    def __init__(
            self,
            dim,
            channel_first: bool = True
    ) -> None:
        super(Norm, self).__init__()

        if channel_first:
            self.net = nn.Sequential(
                Rearrange('b c h w d -> b h w d c'),
                nn.LayerNorm(normalized_shape=dim),
                Rearrange('b h w d c -> b c h w d')
            )
        else:
            self.net = nn.LayerNorm(normalized_shape=dim)

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        x = self.net(x)

        return x


class PatchMerging3D(nn.Module):
    """
    定义 3D 相邻 Patch 合并模块
    """

    def __init__(
            self,
            in_dim: int,
            out_dim: int,
            downscaling_factor: int
    ) -> None:
        super(PatchMerging3D, self).__init__()

        dsf = downscaling_factor
        self.net = nn.Sequential(
            Rearrange(
                'b c (n_h dsf_h) (n_w dsf_w) (n_d dsf_d) -> b n_h n_w n_d (dsf_h dsf_w dsf_d c)',
                dsf_h=dsf,
                dsf_w=dsf,
                dsf_d=dsf
            ),
            nn.Linear(
                in_features=in_dim * (dsf ** 3),
                out_features=out_dim
            ),
            Norm(
                dim=out_dim,
                channel_first=False
            ),
            Rearrange('b h w d c -> b c h w d')
        )

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        x = self.net(x)

        return x


class StageModuleDownScaling3D(nn.Module):
    """
    定义 3D 下采样模块
    """

    def __init__(
            self,
            in_dims: int,
            hidden_dimension: int,
            layers: int,
            downscaling_factor: int,
            num_heads: int,
            head_dim: int,
            window_size: Union[int, List[int]],
            relative_pos_embedding: bool = True,
            dropout: float = 0.0
    ) -> None:
        super(StageModuleDownScaling3D, self).__init__()

        assert layers % 2 == 0

        self.patch_partition = PatchMerging3D(
            in_dim=in_dims,
            out_dim=hidden_dimension,
            downscaling_factor=downscaling_factor
        )
        self.re1 = Rearrange('b c h w d -> b h w d c')
        self.swin_layers = nn.ModuleList([])
        for _ in range(layers // 2):
            self.swin_layers.append(
                nn.ModuleList(
                    [
                        SwinBlock3D(
                            dim=hidden_dimension,
                            heads=num_heads,
                            head_dim=head_dim,
                            mlp_dim=hidden_dimension * 4,
                            shifted=False,
                            window_size=window_size,
                            relative_pos_embedding=relative_pos_embedding,
                            dropout=dropout
                        ),
                        SwinBlock3D(
                            dim=hidden_dimension,
                            heads=num_heads,
                            head_dim=head_dim,
                            mlp_dim=hidden_dimension * 4,
                            shifted=True,
                            window_size=window_size,
                            relative_pos_embedding=relative_pos_embedding,
                            dropout=dropout
                        ),
                    ]
                )
            )
        self.re2 = Rearrange('b  h w d c -> b c h w d')

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        x = self.patch_partition(x)
        x = self.re1(x)
        for regular_block, shifted_block in self.swin_layers:
            x = regular_block(x)
            x = shifted_block(x)
        x = self.re2(x)

        return x


class SwinUnet3D(nn.Module):
    """
    定义 SwinUnet 3D 模型
    """

    def __init__(
            self,
            *,
            hidden_dim: int = 96,
            layers: Tuple[int, int, int, int] = (2, 2, 6, 2),
            heads: Tuple[int, int, int, int] = (3, 6, 12, 24),
            in_channels: int = 1,
            num_classes: int = 2,
            head_dim: int = 32,
            window_size: Union[int, List[int]],
            downscaling_factors: Tuple[int, int, int, int] = (4, 2, 2, 2),
            relative_pos_embedding=True,
            dropout: float = 0.0
    ) -> None:
        super(SwinUnet3D, self).__init__()

        self.dsf = downscaling_factors
        self.window_size = window_size
        self.features = nn.Sequential(
            StageModuleDownScaling3D(
                in_dims=in_channels,
                hidden_dimension=hidden_dim,
                layers=layers[0],
                downscaling_factor=downscaling_factors[0],
                num_heads=heads[0],
                head_dim=head_dim,
                window_size=window_size,
                dropout=dropout,
                relative_pos_embedding=relative_pos_embedding
            ),
            StageModuleDownScaling3D(
                in_dims=hidden_dim,
                hidden_dimension=hidden_dim * 2,
                layers=layers[1],
                downscaling_factor=downscaling_factors[1],
                num_heads=heads[1],
                head_dim=head_dim,
                window_size=window_size,
                dropout=dropout,
                relative_pos_embedding=relative_pos_embedding
            ),
            StageModuleDownScaling3D(
                in_dims=hidden_dim * 2,
                hidden_dimension=hidden_dim * 4,
                layers=layers[2],
                downscaling_factor=downscaling_factors[2],
                num_heads=heads[2],
                head_dim=head_dim,
                window_size=window_size,
                dropout=dropout,
                relative_pos_embedding=relative_pos_embedding
            ),
            StageModuleDownScaling3D(
                in_dims=hidden_dim * 4,
                hidden_dimension=hidden_dim * 8,
                layers=layers[3],
                downscaling_factor=downscaling_factors[3],
                num_heads=heads[3],
                head_dim=head_dim,
                window_size=window_size,
                dropout=dropout,
                relative_pos_embedding=relative_pos_embedding
            )
        )
        self.avgpool = nn.AdaptiveAvgPool3d(output_size=(1, 1, 1))
        self.classifier = nn.Linear(
            in_features=768,
            out_features=num_classes
        )
        self.initialize_weights()

    def forward(
            self,
            x: torch.Tensor
    ) -> torch.Tensor:
        window_size = self.window_size

        assert type(window_size) is int or len(window_size) == 3

        if type(window_size) is int:
            window_size = np.array([window_size, window_size, window_size])
        _, _, x_s, y_s, z_s = x.shape
        x_ws, y_ws, z_ws = window_size

        assert x_s % (x_ws * 32) == 0
        assert y_s % (y_ws * 32) == 0
        assert z_s % (z_ws * 32) == 0

        x = self.features(x)  # 提取特征：[batch_size, 768, 4, 4, 4]
        x = self.avgpool(x)  # 池化：[batch_size, 768, 1, 1, 1]
        x = torch.flatten(x, start_dim=1)  # 展平：[batch_size, 512] 或 [batch_size, 2048]
        x = self.classifier(x)  # 分类：[batch_size, 2]

        return x

    def initialize_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv3d, nn.ConvTranspose3d)):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            if isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)


if __name__ == '__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    batch_size = 1
    channels = 1
    depth = 128
    height = 128
    width = 128
    #  [N, C, D, H, W]
    input = torch.randn(batch_size, channels, depth, height, width).requires_grad_(True).to(device)
    window_size = [i // 32 for i in input.shape[2:]]
    print(window_size)
    model = SwinUnet3D(
        window_size=window_size  # [4, 4, 4]
    ).to(device)
    summary(
        model=model,
        input_size=(channels, depth, height, width),
        batch_size=batch_size,
        device='cuda'
    )
    output = model(input)
    print(input.shape)
    print(output.shape)
