import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Utility functions
# ============================================================

def window_partition(
    x: torch.Tensor,
    window_size: int
) -> torch.Tensor:
    """
    Partition feature map into non-overlapping windows.

    Args:
        x:
            [B, H, W, C]
        window_size:
            Window side length.

    Returns:
        windows:
            [B * num_windows, window_size, window_size, C]
    """
    B, H, W, C = x.shape

    x = x.view(
        B,
        H // window_size,
        window_size,
        W // window_size,
        window_size,
        C,
    )

    windows = (
        x.permute(0, 1, 3, 2, 4, 5)
         .contiguous()
         .view(-1, window_size, window_size, C)
    )

    return windows


def window_reverse(
    windows: torch.Tensor,
    window_size: int,
    H: int,
    W: int
) -> torch.Tensor:
    """
    Reverse window partition.

    Args:
        windows:
            [B * num_windows, window_size, window_size, C]
        window_size:
            Window side length.
        H, W:
            Original spatial dimensions.

    Returns:
        x:
            [B, H, W, C]
    """
    num_windows_per_image = (H // window_size) * (W // window_size)
    B = windows.shape[0] // num_windows_per_image
    C = windows.shape[-1]

    x = windows.view(
        B,
        H // window_size,
        W // window_size,
        window_size,
        window_size,
        C,
    )

    x = (
        x.permute(0, 1, 3, 2, 4, 5)
         .contiguous()
         .view(B, H, W, C)
    )

    return x


# ============================================================
# MLP
# ============================================================

class Mlp(nn.Module):

    def __init__(
        self,
        dim: int,
        hidden_dim: int = None,
        dropout: float = 0.0,
    ):
        super().__init__()

        hidden_dim = hidden_dim or dim * 4

        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)

        x = self.fc2(x)
        x = self.drop(x)

        return x


# ============================================================
# Continuous Relative Position Bias
# ============================================================

class ContinuousRelativePositionBias(nn.Module):
    """
    Continuous relative position bias used by Swin V2.

    Instead of maintaining a discrete bias table for every
    relative position, a small MLP generates the bias from
    relative coordinates.
    """

    def __init__(
        self,
        window_size: int,
        num_heads: int,
    ):
        super().__init__()

        self.window_size = window_size
        self.num_heads = num_heads

        # Relative coordinates
        coords_h = torch.arange(window_size, dtype=torch.float32)
        coords_w = torch.arange(window_size, dtype=torch.float32)

        coords = torch.stack(
            torch.meshgrid(
                coords_h,
                coords_w,
                indexing="ij"
            )
        )

        coords_flatten = torch.flatten(coords, 1)

        relative_coords = (
            coords_flatten[:, :, None]
            - coords_flatten[:, None, :]
        )

        relative_coords = relative_coords.permute(
            1, 2, 0
        ).contiguous()

        # Normalize relative coordinates
        relative_coords[:, :, 0] /= max(window_size - 1, 1)
        relative_coords[:, :, 1] /= max(window_size - 1, 1)

        # Swin V2 uses a logarithmic transformation.
        relative_coords = torch.sign(relative_coords) * torch.log2(
            torch.abs(relative_coords) + 1.0
        )

        self.register_buffer(
            "relative_coords",
            relative_coords,
            persistent=False,
        )

        # Small MLP
        self.mlp = nn.Sequential(
            nn.Linear(2, 512, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_heads, bias=False),
        )

    def forward(self):
        """
        Returns:
            [num_heads, N, N]
        """

        bias = self.mlp(
            self.relative_coords
        )

        # [N, N, num_heads]
        bias = 16.0 * torch.sigmoid(bias)

        # [num_heads, N, N]
        bias = bias.permute(2, 0, 1)

        return bias


# ============================================================
# Shifted Window Attention - Swin V2
# ============================================================

class SwinV2WindowAttention(nn.Module):
    """
    Window based multi-head self attention for Swin V2.

    Main differences from original Swin:

    1. Cosine attention
    2. Learnable logit scale
    3. Continuous relative position bias
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()

        assert dim % num_heads == 0

        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads

        self.head_dim = dim // num_heads

        # QKV
        self.qkv = nn.Linear(
            dim,
            dim * 3,
            bias=qkv_bias,
        )

        # Swin V2 learnable temperature
        #
        # Attention:
        #
        # softmax(
        #     cosine(Q, K) * exp(logit_scale)
        # )
        self.logit_scale = nn.Parameter(
            torch.log(
                10 * torch.ones(num_heads, 1, 1)
            )
        )

        # Prevent temperature from becoming excessively large.
        self.logit_scale_max = math.log(100.0)

        # Continuous relative position bias
        self.relative_position_bias = (
            ContinuousRelativePositionBias(
                window_size=window_size,
                num_heads=num_heads,
            )
        )

        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)

        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_attention=False,
    ):
        """
        Args:
            x:
                [B_, N, C]

            mask:
                Optional shifted-window attention mask.

            return_attention:
                whether to return attention maps

        Returns:
            [B_, N, C]
        """

        B_, N, C = x.shape

        qkv = (
            self.qkv(x)
            .reshape(
                B_,
                N,
                3,
                self.num_heads,
                self.head_dim,
            )
            .permute(2, 0, 3, 1, 4)
        )

        q, k, v = qkv.unbind(0)

        # Cosine attention
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = q @ k.transpose(-2, -1)

        # Learnable temperature
        logit_scale = torch.clamp(
            self.logit_scale,
            max=self.logit_scale_max,
        ).exp()

        attn = attn * logit_scale

        # Continuous relative position bias
        relative_bias = self.relative_position_bias()

        attn = attn + relative_bias.unsqueeze(0)

        # Shifted-window mask
        if mask is not None:
            nW = mask.shape[0]

            attn = (
                attn.view(
                    B_ // nW,
                    nW,
                    self.num_heads,
                    N,
                    N,
                )
                + mask.unsqueeze(1).unsqueeze(0)
            )

            attn = attn.view(
                -1,
                self.num_heads,
                N,
                N,
            )

        # Convert logits to attention probabilities
        attn = F.softmax(attn, dim=-1)

        # Save attention BEFORE dropout
        #
        # This is important for visualization because the
        # visualization should represent the actual attention
        # distribution, not the randomly dropped version.
        attention_map = None
        
        if return_attention:
            attention_map = attn.detach()
            
        attn = self.attn_drop(attn)

        # Attention × V
        x = (
            attn @ v
        ).transpose(1, 2).reshape(
            B_,
            N,
            C,
        )

        x = self.proj(x)
        x = self.proj_drop(x)

        if return_attention:
            return x, attention_map

        return x


# ============================================================
# Swin V2 Block
# ============================================================

class SwinV2Block(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
    ):
        super().__init__()

        assert 0 <= shift_size < window_size

        self.dim = dim
        self.window_size = window_size
        self.shift_size = shift_size

        # Pre-normalization
        self.norm1 = nn.LayerNorm(dim)

        self.attn = SwinV2WindowAttention(
            dim=dim,
            window_size=window_size,
            num_heads=num_heads,
            attn_drop=attn_dropout,
            proj_drop=dropout,
        )

        self.norm2 = nn.LayerNorm(dim)

        self.mlp = Mlp(
            dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            dropout=dropout,
        )

    def create_mask(
        self,
        H: int,
        W: int,
        device,
    ):
        """
        Create attention mask for shifted windows.
        """

        if self.shift_size == 0:
            return None

        img_mask = torch.zeros(
            (1, H, W, 1),
            device=device,
        )

        h_slices = (
            slice(0, -self.window_size),
            slice(
                -self.window_size,
                -self.shift_size
            ),
            slice(-self.shift_size, None),
        )

        w_slices = (
            slice(0, -self.window_size),
            slice(
                -self.window_size,
                -self.shift_size
            ),
            slice(-self.shift_size, None),
        )

        cnt = 0

        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(
            img_mask,
            self.window_size,
        )

        mask_windows = mask_windows.view(
            -1,
            self.window_size * self.window_size,
        )

        attn_mask = (
            mask_windows.unsqueeze(1)
            - mask_windows.unsqueeze(2)
        )

        attn_mask = attn_mask.masked_fill(
            attn_mask != 0,
            float("-inf"),
        )

        attn_mask = attn_mask.masked_fill(
            attn_mask == 0,
            0.0,
        )

        return attn_mask

    def forward(self, x, return_attention=False):
        """
        Args:
            x:
                [B, H, W, C]
        """

        B, H, W, C = x.shape

        shortcut = x

        x = self.norm1(x)

        # Pad if necessary.
        pad_b = (
            self.window_size
            - H % self.window_size
        ) % self.window_size

        pad_r = (
            self.window_size
            - W % self.window_size
        ) % self.window_size

        if pad_b > 0 or pad_r > 0:
            x = F.pad(
                x,
                (0, 0, 0, pad_r, 0, pad_b),
            )

        Hp, Wp = x.shape[1], x.shape[2]

        # Cyclic shift
        if self.shift_size > 0:

            shifted_x = torch.roll(
                x,
                shifts=(
                    -self.shift_size,
                    -self.shift_size,
                ),
                dims=(1, 2),
            )

        else:
            shifted_x = x

        # Windows partition
        x_windows = window_partition(
            shifted_x,
            self.window_size,
        )

        x_windows = x_windows.view(
            -1,
            self.window_size * self.window_size,
            C,
        )

        # Attention
        attn_mask = self.create_mask(
            Hp,
            Wp,
            x.device,
        )

        if return_attention:
        
            attn_windows, attention_map = self.attn(
                x_windows,
                mask=attn_mask,
                return_attention=True,
            )

        else:

            attn_windows = self.attn(
                x_windows,
                mask=attn_mask,
                return_attention=False,
            )

            attention_map = None
        

        # Reverse windows
        attn_windows = attn_windows.view(
            -1,
            self.window_size,
            self.window_size,
            C,
        )

        shifted_x = window_reverse(
            attn_windows,
            self.window_size,
            Hp,
            Wp,
        )

        # Reverse cyclic shift
        if self.shift_size > 0:

            x = torch.roll(
                shifted_x,
                shifts=(
                    self.shift_size,
                    self.shift_size,
                ),
                dims=(1, 2),
            )

        else:
            x = shifted_x

        # Remove padding.
        x = x[:, :H, :W, :]

        # Residual connection
        x = shortcut + x

        # MLP + residual
        x = x + self.mlp(
            self.norm2(x)
        )

        if return_attention:
            return x, attention_map
        
        return x


# ============================================================
# Patch Merging
# ============================================================

class PatchMerging(nn.Module):
    """
    Downsample spatial resolution by 2 while increasing channels.
    """

    def __init__(
        self,
        dim: int,
        out_dim: int = None,
    ):
        super().__init__()

        out_dim = out_dim or dim * 2

        self.dim = dim
        self.out_dim = out_dim

        self.norm = nn.LayerNorm(
            4 * dim
        )

        self.reduction = nn.Linear(
            4 * dim,
            out_dim,
            bias=False,
        )

    def forward(self, x):
        """
        x:
            [B, H, W, C]
        """

        B, H, W, C = x.shape

        # Pad odd dimensions.
        pad_h = H % 2
        pad_w = W % 2

        if pad_h or pad_w:
            x = F.pad(
                x,
                (0, 0, 0, pad_w, 0, pad_h),
            )

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]

        x = torch.cat(
            [x0, x1, x2, x3],
            dim=-1,
        )

        x = self.norm(x)

        x = self.reduction(x)

        return x


# ============================================================
# Swin V2 Stage
# ============================================================

class SwinV2Stage(nn.Module):

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        downsample: bool = True,
    ):
        super().__init__()

        self.blocks = nn.ModuleList()

        for i in range(depth):

            shift_size = (
                0
                if i % 2 == 0
                else window_size // 2
            )

            self.blocks.append(
                SwinV2Block(
                    dim=dim,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=shift_size,
                    mlp_ratio=mlp_ratio,
                )
            )

        if downsample:
            self.downsample = PatchMerging(
                dim=dim,
                out_dim=dim * 2,
            )
        else:
            self.downsample = None

    def forward(self, x, return_attention=False):

        attention_maps = []

        for block in self.blocks:
            if return_attention:
            
                x, attention = block(
                    x,
                    return_attention=True,
                )

                attention_maps.append(attention)

            else:

                x = block(
                    x,
                    return_attention=False,
                )
            
        features = x

        if self.downsample is not None:
            x = self.downsample(x)
        else:
            x = None

        if return_attention:
            return x, features, attention_maps

        return x, features


# ============================================================
# Lightweight Swin V2 Encoder
# ============================================================

class LightweightSwinV2PureEncoder(nn.Module):
    """
    Lightweight hierarchical Swin V2 encoder designed for
    2D medical-image segmentation.

    Input:
        [B, C, H, W]

    Returns:
        Multi-scale features.
    """

    def __init__(
        self,
        in_channels: int = 32,
        embed_dim: int = 64,
        depths: Tuple[int, ...] = (2, 2, 2),
        num_heads: Tuple[int, ...] = (2, 4, 8),
        window_size: int = 7,
    ):
        super().__init__()

        assert len(depths) == len(num_heads)

        self.num_stages = len(depths)

        # ----------------------------------------------------
        # Patch embedding
        #
        # CNN feature map enters Swin here.
        # ----------------------------------------------------

        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=2,
            stride=2,
        )

        self.stages = nn.ModuleList()

        dim = embed_dim

        for i in range(self.num_stages):

            is_last = (
                i == self.num_stages - 1
            )

            self.stages.append(
                SwinV2Stage(
                    dim=dim,
                    depth=depths[i],
                    num_heads=num_heads[i],
                    window_size=window_size,
                    downsample=not is_last,
                )
            )

            if not is_last:
                dim *= 2

    def forward(self, x, return_attention=False):
        """
        Args:
            x:
                [B, C, H, W]

            return_attention:
                boolean

        Returns:
            features:
                List of tensors in BCHW format.
        """

        x = self.patch_embed(x)

        # BCHW -> BHWC
        x = x.permute(
            0, 2, 3, 1
        ).contiguous()

        features = []
        attention_maps = []

        for stage in self.stages:

            if return_attention:
            
                x, stage_feature, stage_attention = (
                    stage(
                        x,
                        return_attention=True,
                    )
                )

                attention_maps.append(
                    stage_attention
                )

            else:

                x, stage_feature = stage(
                    x,
                    return_attention=False,
                )

            # BHWC -> BCHW
            stage_feature = (
                stage_feature
                .permute(0, 3, 1, 2)
                .contiguous()
            )

            features.append(stage_feature)

            # if x is not None:
            #     pass

        if return_attention:
            return features, attention_maps

        return features


def test():
    swin_pure_encoder = LightweightSwinV2PureEncoder(
        in_channels=5,
        embed_dim=64,
        depths=(2, 2, 2),
        num_heads=(2, 4, 8),
        window_size=7,
    )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )
    device = torch.device("cuda:0")
    # print(device)
    swin_pure_encoder.to(device)

    total_trainable_params = sum(p.numel() for p in swin_pure_encoder.parameters() if p.requires_grad)
    print("Total trainable parameters count", total_trainable_params)
    total_params = sum(p.numel() for p in swin_pure_encoder.parameters())
    print("Total parameters count", total_params)

    # x = torch.randn(
    #     2, 64, 176, 208
    # )

    x = torch.randn(
        2, 5, 128, 128,
        # device=device
    )

    x = x.to(device)
    print(x.device, x.dtype)
    for i in range(1000):
        features = swin_pure_encoder(x)

    for f in features:
        print(f.shape)

def test2():
    from visualize import visualize_swin_attention, visualize_swin_spatial_attention
    from matplotlib import pyplot as plt
    
    swin_pure_encoder = LightweightSwinV2PureEncoder(
        in_channels=5,
        embed_dim=64,
        depths=(2, 2, 2),
        num_heads=(2, 4, 8),
        window_size=7,
    )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )
    device = torch.device("cuda:0")
    swin_pure_encoder.to(device)
    swin_pure_encoder.eval()

    x = torch.randn(
        2, 5, 128, 128,
        device=device
    )

    with torch.no_grad():

        features, attention_maps = swin_pure_encoder(
            x,
            return_attention=True,
        )

        for f in features:
            print(f.shape)

    fig, axes = visualize_swin_attention(
        image=x[0, 2],
        attention_maps=attention_maps,
        stage=2,
        block=1,
        batch_index=0,
        batch_size=2,
        head="mean",
    )

    plt.show()

    attention_map, fig, axes = visualize_swin_spatial_attention(
        image=x[0, 2],
        attention_maps=attention_maps,
        stage=1,
        feature_size=(32, 32),
        batch_size=2,
        shift_sizes=[0, 3],
        blocks=[0, 1],
        batch_index=0,
        head="mean",
        aggregate_blocks="mean",
        attention_mode="received",
        window_size=7,
    )

    plt.show()

    
if __name__ == "__main__":
    test()
