import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple


# ============================================================
# Basic building blocks
# ============================================================

class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=1,
        norm="instance",
        activation=True,
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )

        if norm == "batch":
            self.norm = nn.BatchNorm2d(out_channels)
        elif norm == "instance":
            self.norm = nn.InstanceNorm2d(
                out_channels,
                affine=True
            )
        elif norm == "group":
            self.norm = nn.GroupNorm(
                num_groups=min(8, out_channels),
                num_channels=out_channels
            )
        else:
            self.norm = nn.Identity()

        self.activation = (
            nn.GELU()
            if activation
            else nn.Identity()
        )

    def forward(self, x):
        return self.activation(
            self.norm(
                self.conv(x)
            )
        )


class ResidualBlock(nn.Module):
    """
    Residual CNN block.

    x
     |
     +---- Conv -> Norm -> Act -> Conv -> Norm ----+
     |                                             |
     +---------------- projection ----------------+
                         |
                       Add
                         |
                       Act
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        norm="instance",
        dropout=0.0,
    ):
        super().__init__()

        self.conv1 = ConvNormAct(
            in_channels,
            out_channels,
            norm=norm,
            activation=True,
        )

        self.conv2 = ConvNormAct(
            out_channels,
            out_channels,
            norm=norm,
            activation=False,
        )

        if in_channels != out_channels:
            self.shortcut = ConvNormAct(
                in_channels,
                out_channels,
                kernel_size=1,
                padding=0,
                norm=norm,
                activation=False,
            )
        else:
            self.shortcut = nn.Identity()

        self.dropout = (
            nn.Dropout2d(dropout)
            if dropout > 0
            else nn.Identity()
        )

        self.activation = nn.GELU()

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.dropout(out)
        out = self.conv2(out)

        out = out + identity
        out = self.activation(out)

        return out


# ============================================================
# CNN + Swin fusion
# ============================================================

class CNNTransformerFusion(nn.Module):
    """
    Fuse CNN and Swin features at H/8.

    CNN:
        256 channels

    Swin:
        256 channels

    Concatenate:
        512

    Fuse:
        256
    """

    def __init__(
        self,
        in_channels=256,
        out_channels=None,
        norm="instance",
    ):
        super().__init__()
        if out_channels is None:
            out_channels = in_channels

        self.fusion = nn.Sequential(

            nn.Conv2d(
                in_channels * 2,
                out_channels,
                kernel_size=1,
                bias=False,
            ),

            (
                nn.InstanceNorm2d(
                    out_channels,
                    affine=True,
                )
                if norm == "instance"
                else nn.BatchNorm2d(out_channels)
            ),

            nn.GELU(),

            ResidualBlock(
                out_channels,
                out_channels,
                norm=norm,
            ),
        )

    def forward(
        self,
        cnn_features,
        swin_features,
    ):

        x = torch.cat(
            [
                cnn_features,
                swin_features,
            ],
            dim=1,
        )

        return self.fusion(x)

