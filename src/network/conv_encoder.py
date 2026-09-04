import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from network.conv_utils import ConvNormAct, ResidualBlock


class CNNEncoderStage(nn.Module):
    """
    One resolution level.

    Optional downsampling is performed before the residual blocks.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        downsample=True,
        num_blocks=2,
        norm="instance",
    ):
        super().__init__()

        if downsample:
            self.downsample = ConvNormAct(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                norm=norm,
            )
        else:
            self.downsample = ConvNormAct(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                norm=norm,
            )

        blocks = []

        for _ in range(num_blocks):
            blocks.append(
                ResidualBlock(
                    out_channels,
                    out_channels,
                    norm=norm,
                )
            )

        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):

        x = self.downsample(x)
        x = self.blocks(x)

        return x


class ResidualCNNEncoder(nn.Module):
    """
    CNN encoder used before the Swin branch.

    Resolution hierarchy:

        Input
          |
          v
        32 channels    H
          |
          v
        64 channels    H/2
          |
          v
        128 channels   H/4
          |
          v
        256 channels   H/8
          |
          v
       Swin branch

    Returns all feature levels for decoder skip connections.
    """

    def __init__(
        self,
        in_channels,
        base_channels=32,
        norm="instance",
    ):
        super().__init__()

        c1 = base_channels       # 32
        c2 = base_channels * 2   # 64
        c3 = base_channels * 4   # 128
        c4 = base_channels * 8   # 256

        # H
        self.stage1 = CNNEncoderStage(
            in_channels,
            c1,
            downsample=True,
            num_blocks=2,
            norm=norm,
        )

        # H/2
        self.stage2 = CNNEncoderStage(
            c1,
            c2,
            downsample=True,
            num_blocks=2,
            norm=norm,
        )

        # H/4
        self.stage3 = CNNEncoderStage(
            c2,
            c3,
            downsample=True,
            num_blocks=2,
            norm=norm,
        )

        # H/8
        self.stage4 = CNNEncoderStage(
            c3,
            c4,
            downsample=True,
            num_blocks=2,
            norm=norm,
        )

    def forward(self, x):

        f1 = self.stage1(x)   # 32, H
        f2 = self.stage2(f1)  # 64, H/2
        f3 = self.stage3(f2)  # 128, H/4
        f4 = self.stage4(f3)  # 256, H/8

        return [f1, f2, f3, f4]
    