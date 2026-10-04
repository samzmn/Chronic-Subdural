import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from network.conv_utils import ConvNormAct, ResidualBlock


class ResidualDecoderStage(nn.Module):
    """
    Upsample -> concatenate skip -> residual refinement.
    """

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm="instance",
    ):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )

        self.fusion = ResidualBlock(
            out_channels + skip_channels,
            out_channels,
            norm=norm,
        )

        self.refine = ResidualBlock(
            out_channels,
            out_channels,
            norm=norm,
        )

    def forward(
        self,
        x,
        skip,
    ):

        x = self.up(x)
        
        # Handles odd spatial dimensions.
        if x.shape[-2:] != skip.shape[-2:]:

            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        x = torch.cat(
            [
                x,
                skip,
            ],
            dim=1,
        )

        x = self.fusion(x)
        x = self.refine(x)

        return x


class ResidualDecoder(nn.Module):

    def __init__(
        self,
        base_channels=32,
        n_classes=4,
        norm="instance",
    ):
        super().__init__()

        c1 = base_channels       # 32
        c2 = base_channels * 2   # 64
        c3 = base_channels * 4   # 128
        c4 = base_channels * 8   # 256
        c5 = base_channels * 8   # 256

        # H/16 -> H/8
        self.dec4 = ResidualDecoderStage(
            in_channels=c5,
            skip_channels=c4,
            out_channels=c4,
            norm=norm,
        )

        # H/8 -> H/4
        self.dec3 = ResidualDecoderStage(
            in_channels=c4,
            skip_channels=c3,
            out_channels=c3,
            norm=norm,
        )

        # H/4 -> H/2
        self.dec2 = ResidualDecoderStage(
            in_channels=c3,
            skip_channels=c2,
            out_channels=c2,
            norm=norm,
        )

        # H/2 -> H
        self.dec1 = ResidualDecoderStage(
            in_channels=c2,
            skip_channels=c1,
            out_channels=c1,
            norm=norm,
        )

    def forward(
        self,
        x,
        cnn_features,
    ):

        f1, f2, f3, f4 = cnn_features
        print(x.shape)
        x = self.dec4(
            x,
            f4,
        )
        print(x.shape)
        x = self.dec3(
            x,
            f3,
        )
        print(x.shape)
        x = self.dec2(
            x,
            f2,
        )
        print(x.shape)
        x = self.dec1(
            x,
            f1,
        )

        return x


class ResidualDecoderStage2(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        norm="instance",
    ):
        super().__init__()

        self.fusion = ResidualBlock(
            in_channels + skip_channels,
            in_channels,
            norm=norm,
        )

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )

        self.refine = ResidualBlock(
            out_channels,
            out_channels,
            norm=norm,
        )

    def forward(
        self,
        x,
        skip,
    ):
        
        x = torch.cat(
            [
                x,
                skip,
            ],
            dim=1,
        )

        x = self.fusion(x)
        x = self.up(x)
        x = self.refine(x)

        return x


class ResidualDecoderBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        norm="instance",
    ):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2,
        )

        self.refine1 = ResidualBlock(
            out_channels,
            out_channels,
            norm=norm,
        )
        
        self.refine2 = ResidualBlock(
            out_channels,
            out_channels,
            norm=norm,
        )

    def forward(
        self,
        x,
    ):

        x = self.up(x)
        x = self.refine1(x)

        return self.refine2(x)


class FusionResidualDecoderBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        norm="instance",
        up_sample=True,
        deeper=True,
    ):
        super().__init__()

        self.up_sample = up_sample
        self.deeper = deeper

        if up_sample:
            self.fuse = ResidualBlock(
                in_channels * 2,
                in_channels,
                norm=norm,
            )

            self.up = nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=2,
                stride=2,
            )

        self.refine1 = ResidualBlock(
            in_channels=out_channels if up_sample else in_channels,
            out_channels=out_channels,
            norm=norm,
        )
        if deeper:
            self.refine2 = ResidualBlock(
                out_channels,
                out_channels,
                norm=norm,
            )

    def forward(
        self,
        x,
        swin_features=None,
        cnn_features=None
    ):

        if self.up_sample:
            fused = torch.cat(
                [
                    cnn_features,
                    swin_features,
                ],
                dim=1,
            )

            fused = self.fuse(fused)

            x += fused
            x = self.up(x)

        # skip = x
        if self.deeper:
            x = self.refine2(x)
        # torch.testing.assert_close(skip, x) # AssertionError: Tensor-likes are not close!
        return self.refine1(x)
    