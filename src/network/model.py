import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from network.conv_encoder import ResidualCNNEncoder, CNNEncoderStage
from network.conv_decoder import ResidualDecoder, ResidualDecoderStage, ResidualDecoderStage2, ResidualDecoderBlock
from network.conv_utils import CNNTransformerFusion
from network.swin import LightweightSwinV2PureEncoder, SwinV2Stage


class BaseUNetAutoEncoder(nn.Module):
    def __init__(
        self,
        in_channels,
        n_classes=4,
        base_channels=32,
        norm="instance",
    ):
        super().__init__()

        self.encoder1 = CNNEncoderStage(in_channels, base_channels, norm=norm)
        self.encoder2 = CNNEncoderStage(base_channels, base_channels * 2, norm=norm)
        self.encoder3 = CNNEncoderStage(base_channels * 2, base_channels * 4, norm=norm)
        self.encoder4 = CNNEncoderStage(base_channels * 4, base_channels * 8, norm=norm)
        self.encoder5 = CNNEncoderStage(base_channels * 8, base_channels * 16, norm=norm)
        self.encoder6 = CNNEncoderStage(base_channels * 16, base_channels, norm=norm, downsample=False)

        self.decoder5 = ResidualDecoderBlock(base_channels, base_channels * 16, norm=norm)
        self.decoder4 = ResidualDecoderBlock(base_channels * 16, base_channels * 8, norm=norm)
        self.decoder3 = ResidualDecoderBlock(base_channels * 8, base_channels * 4, norm=norm)
        self.decoder2 = ResidualDecoderBlock(base_channels * 4, base_channels * 2, norm=norm)
        self.decoder1 = ResidualDecoderBlock(base_channels * 2, base_channels, norm=norm)

        self.out = nn.Conv2d(
            base_channels,
            n_classes,
            kernel_size=1,
        )

    def forward(self, x):

        encoded = self.encoder1(x)
        encoded = self.encoder2(encoded)
        encoded = self.encoder3(encoded)
        encoded = self.encoder4(encoded)
        encoded = self.encoder5(encoded)
        encoded = self.encoder6(encoded)

        decoded = self.decoder5(encoded)
        decoded = self.decoder4(decoded)
        decoded = self.decoder3(decoded)
        decoded = self.decoder2(decoded)
        decoded = self.decoder1(decoded)
        
        logits = self.out(decoded)

        return logits

    
class SwinSeperatedResidualUNet(nn.Module):
    """
    Complete architecture.

    Input
      |
      v
    CNN Residual Encoder
      |
      +--------------------+
      |                    |
      |                    v
      |               Swin branch
      |                    |
      |                    |
      +------ Fusion <-----+
             |
             v
       Residual Decoder
             |
             v
       Segmentation logits

    Feature hierarchy:

        f1 = 32   @ H
        f2 = 64   @ H/2
        f3 = 128  @ H/4
        f4 = 256  @ H/8

        Swin:
        256      @ H/8

        Decoder:
        128      @ H/4
        64       @ H/2
        32       @ H
    """

    def __init__(
        self,
        in_channels,
        n_classes=4,
        base_channels=32,
        swin_depth=2,
        swin_heads=8,
        window_size=7,
        norm="instance",
    ):
        super().__init__()

        self.encoder1 = CNNEncoderStage(in_channels, base_channels, norm=norm, downsample=True)
        self.encoder2 = CNNEncoderStage(base_channels, base_channels * 2, norm=norm)
        self.encoder3 = CNNEncoderStage(base_channels * 2, base_channels * 4, norm=norm)
        self.encoder4 = CNNEncoderStage(base_channels * 4, base_channels * 8, norm=norm)
        self.encoder5 = CNNEncoderStage(base_channels * 8, base_channels * 16, norm=norm)
        # self.encoder6 = CNNEncoderStage(base_channels * 16, base_channels * 32, norm=norm)
        # self.encoder7 = CNNEncoderStage(base_channels * 32, base_channels * 32, norm=norm)

        self.swin = LightweightSwinV2PureEncoder(
            in_channels=in_channels,
            embed_dim=base_channels,
            depths=(swin_depth, swin_depth, swin_depth, swin_depth, swin_depth),
            num_heads=(4, 4, 8, 16, 32),
            window_size=window_size,
        )

        # CNN + Swin fusion
        self.fusion = CNNTransformerFusion(
            in_channels=base_channels * 16,
            out_channels=base_channels,
            norm=norm,
        )

        # self.decoder7 = ResidualDecoderBlock(base_channels * 32, base_channels * 32, norm=norm)
        # self.decoder6 = ResidualDecoderBlock(base_channels * 64, base_channels * 32, norm=norm)
        self.decoder5 = ResidualDecoderBlock(base_channels, base_channels * 16, norm=norm)
        self.decoder4 = ResidualDecoderBlock(base_channels * 16, base_channels * 8, norm=norm)
        self.decoder3 = ResidualDecoderBlock(base_channels * 8, base_channels * 4, norm=norm)
        self.decoder2 = ResidualDecoderBlock(base_channels * 4, base_channels * 2, norm=norm)
        self.decoder1 = ResidualDecoderBlock(base_channels * 2, base_channels, norm=norm)

        self.out = nn.Conv2d(
            base_channels,
            n_classes,
            kernel_size=1,
        )

    def forward(
        self,
        x,
        return_attention=False,
    ):

        # CNN encoder
        f1 = self.encoder1(x)
        encoded = self.encoder2(f1)
        encoded = self.encoder3(encoded)
        encoded = self.encoder4(encoded)
        encoded = self.encoder5(encoded)
        # encoded = self.encoder6(encoded)
        # encoded = self.encoder7(encoded)

        # print("encoded shape", encoded.shape)
        # Swin
        if return_attention:
            swin_features, atten_maps = self.swin(x) # BCHW -> BHWC
        else:
            swin_features = self.swin(x) # BCHW -> BHWC

        # print("swin encoded shape", swin_features[-1].shape)
        # CNN + Swin fusion
        fused = self.fusion(
            encoded,
            swin_features[-1],
        )
        # print("fused shape", fused.shape)
        # Residual decoder
        # decoded = self.decoder(
        #     fused,
        #     cnn_features,
        # )
        # decoded = self.decoder7(fused)
        # decoded = self.decoder6(fused)
        decoded = self.decoder5(fused)
        decoded = self.decoder4(decoded)
        decoded = self.decoder3(decoded)
        decoded = self.decoder2(decoded)
        decoded = self.decoder1(decoded)
        
        logits = self.out(decoded)

        # Output
        if return_attention:
            logits, atten_maps

        return logits


class SwinMixedResidualUNet(nn.Module):
    def __init__(self,
        in_channels,
        n_classes=4,
        base_channels=32,
        window_size=7,
        norm="instance", 
        *args, 
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)

        self.encoder1 = CNNEncoderStage(in_channels, base_channels, norm=norm)
        self.encoder2 = CNNEncoderStage(base_channels, base_channels * 2, norm=norm)
        self.encoder3 = CNNEncoderStage(base_channels * 2, base_channels * 4, norm=norm)
        self.encoder4 = CNNEncoderStage(base_channels * 4, base_channels * 8, norm=norm)

        self.swin_encoder1 = SwinV2Stage(dim=base_channels, depth=2, num_heads=2, window_size=window_size, downsample=False)
        self.swin_encoder2 = SwinV2Stage(dim=base_channels * 2, depth=2, num_heads=4, window_size=window_size, downsample=False)
        self.swin_encoder3 = SwinV2Stage(dim=base_channels * 4, depth=2, num_heads=8, window_size=window_size, downsample=False)
        self.swin_encoder4 = SwinV2Stage(dim=base_channels * 8, depth=2, num_heads=16, window_size=window_size, downsample=False)

        self.fuse_encoder1 = CNNTransformerFusion(base_channels, norm=norm)
        self.fuse_encoder2 = CNNTransformerFusion(base_channels * 2, norm=norm)
        self.fuse_encoder3 = CNNTransformerFusion(base_channels * 4, norm=norm)
        self.fuse_encoder4 = CNNTransformerFusion(base_channels * 8, norm=norm)

        self.decoder4 = ResidualDecoderStage2(base_channels * 8, base_channels * 8, base_channels * 4, norm=norm)
        self.decoder3 = ResidualDecoderStage2(base_channels * 4, base_channels * 4, base_channels * 2, norm=norm)
        self.decoder2 = ResidualDecoderStage2(base_channels * 2, base_channels * 2, base_channels, norm=norm)
        self.decoder1 = ResidualDecoderStage2(base_channels, base_channels, base_channels, norm=norm)

        self.out = nn.Conv2d(base_channels, n_classes, kernel_size=1)

    def forward(self, x, return_attention=False):
        attention_maps = []

        f1 = self.encoder1(x)
        if return_attention:
            _, swin_features1, atten_maps = self.swin_encoder1(f1.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features1 = self.swin_encoder1(f1.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features1 = (
            swin_features1
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        print("encoder1 :", f1.shape, swin_features1.shape)

        f2 = self.encoder2(f1)
        if return_attention:
            _, swin_features2, atten_maps = self.swin_encoder2(f2.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features2 = self.swin_encoder2(f2.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features2 = (
            swin_features2
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        print("encoder2 :", f2.shape, swin_features2.shape)

        f3 = self.encoder3(f2)
        if return_attention:
            _, swin_features3, atten_maps = self.swin_encoder3(f3.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features3 = self.swin_encoder3(f3.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features3 = (
            swin_features3
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        print("encoder3 :", f3.shape, swin_features3.shape)

        f4 = self.encoder4(f3)
        if return_attention:
            _, swin_features4, atten_maps = self.swin_encoder4(f4.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features4 = self.swin_encoder4(f4.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features4 = (
            swin_features4
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        print("encoder4 :", f4.shape, swin_features4.shape)

        Z = self.decoder4(f4, self.fuse_encoder4(f4, swin_features4))
        print(Z.shape)
        Z = self.decoder3(Z, self.fuse_encoder3(f3, swin_features3))
        print(Z.shape)
        Z = self.decoder2(Z, self.fuse_encoder2(f2, swin_features2))
        print(Z.shape)
        Z = self.decoder1(Z, self.fuse_encoder1(f1, swin_features1))
        print(Z.shape)

        if return_attention:
            return self.out(Z), attention_maps
        
        return self.out(Z)


class SwinPyramidResidualUNet(nn.Module):
    def __init__(self,
        in_channels,
        n_classes=4,
        base_channels=32,
        swin_depth = 2,
        window_size=7,
        norm="instance", 
        *args, 
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)

        self.encoder1 = CNNEncoderStage(in_channels, base_channels, norm=norm)
        self.encoder2 = CNNEncoderStage(base_channels, base_channels * 2, norm=norm)
        self.encoder3 = CNNEncoderStage(base_channels * 2, base_channels * 4, norm=norm)
        self.encoder4 = CNNEncoderStage(base_channels * 4, base_channels * 8, norm=norm)
        self.encoder5 = CNNEncoderStage(base_channels * 8, base_channels * 16, norm=norm)
        self.encoder6 = CNNEncoderStage(base_channels * 16, base_channels * 32, norm=norm)

        self.swin_encoder1 = SwinV2Stage(dim=base_channels, depth=swin_depth, num_heads=2, window_size=window_size, downsample=False)
        self.swin_encoder2 = SwinV2Stage(dim=base_channels * 2, depth=swin_depth, num_heads=4, window_size=window_size, downsample=False)
        self.swin_encoder3 = SwinV2Stage(dim=base_channels * 4, depth=swin_depth, num_heads=8, window_size=window_size, downsample=False)
        self.swin_encoder4 = SwinV2Stage(dim=base_channels * 8, depth=swin_depth, num_heads=16, window_size=window_size, downsample=False)
        self.swin_encoder5 = SwinV2Stage(dim=base_channels * 16, depth=swin_depth, num_heads=32, window_size=window_size, downsample=False)
        self.swin_encoder6 = SwinV2Stage(dim=base_channels * 32, depth=swin_depth, num_heads=64, window_size=window_size, downsample=False)

        self.fuse_encoder1 = CNNTransformerFusion(base_channels, norm=norm)
        self.fuse_encoder2 = CNNTransformerFusion(base_channels * 2, norm=norm)
        self.fuse_encoder3 = CNNTransformerFusion(base_channels * 4, norm=norm)
        self.fuse_encoder4 = CNNTransformerFusion(base_channels * 8, norm=norm)
        self.fuse_encoder5 = CNNTransformerFusion(base_channels * 16, norm=norm)
        self.fuse_encoder6 = CNNTransformerFusion(base_channels * 32, norm=norm)

        # self.decoder4 = ResidualDecoderStage2(base_channels * 8, base_channels * 8, base_channels * 4, norm=norm)
        # self.decoder3 = ResidualDecoderStage2(base_channels * 4, base_channels * 4, base_channels * 2, norm=norm)
        # self.decoder2 = ResidualDecoderStage2(base_channels * 2, base_channels * 2, base_channels, norm=norm)
        # self.decoder1 = ResidualDecoderStage2(base_channels, base_channels, base_channels, norm=norm)
        self.decoder6 = ResidualDecoderBlock(base_channels * 32, base_channels * 16, norm=norm)
        self.decoder5 = ResidualDecoderBlock(base_channels * 16, base_channels * 8, norm=norm)
        self.decoder4 = ResidualDecoderBlock(base_channels * 8, base_channels * 4, norm=norm)
        self.decoder3 = ResidualDecoderBlock(base_channels * 4, base_channels * 2, norm=norm)
        self.decoder2 = ResidualDecoderBlock(base_channels * 2, base_channels, norm=norm)
        self.decoder1 = ResidualDecoderBlock(base_channels, base_channels, norm=norm)

        self.out = nn.Conv2d(base_channels, n_classes, kernel_size=1)

    def forward(self, x, return_attention=False):
        attention_maps = []

        encoded = self.encoder1(x)
        if return_attention:
            _, swin_features1, atten_maps = self.swin_encoder1(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features1 = self.swin_encoder1(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features1 = (
            swin_features1
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        
        encoded = self.fuse_encoder1(encoded, swin_features1)

        encoded = self.encoder2(encoded)
        if return_attention:
            _, swin_features2, atten_maps = self.swin_encoder2(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features2 = self.swin_encoder2(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features2 = (
            swin_features2
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        
        encoded = self.fuse_encoder2(encoded, swin_features2)

        encoded = self.encoder3(encoded)
        if return_attention:
            _, swin_features3, atten_maps = self.swin_encoder3(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features3 = self.swin_encoder3(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features3 = (
            swin_features3
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        
        encoded = self.fuse_encoder3(encoded, swin_features3)

        encoded = self.encoder4(encoded)
        if return_attention:
            _, swin_features4, atten_maps = self.swin_encoder4(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features4 = self.swin_encoder4(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features4 = (
            swin_features4
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        
        encoded = self.fuse_encoder4(encoded, swin_features4)

        encoded = self.encoder5(encoded)
        if return_attention:
            _, swin_features5, atten_maps = self.swin_encoder5(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features5 = self.swin_encoder5(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features5 = (
            swin_features5
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        
        encoded = self.fuse_encoder5(encoded, swin_features5)

        encoded = self.encoder6(encoded)
        if return_attention:
            _, swin_features6, atten_maps = self.swin_encoder6(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
            attention_maps.append(atten_maps)
        else:
            _, swin_features6 = self.swin_encoder6(encoded.permute(0, 2, 3, 1).contiguous()) # BCHW -> BHWC
        # BHWC -> BCHW
        swin_features6 = (
            swin_features6
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        
        encoded = self.fuse_encoder6(encoded, swin_features6)

        # print(f"{encoded.shape=}")

        # Z = self.decoder4(f4, swin_features4)
        # Z = self.decoder3(Z, f3)
        # Z = self.decoder2(Z, f2)
        # Z = self.decoder1(Z, f1)
        decoded = self.decoder6(encoded)
        decoded = self.decoder5(decoded)
        decoded = self.decoder4(decoded)
        decoded = self.decoder3(decoded)
        decoded = self.decoder2(decoded)
        decoded = self.decoder1(decoded)

        if return_attention:
            return self.out(decoded), attention_maps
        
        return self.out(decoded)


def test_separated(base_channels=16):
    model = SwinSeperatedResidualUNet(
        in_channels=5,
        n_classes=1,
        base_channels=base_channels,
        swin_depth=4,
        swin_heads=8,
        window_size=7,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )
    device = torch.device("cuda:0")
    # print(device)
    model.to(device)
    model.eval()

    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total trainable parameters count", total_trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters count", total_params)

    x = torch.randn(
        2, 5, 256, 256,
        device=device
    )

    print(x.device, x.dtype, x.shape)
    out = model(x)

    print(out.shape)


def test_mixed():
    model = SwinMixedResidualUNet(
        in_channels=5,
        n_classes=4,
        base_channels=32,
        window_size=7,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )
    device = torch.device("cuda:0")
    # print(device)
    model.to(device)
    model.eval()

    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total trainable parameters count", total_trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters count", total_params)

    x = torch.randn(
        2, 5, 256, 256,
        device=device
    )

    out = model(x)

    print(out.shape)


def test_pyramid():
    model = SwinPyramidResidualUNet(
        in_channels=5,
        n_classes=1,
        base_channels=16,
        swin_depth = 4,
        window_size=7,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )
    device = torch.device("cuda:0")
    # print(device)
    model.to(device)
    model.eval()

    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total trainable parameters count", total_trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters count", total_params)

    x = torch.randn(
        2, 5, 256, 256,
        device=device
    )

    out = model(x)

    print(out.shape)


def test_base_unn(base_channels=16):
    model = BaseUNetAutoEncoder(
        in_channels=5,
        n_classes=1,
        base_channels=base_channels,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available."
        )
    device = torch.device("cuda:0")
    
    model.to(device)
    model.eval()

    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Total trainable parameters count", total_trainable_params)
    total_params = sum(p.numel() for p in model.parameters())
    print("Total parameters count", total_params)

    x = torch.randn(
        2, 5, 256, 256,
        device=device
    )

    print(x.device, x.dtype, x.shape)
    out = model(x)

    print(out.shape)

if __name__ == "__main__":
    from conv_decoder import ResidualDecoder, ResidualDecoderStage, ResidualDecoderStage2, ResidualDecoderBlock
    from conv_utils import CNNTransformerFusion
    from swin import LightweightSwinV2PureEncoder, SwinV2Stage
    from conv_encoder import ResidualCNNEncoder, CNNEncoderStage

    test_pyramid()
