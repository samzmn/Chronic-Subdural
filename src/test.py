import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from network.conv_encoder import ResidualCNNEncoder, CNNEncoderStage
from network.conv_decoder import ResidualDecoder, ResidualDecoderStage, ResidualDecoderStage2, ResidualDecoderBlock
from network.conv_utils import CNNTransformerFusion
from network.swin import LightweightSwinV2PureEncoder, SwinV2Stage

from network.model import test_pyramid, test_separated, test_base_unn, test_sep_segmentor

# test_pyramid()
# print()
test_separated(base_channels=16)

# test_base_unn(16)

test_sep_segmentor(base_channels=16)
