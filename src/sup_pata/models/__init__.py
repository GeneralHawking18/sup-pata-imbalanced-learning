from .attention import FeedForward, PerceiverAttention, PerceiverResampler, SelfAttentionLayer
from .encoders import (
    CLIPEncoder,
    CLIPImageEncoder,
    ConvNeXtEncoder,
    ConvNeXtV2Encoder,
    ResNetEncoder,
    build_encoder,
)
from .layers import MLP
from .pata import PATA, CrossAttention
from .protonet import PrototypicalNetworks
from .resnet_cifar import resnet32
from .typical import TypicalModel

# Sup-PATA is the notebook's PrototypicalNetworks class
SupPATA = PrototypicalNetworks
