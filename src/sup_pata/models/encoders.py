"""Image encoders (notebook cells 28 and 29) plus a small factory used by train.py.

Port notes:
- torchvision dropped the `pretrained=True` argument; it is `weights="DEFAULT"` here
  (same ImageNet weights), and `pretrained=False` gives random init.
- `transformers` is imported lazily so it stays an optional dependency.
- Every encoder exposes `feature_dim`, which the heads use. `ConvNeXtV2Encoder` only had
  `feature_dims` in the notebook; `feature_dim` (last stage width) was added.
"""
import timm
import torch
from torch import nn
from torchvision import models

from .resnet_cifar import resnet32


class ConvNeXtEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super(ConvNeXtEncoder, self).__init__()
        # Use the ConvNeXt-Tiny model as an example
        self.convnext = models.convnext_tiny(weights="DEFAULT" if pretrained else None)
        # print(self.convnext)
        self.feature_dim = self.convnext.classifier[2].in_features
        self.convnext.classifier = nn.Flatten(start_dim = 1)  # Remove the final classification layer

    def forward(self, x):
        x = self.convnext(x)
        return x


class ConvNeXtV2Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        # Initialize ConvNeXt V2 Nano model with pretrained weights
        self.convnext = timm.create_model(
            'convnextv2_pico.fcmae',
            pretrained=pretrained,
            features_only=True,
        )

        self.feature_dims = self.convnext.feature_info.channels()  # List of feature map dimensions
        self.feature_dim = self.feature_dims[-1]
        self.GAP = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        features = self.convnext(x)[-1]
        features = self.GAP(features).reshape(features.shape[0], -1)

        return features

class CLIPEncoder(nn.Module):
    def __init__(self, model_name='vit_base_patch32_clip_224.laion2b_ft_in12k_in1k', pretrained=True):
        super().__init__()
        # Initialize the ViT model with pretrained weights and no classifier
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.feature_dim = self.model.num_features

    def forward(self, x):
        # Forward pass to get the features
        features = self.model.forward_features(x)
        # Get the final embedding before the classification head
        embedding = self.model.forward_head(features, pre_logits=True)
        return embedding




class CLIPImageEncoder(nn.Module):
    def __init__(self, model_name='openai/clip-vit-base-patch32'):
        super().__init__()
        from transformers import CLIPModel  # optional dependency: uv sync --extra hf

        # Load CLIP vision model
        self.vision_model = CLIPModel.from_pretrained(model_name).vision_model
        self.feature_dim = self.vision_model.post_layernorm.normalized_shape[0]

        for param in self.vision_model.parameters():
            param.requires_grad = False
        # for param in self.vision_model.encoder.parameters():
            # param.requires_grad = True

    def forward(self, image_tensors):
        # Pass image tensors through the vision model to get embeddings
        vision_outputs = self.vision_model(pixel_values=image_tensors)
        # Extract the image features (embeddings) from the outputs
        image_embeddings = vision_outputs[1]  # vision_outputs[1] is the pooled output, i.e., the embeddings
        return image_embeddings


# Encoder network: ResNet-18 (the thesis backbone for the Motorbike experiments)
class ResNetEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super(ResNetEncoder, self).__init__()
        self.resnet = models.resnet18(weights="DEFAULT" if pretrained else None)
        self.feature_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()  # Remove the final classification layer
        """self.expander = MLP(
            input_dim = self.feature_dim,
            hidden_dim = self.feature_dim * 2,
            output_dim = self.feature_dim * 4,
        )"""

    def forward(self, x):
        x = self.resnet(x)
        # x = self.expander(x)
        return x


def build_encoder(name, pretrained=True, weights=None, freeze=False, use_norm=True):
    """Create an encoder by name.

    `weights` is an optional path to a state dict. In the notebook's last run the CIFAR
    encoder was `resnet32(use_norm=True)` loaded from a private Kaggle model
    (`resnet32/pytorch/ldam_drw_agc`, an LDAM-DRW checkpoint) and then frozen.
    """
    if name == "resnet32":
        encoder = resnet32(use_norm=use_norm)
    elif name == "resnet18":
        encoder = ResNetEncoder(pretrained=pretrained)
    elif name == "convnext_tiny":
        encoder = ConvNeXtEncoder(pretrained=pretrained)
    elif name == "convnextv2_pico":
        encoder = ConvNeXtV2Encoder(pretrained=pretrained)
    elif name == "clip_timm":
        encoder = CLIPEncoder(pretrained=pretrained)
    elif name == "clip_hf":
        encoder = CLIPImageEncoder()
    else:
        raise ValueError(f"unknown encoder {name!r}")

    if weights:
        state_dict = torch.load(weights, map_location="cpu")
        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        # checkpoints saved from DataParallel carry a `module.` prefix (see notebook cell 44)
        state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
        encoder.load_state_dict(state_dict)
    encoder.train()

    if freeze:
        for param in encoder.parameters():
            param.requires_grad = False
    return encoder
