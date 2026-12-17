"""PATA: ProtoNet with ATtention and Aligner.

Read this first: the notebook does not contain a working PATA model. Its only trace
is cell 34, a `CrossAttention` fragment that cannot run (no `super().__init__()`, and
it uses names that are never defined: `sp_features`, `label`, `z_proto`,
`self.encoder`). The code below completes that fragment following Algorithm
"In-task Attention for Few-shot Classification" in the thesis (Chapter 3), keeping the
fragment's layer names and its `/ sqrt(d)` scaling. It is a reconstruction, not the
code that produced the thesis PATA numbers.

Per episode, with z_q the query features and z_sp^(k) the support features of class k:

    Q      = W_Q z_q + b_Q
    K^(k)  = W_K z_sp^(k),   V^(k) = W_V z_sp^(k)
    A^(k)  = softmax(Q K^(k)^T)                 # (n_query, n_shot)
    p^(k)  = A^(k) V^(k) / sqrt(d)              # one prototype per query and class
    logits = -|| Q - p^(k) ||_2                 # (n_query, n_way)

Everything else (VICReg, linear aligner, label smoothing, optimizer, evaluation) is
inherited unchanged from `PrototypicalNetworks`. Evaluation uses the aligner head,
which is what the notebook's validation step does for every model. The thesis
describes PATA inference with a small support set instead; that path is not
implemented here.
"""
import torch
from torch import nn

from .protonet import PrototypicalNetworks


class CrossAttention(nn.Module):
    def __init__(self, feature_dim = 512):
        super().__init__()
        self.feature_dim = feature_dim
        self.query_projection = nn.Linear(feature_dim, feature_dim)
        self.key_projection = nn.Linear(feature_dim, feature_dim)
        self.value_projection = nn.Linear(feature_dim, feature_dim)

    def forward(self, z_query, z_sp, sp_labels):
        z_query_projected = self.query_projection(z_query)  # Q: (n_query, d)
        d_k = torch.tensor(self.feature_dim, dtype=torch.float32)

        z_proto = []
        # episode labels are 0..n_way-1, so torch.unique keeps the column order of the logits
        for label in torch.unique(sp_labels):
            z_sp_label = z_sp[sp_labels == label]  # (n_shot, d)
            z_sp_projected = self.key_projection(z_sp_label)  # K^(k)
            similarities = torch.matmul(z_query_projected, z_sp_projected.T)  # (n_query, n_shot)

            # Calculate attention weights using softmax
            attn_weights = torch.softmax(similarities, dim=1)

            # Calculate weighted average of support features
            z_proto_label = torch.matmul(attn_weights, self.value_projection(z_sp_label)) / torch.sqrt(d_k)  # (n_query, d)
            z_proto.append(z_proto_label)

        z_proto = torch.stack(z_proto, dim=1)  # (n_query, n_way, d)
        scores = torch.cdist(z_query_projected.unsqueeze(dim=1), z_proto).squeeze(dim=1)  # (n_query, n_way)
        return -scores


class PATA(PrototypicalNetworks):
    def __init__(self, encoder, *args, **kwargs):
        if kwargs.get("eval_head", "aligner") != "aligner":
            raise ValueError("PATA needs a support set to produce prototype logits; only eval_head='aligner' is supported")
        super().__init__(encoder, *args, **kwargs)
        # The Perceiver resampler and the learned class prototypes belong to Sup-PATA.
        del self.perceiver_resampler
        del self.latent_sp_features
        self.cross_attention = CrossAttention(feature_dim = self.encoder.feature_dim)

    def forward(self, query_imgs, sp_imgs = None, sp_labels = None, sp_imgs_dash=None, query_imgs_dash=None, cls_ids = None, align=False):
        z_query = self.encoder(query_imgs)

        if sp_imgs is not None and sp_labels is not None:
            z_sp = self.encoder(sp_imgs)
            logits = self.cross_attention(z_query, z_sp, sp_labels)
        else:
            # no support set: only the aligner head can classify (see module docstring)
            z_sp = None
            logits = None

        if query_imgs_dash is not None and sp_imgs_dash is not None:
            z_query_dash, z_sp_dash = self.forward_vicreg(sp_imgs_dash, query_imgs_dash)
            return logits, z_query, z_query_dash, z_sp, z_sp_dash
        else:
            if align:
                return logits, z_query, z_sp
            else:
                return logits, z_query
