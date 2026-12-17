"""Attention blocks for Sup-PATA (notebook cell 35).

`PerceiverResampler` / `PerceiverAttention` follow the Flamingo perceiver resampler
(as in lucidrains/flamingo-pytorch), used here on a flat set of support features:
`x` is (n_support, d) and the learned latents are (num_classes, d), one latent per
class. The optional mask (num_classes, n_support + num_classes) controls which support
features each class latent may attend to.
"""
import torch
import torch.nn.functional as F
from einops import rearrange
from einops_exts import rearrange_many
from torch import einsum, nn


def FeedForward(dim, mult=4):
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False)
    )


class PerceiverResampler(nn.Module):
    def __init__(self, *, dim, depth, dim_head=64, heads=8, num_latents=64, num_media_embeds=4, ff_mult=4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, dim))
        self.media_pos_emb = nn.Parameter(torch.randn(num_media_embeds, 1, dim))

        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                FeedForward(dim=dim, mult=ff_mult)
            ]))

        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask = None):
        latents = self.latents
        for attn, ff in self.layers:
            latents = attn(x, latents, mask) + latents
            latents = ff(latents) + latents


        latents = self.norm(latents)

        return latents

class PerceiverAttention(nn.Module):
    def __init__(self, *, dim, dim_head=64, heads=8):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm_media = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, latents, mask = None):
        x = self.norm_media(x) # (32, 128)
        latents = self.norm_latents(latents) # (5, 128)
        b, h = x.shape[0], self.heads

        q = self.to_q(latents) # (5, 64 * 8)

        # the paper differs from Perceiver in which they also concat the key / values derived from the latents to be attended to
        kv_input = torch.cat((x, latents), dim=-2) # (37, 128)

        k, v = self.to_kv(kv_input).chunk(2, dim=-1) # k, v = (37, 1024) -> k = v = (37, 512)

        q, k, v = rearrange_many((q, k, v), 'b (h d)-> h b d', h=h)
        # q = (5, 512) -> (8, 5, 64);
        # k = v = (8, 37, 64) -> (8, 37, 64)

        q = q * self.scale

        # attention
        sim = einsum('... i d, ... j d  -> ... i j', q, k) # (8, 5, 64) x (8, 37, 64) -> (8, 5, 37)
        if mask is not None:
            mask = mask.unsqueeze(dim = 0)
            sim = sim.masked_fill(mask == 0, float('-inf'))


        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1) # (32, 8, 1, 64, 80)

        out = einsum('... i j, ... j d -> ... i d', attn, v) # (8, 5, 37) x (8, 37, 64) -> (8, 5, 64)
        out = rearrange(out, 'h b d -> b (h d)') # (5, 512)
        out = self.to_out(out) # (5, 128)

        return out


class SelfAttentionLayer(nn.Module):
    def __init__(self, dim):
        super(SelfAttentionLayer, self).__init__()
        self.dim = dim

        # Linear transformations for Q, K, V from the same source
        self.key = nn.Linear(dim, dim)
        self.query = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        # Apply linear transformations
        keys = self.key(x)
        queries = self.query(x)
        values = self.value(x)

        # Scaled dot-product attention
        scores = torch.matmul(queries, keys.transpose(-2, -1)) / torch.sqrt(torch.tensor(self.dim, dtype=torch.float32))

        # Apply mask (if provided)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        # Apply softmax
        attention_weights = F.softmax(scores, dim=-1)

        # Multiply weights with values
        output = torch.matmul(attention_weights, values)

        return output, attention_weights

