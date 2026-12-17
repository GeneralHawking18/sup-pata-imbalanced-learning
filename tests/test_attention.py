import torch

from sup_pata.models.attention import PerceiverAttention, PerceiverResampler
from sup_pata.models.pata import CrossAttention


def test_perceiver_resampler_shape():
    d, n_support, n_classes = 32, 12, 5
    resampler = PerceiverResampler(dim=d, depth=1, num_latents=n_classes)
    x = torch.randn(n_support, d)
    mask = torch.ones(n_classes, n_support + n_classes)
    out = resampler(x, mask=mask)
    assert out.shape == (n_classes, d)
    assert torch.isfinite(out).all()


def test_perceiver_attention_respects_mask():
    torch.manual_seed(0)
    d, n_support, n_latents = 16, 6, 3
    attn = PerceiverAttention(dim=d, dim_head=8, heads=2)
    x = torch.randn(n_support, d)
    latents = torch.randn(n_latents, d)

    # latent 0 may only see support samples 0 and 1 (plus all latents)
    mask = torch.ones(n_latents, n_support + n_latents)
    mask[0, 2:n_support] = 0
    out = attn(x, latents, mask)

    x_changed = x.clone()
    x_changed[2:] = torch.randn(n_support - 2, d) * 10
    out_changed = attn(x_changed, latents, mask)

    # LayerNorm is per row, so masked-out rows cannot leak into latent 0
    assert torch.allclose(out[0], out_changed[0], atol=1e-5)
    assert not torch.allclose(out[1], out_changed[1], atol=1e-3)


def test_cross_attention_shapes():
    d, n_way, n_shot, n_query = 16, 4, 3, 5
    attn = CrossAttention(feature_dim=d)
    z_sp = torch.randn(n_way * n_shot, d)
    sp_labels = torch.arange(n_way).repeat_interleave(n_shot)
    z_query = torch.randn(n_way * n_query, d)
    logits = attn(z_query, z_sp, sp_labels)
    assert logits.shape == (n_way * n_query, n_way)
    assert (logits <= 0).all()  # negative distances
