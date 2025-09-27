import torch
import torch.nn.functional as F

from lotr_transformer.attention import attention

def test_attention_matches_torch():
    q = torch.randn(12, 200, 64)
    k = torch.randn(12, 200, 64)
    v = torch.randn(12, 200, 64)
    out1 = attention(q, k, v, None)
    out2 = F.scaled_dot_product_attention(q, k, v, attn_mask=None)
    assert torch.allclose(out1, out2, rtol=1e-5, atol=1e-6)
