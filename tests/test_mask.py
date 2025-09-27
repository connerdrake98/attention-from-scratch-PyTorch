import torch
from lotr_transformer.attention import create_mask

def test_mask_triangular():
    S = 4
    m = create_mask(S)
    # Above diagonal is -inf, diagonal and below are 0
    assert torch.isinf(m[0,1]) and m[0,0] == 0
    assert m[1,0] == 0 and m[1,1] == 0 and torch.isinf(m[1,2])
    assert m[2,0] == 0 and m[2,2] == 0 and torch.isinf(m[2,3])
    assert torch.all(m.diag() == 0)
