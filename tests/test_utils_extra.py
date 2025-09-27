import tempfile
from pathlib import Path
import torch
import numpy as np

from lotr_transformer.utils import seed_everything, save_ckpt, load_ckpt, device_of
from lotr_transformer.model import TransformerDecoder


def test_seed_everything_reproducible():
    seed = 12345
    seed_everything(seed)
    r1 = torch.randn(3)
    n1 = np.random.rand()

    seed_everything(seed)
    r2 = torch.randn(3)
    n2 = np.random.rand()

    assert torch.allclose(r1, r2)
    assert n1 == n2


def test_save_and_load_ckpt_roundtrip(tmp_path: Path):
    # tiny model
    model = TransformerDecoder(vocab_size=10, N=1, d_model=8, d_ff=16, h=2)
    orig_params = {k: v.clone() for k, v in model.state_dict().items()}

    ckpt = tmp_path / "test.ckpt"
    save_ckpt(model, ckpt)

    # mutate model params
    for p in model.parameters():
        with torch.no_grad():
            p.add_(torch.randn_like(p))

    # load back and assert equality with original
    load_ckpt(model, ckpt)
    for k, v in model.state_dict().items():
        assert torch.allclose(v, orig_params[k])


def test_device_of_reflects_parameter_device():
    model = TransformerDecoder(vocab_size=5, N=1, d_model=8, d_ff=16, h=2)
    # default CPU
    dev = device_of(model)
    assert str(dev).startswith("cpu")