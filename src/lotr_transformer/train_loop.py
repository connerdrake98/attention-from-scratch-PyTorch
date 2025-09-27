"""
Training loop w/label smoothing, evaluates along the way
- CrossEntropyLoss(label_smoothing=0.1)
- view outputs to (B*S, C) and targets to (B*S,)
- periodic evaluate() with generate()
"""

from pathlib import Path
from typing import List

import torch
from torch import nn, optim
from typing import Any
try:
    from tqdm import trange as trange_fn
except Exception:
    trange_fn = lambda *args, **kwargs: range(*args)

from .attention import create_mask
from .generate import evaluate
from .model import TransformerDecoder
from .vocab import Vocab
from .utils import device_of

def train(
    model: TransformerDecoder,
    dataloader,
    n_optimization_steps: int,
    eval_interval: int,
    lr: float,
    label_smoothing: float,
    eval_tokens: List[str],
    gen_len: int,
    vocab: Vocab,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    model.train()
    losses = []
    steps = 0

    pbar = trange_fn(n_optimization_steps, desc="train", leave=True)
    data_iter = iter(dataloader)

    while steps <= n_optimization_steps:
        try:
            input_seqs, target_seqs = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            input_seqs, target_seqs = next(data_iter)

        input_seqs = input_seqs.to(device)
        target_seqs = target_seqs.to(device)

        mask = create_mask(input_seqs.shape[1], device)
        logits = model(input_seqs, mask)      # (B, S, C)
        loss = loss_fn(logits.view(-1, logits.size(-1)), target_seqs.view(-1))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        losses.append(loss.item())

        if steps % eval_interval == 0:
            print(f"\nAFTER STEP {steps}: loss={loss.item():.4f}")
            evaluate(model, eval_tokens, vocab, gen_len)

        steps += 1
        if steps > n_optimization_steps:
            break
        pbar.update(1)

    return losses
