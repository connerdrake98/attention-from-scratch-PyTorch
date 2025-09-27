"""
Autoregressive generation / evaluation helper
"""

from typing import List
import torch

from .attention import create_mask
from .model import TransformerDecoder
from .vocab import Vocab
from .utils import device_of, load_ckpt
from .data import load_corpus_tokens, build_vocab

@torch.no_grad()
def generate(x: torch.Tensor, model: TransformerDecoder, pred_length: int, temperature: float = 0.8):
    """
    Generate "pred_length" tokens given starting token-id sequences in input
      - each step, build a causal mask for current length
      - forward
      - sample from softmax(logits/temperature)
      - append sampled id to input for next step
    """
    for _ in range(pred_length):
        mask = create_mask(x.shape[1], device=x.device)  # (S, S)
        logits = model(x, mask)                          # (B, S, C)
        next_ids = torch.multinomial(torch.softmax(logits[:, -1, :] / temperature, dim=-1), num_samples=1)
        x = torch.cat([x, next_ids], dim=1)
    return x

def evaluate(model: TransformerDecoder, start_tokens: List[str], vocab: Vocab, gen_len: int, temperature: float = 0.8):
    model.eval()
    starts = torch.tensor([[vocab.token_to_idx(s)] for s in start_tokens]).long().to(device_of(model))
    out = generate(starts, model, gen_len, temperature)
    for row in out:
        print(" ".join(vocab.idx_tensor_to_tokens(row)))
        print("=" * 80)
    model.train()

def sample_from_ckpt(ckpt_path, start_tokens: List[str], num_tokens: int, cfg):
    # Rebuild vocab from training file, decode indices to tokens for printing
    tokens = load_corpus_tokens(cfg)
    vocab = build_vocab(tokens, cfg.data.min_freq, cfg.data.unk_token)

    # Defaults for model config
    N = getattr(cfg.model, "N", 2)
    d_model = getattr(cfg.model, "d_model", 256)
    d_ff = getattr(cfg.model, "d_ff", 512)
    h = getattr(cfg.model, "h", 4)
    dropout = getattr(cfg.model, "dropout", 0.1)
    max_len = getattr(cfg.model, "max_len", 5000)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerDecoder(
        vocab_size=len(vocab),
        N=N,
        d_model=d_model,
        d_ff=d_ff,
        h=h,
        dropout=dropout,
        max_len=max_len,
    ).to(device)

    load_ckpt(model, ckpt_path)
    evaluate(model, start_tokens, vocab, num_tokens, cfg.inference.temperature)
