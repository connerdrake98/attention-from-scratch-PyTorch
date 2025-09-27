from pathlib import Path
import yaml
import torch

from lotr_transformer.config import Config
from lotr_transformer.model import TransformerDecoder
from lotr_transformer.data import load_corpus_tokens, build_vocab
from lotr_transformer.generate import sample_from_ckpt
from lotr_transformer.utils import save_ckpt

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CFG = ROOT / "configs" / "smoke.yaml"
CKPT_PATH = ROOT / "outputs" / "det_test.ckpt"


def deterministic_forward(self, x, mask):
    # x: (B, S)
    B, S = x.shape
    vocab_size = self.head.out_features
    # Construct logits that favor token id == (pos % vocab_size) at each position
    logits = torch.full((B, S, vocab_size), -1000.0, device=x.device)
    for pos in range(S):
        favored = pos % vocab_size
        logits[:, pos, favored] = 1000.0
    return logits


def test_sample_deterministic(monkeypatch, capsys):
    cfg = Config.from_dict(yaml.safe_load(SMOKE_CFG.read_text()))

    # Patch forward to deterministic implementation
    monkeypatch.setattr(TransformerDecoder, "forward", deterministic_forward)

    # Recreate a trivial checkpoint with matching shapes to cfg and vocab (overwrite any stale file)
    tokens = load_corpus_tokens(cfg)
    vocab = build_vocab(tokens, cfg.data.min_freq, cfg.data.unk_token)
    vocab_size = len(vocab)
    model = TransformerDecoder(
        vocab_size=vocab_size,
        N=cfg.model.N, d_model=cfg.model.d_model, d_ff=cfg.model.d_ff,
        h=cfg.model.h, dropout=cfg.model.dropout, max_len=cfg.model.max_len,
    )
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_ckpt(model, CKPT_PATH)

    # Run generation (should be deterministic)
    gen_len = 6
    sample_from_ckpt(CKPT_PATH, ["The"], gen_len, cfg)
    out = capsys.readouterr().out

    # Rebuild vocab to construct expected token sequence
    tokens = load_corpus_tokens(cfg)
    vocab = build_vocab(tokens, cfg.data.min_freq, cfg.data.unk_token)

    # Expected: starting token (The) followed by token ids 0..gen_len-1
    start_tok = vocab.idx_to_token(vocab.token_to_idx("The"))
    appended = [vocab.idx_to_token(i % len(vocab)) for i in range(gen_len)]
    expected_line = " ".join([start_tok] + appended)

    # The generation prints the sequence then a separator line — assert exact content present
    assert expected_line in out