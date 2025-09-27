import os
from pathlib import Path
import pytest
import yaml

from lotr_transformer.generate import sample_from_ckpt
from lotr_transformer.config import Config
from lotr_transformer.train_loop import train as train_model
from lotr_transformer.data import load_corpus_tokens, build_vocab, LOTRDataset, dataloader_from_tokens
from lotr_transformer.model import TransformerDecoder
from lotr_transformer.utils import save_ckpt

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CFG = ROOT / "configs" / "smoke.yaml"
CKPT_PATH = ROOT / "outputs" / "last.ckpt"


def ensure_ckpt(cfg_path: Path, ckpt_path: Path):
    """Ensure a checkpoint exists; if not, do a tiny one-step training and save a checkpoint."""
    if ckpt_path.exists():
        return
    cfg = Config.from_dict(yaml.safe_load(cfg_path.read_text()))
    tokens = load_corpus_tokens(cfg)
    vocab = build_vocab(tokens, cfg.data.min_freq, cfg.data.unk_token)
    ds = LOTRDataset(tokens, vocab, cfg.training.chunk_length)
    dl = dataloader_from_tokens(ds, cfg.training.batch_size, cfg.training.num_workers)

    model = TransformerDecoder(
        vocab_size=len(vocab),
        N=cfg.model.N, d_model=cfg.model.d_model, d_ff=cfg.model.d_ff,
        h=cfg.model.h, dropout=cfg.model.dropout, max_len=cfg.model.max_len
    )

    # Run one optimization step to create weights
    _losses = train_model(
        model=model,
        dataloader=dl,
        n_optimization_steps=1,
        eval_interval=1,
        lr=cfg.training.lr,
        label_smoothing=cfg.training.label_smoothing,
        eval_tokens=cfg.inference.eval_start_tokens,
        gen_len=cfg.inference.gen_tokens,
        vocab=vocab,
    )

    Path(cfg.io.ckpt_dir).mkdir(parents=True, exist_ok=True)
    save_ckpt(model, ckpt_path)


@pytest.mark.timeout(30)
def test_sample_from_ckpt_e2e():
    cfg = Config.from_dict(yaml.safe_load(SMOKE_CFG.read_text()))
    ensure_ckpt(SMOKE_CFG, CKPT_PATH)
    # This should print but not raise
    sample_from_ckpt(CKPT_PATH, cfg.inference.eval_start_tokens, cfg.inference.gen_tokens, cfg)