#!/usr/bin/env python
"""
CLI entry point wrapping training and sampling.

This file maps 1:1 with the Colab sections:
- Dataset loading and tokenization (spaCy, Unidecode)
- Vocab construction with <UNK> and min frequency
- LOTRDataset yielding (input_seq, target_seq) with target shifted by 1
- Decoder-only Transformer: ScaledEmbedding, PositionalEncoding, masked Multi-Head Attention,
  DecoderLayer stacking, final Linear projection
- Training with label smoothing
- Evaluation by autoregressive generation with a causal mask
"""
import typer
from pathlib import Path
import yaml

from lotr_transformer.config import Config
from lotr_transformer.data import load_corpus_tokens, build_vocab, LOTRDataset, dataloader_from_tokens
from lotr_transformer.model import TransformerDecoder
from lotr_transformer.train_loop import train as train_model
from lotr_transformer.generate import evaluate, sample_from_ckpt
from lotr_transformer.utils import seed_everything, save_ckpt

app = typer.Typer(add_completion=False)

@app.command()
def train(config: Path = typer.Option(..., exists=True, readable=True)):
    cfg = Config.from_dict(yaml.safe_load(Path(config).read_text()))
    seed_everything(cfg.training.seed)

    tokens = load_corpus_tokens(cfg)
    vocab = build_vocab(tokens, cfg.data.min_freq, cfg.data.unk_token)

    ds = LOTRDataset(tokens, vocab, cfg.training.chunk_length)
    dl = dataloader_from_tokens(ds, cfg.training.batch_size, cfg.training.num_workers)

    model = TransformerDecoder(
        vocab_size=len(vocab),
        N=cfg.model.N, d_model=cfg.model.d_model, d_ff=cfg.model.d_ff,
        h=cfg.model.h, dropout=cfg.model.dropout, max_len=cfg.model.max_len
    )

    losses = train_model(
        model=model,
        dataloader=dl,
        n_optimization_steps=cfg.training.n_steps,
        eval_interval=cfg.training.eval_interval,
        lr=cfg.training.lr,
        label_smoothing=cfg.training.label_smoothing,
        eval_tokens=cfg.inference.eval_start_tokens,
        gen_len=cfg.inference.gen_tokens,
        vocab=vocab,
    )

    Path(cfg.io.ckpt_dir).mkdir(parents=True, exist_ok=True)
    save_ckpt(model, Path(cfg.io.last_ckpt))
    print(f"Saved checkpoint to {cfg.io.last_ckpt}")
    print(f"Final loss: {losses[-1]:.4f}")

@app.command()
def sample(
    ckpt: Path = typer.Option(..., exists=True, readable=True),
    start_tokens: str = typer.Option("The Where fight Gandalf"),
    num_tokens: int = typer.Option(128),
    config: Path = typer.Option("configs/default.yaml", exists=True, readable=True),
):
    cfg = Config.from_dict(yaml.safe_load(Path(config).read_text()))
    sample_from_ckpt(ckpt, start_tokens.split(), num_tokens, cfg)

if __name__ == "__main__":
    app()
