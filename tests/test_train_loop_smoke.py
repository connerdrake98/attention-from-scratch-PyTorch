import torch
from torch.utils.data import DataLoader, TensorDataset

from lotr_transformer.model import TransformerDecoder
from lotr_transformer.vocab import Vocab
from lotr_transformer.train_loop import train


class DummyVocab(Vocab):
    def __init__(self):
        super().__init__(tokens=["a", "b", "c"], special_tokens=["<UNK>"], min_freq=0)


def make_tiny_dataloader(batch_size=2, seq_len=4):
    # Create two sequences with values in [0, vocab_size)
    xs = torch.tensor([[0,1,2,0], [1,2,0,1]], dtype=torch.long)
    ys = torch.tensor([[1,2,0,1], [2,0,1,2]], dtype=torch.long)
    ds = TensorDataset(xs, ys)
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def test_train_loop_runs_and_calls_evaluate(monkeypatch):
    vocab = DummyVocab()
    model = TransformerDecoder(vocab_size=len(vocab), N=1, d_model=16, d_ff=32, h=2)

    dataloader = make_tiny_dataloader()

    called = {"count": 0}

    def fake_evaluate(model_arg, eval_tokens, vocab_arg, gen_len):
        # check model_arg is a model and vocab_arg is our vocab
        assert hasattr(model_arg, "forward")
        assert vocab_arg is vocab
        called["count"] += 1

    monkeypatch.setattr("lotr_transformer.train_loop.evaluate", fake_evaluate)

    losses = train(
        model=model,
        dataloader=dataloader,
        n_optimization_steps=2,
        eval_interval=1,
        lr=1e-3,
        label_smoothing=0.0,
        eval_tokens=["a", "b"],
        gen_len=2,
        vocab=vocab,
    )

    assert isinstance(losses, list)
    # evaluate should have been called at least once (steps 0 and maybe 1)
    assert called["count"] >= 1