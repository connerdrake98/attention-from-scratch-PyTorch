import torch
from lotr_transformer.data import LOTRDataset
from lotr_transformer.vocab import Vocab

def test_dataset_shift():
    tokens = "A B C D E".split()
    vocab = Vocab(tokens, ['<UNK>'], min_freq=1, default_token='<UNK>')
    ds = LOTRDataset(tokens, vocab, chunk_length=3)
    x, y = ds[0]
    assert x.tolist() == [vocab.token_to_idx(t) for t in ["A","B","C"]]
    assert y.tolist() == [vocab.token_to_idx(t) for t in ["B","C","D"]]
