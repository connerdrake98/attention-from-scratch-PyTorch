"""
Data pipeline:
- Read text
- Normalize to unicode
- Tokenization with spaCy tokenizer (fallback is blank char)
- Dataset that yields input and target sequences (shifted by 1 token)
"""

from pathlib import Path
from typing import List, Tuple, Any

import torch
from torch.utils.data import Dataset, DataLoader
import unidecode

try:
    import spacy as spacy_mod  # type: ignore
except Exception as e:
    spacy_mod = None

from .vocab import Vocab

def _load_spacy(model_name: str):
    """
    Try loading the requested spaCy model; fallback to blank English if unavailable
    """
    if spacy_mod is None:
        return None
    try:
        return spacy_mod.load(model_name)
    except Exception:
        return spacy_mod.blank("en")

def tokenize_file(path: Path, spacy_model) -> List[str]:
    text = unidecode.unidecode(Path(path).read_text(encoding="utf-8"))
    if spacy_model is None:
        # whitespace split fallback (naive, could update later)
        return text.split()
    return [tok.text for tok in spacy_model.tokenizer(text)]

def load_corpus_tokens(cfg) -> List[str]:
    spacy_model = _load_spacy(cfg.tokenization.spacy_model)
    file_path = Path(cfg.data.out_dir) / cfg.data.filename
    if not file_path.exists():
        raise FileNotFoundError(
            f"{file_path} not found. Run scripts.download_data or place your text under data/raw/text_files/."
        )
    tokens = tokenize_file(file_path, spacy_model)
    print(f"The file is {len(tokens)} tokens long")
    return tokens

def build_vocab(tokens: List[str], min_freq: int, unk_token: str) -> Vocab:
    vocab = Vocab(tokens, [unk_token], min_freq=min_freq, default_token=unk_token)
    print(f"Vocabulary contains {len(vocab)} unique tokens.")
    return vocab

class LOTRDataset(Dataset):
    """
    Returns (input_seq, target_seq); target is input shifted by 1 token
    """
    def __init__(self, token_sequence: List[str], vocab: Vocab, chunk_length: int):
        self.token_ids = [vocab.token_to_idx(tok) for tok in token_sequence]
        self.chunk_length = chunk_length

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        input_seq = torch.tensor(self.token_ids[i : i + self.chunk_length]).long()
        target_seq = torch.tensor(self.token_ids[i + 1 : i + self.chunk_length + 1]).long()
        return input_seq, target_seq

    def __len__(self):
        return len(self.token_ids) - self.chunk_length

def dataloader_from_tokens(dataset: LOTRDataset, batch_size: int, num_workers: int = 0) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
