"""
Util helpers: seeding, device, checkpoint IO
"""

import os
import random
from pathlib import Path
import torch
import numpy as np

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def device_of(module: torch.nn.Module) -> torch.device:
    return next(module.parameters()).device

def save_ckpt(model: torch.nn.Module, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)

def load_ckpt(model: torch.nn.Module, path: Path):
    state = torch.load(path, map_location=device_of(model))
    model.load_state_dict(state)
