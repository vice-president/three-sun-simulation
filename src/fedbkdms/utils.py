from __future__ import annotations

import os
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_device(name: str) -> torch.device:
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def estimate_tensor_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
