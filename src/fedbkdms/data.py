from __future__ import annotations

from dataclasses import dataclass
import pathlib
import numpy as np
import torch


@dataclass
class SplitData:
    x_shared: torch.Tensor
    y_shared: torch.Tensor
    client_sets: list[tuple[torch.Tensor, torch.Tensor]]


def _to_tensor(x: np.ndarray, y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim == 2:
        x = x[:, None, :]
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


def load_npz_or_synthetic(npz_path: str, n_clients: int, n_classes: int, seq_len: int, n_samples: int = 3000) -> SplitData:
    p = pathlib.Path(npz_path)
    if p.exists():
        data = np.load(p)
        # Flexible keys for public copies of CWRU cleaned datasets
        x_key = "X" if "X" in data else ("x" if "x" in data else list(data.keys())[0])
        y_key = "y" if "y" in data else ("Y" if "Y" in data else list(data.keys())[1])
        x = data[x_key]
        y = data[y_key].reshape(-1)

        if x.shape[-1] != seq_len:
            # simple resize by crop/pad
            fixed = np.zeros((x.shape[0], seq_len), dtype=np.float32)
            m = min(seq_len, x.shape[-1])
            fixed[:, :m] = x[:, :m]
            x = fixed

        y = y.astype(np.int64) % n_classes
    else:
        x = np.random.randn(n_samples, seq_len).astype(np.float32)
        y = np.random.randint(0, n_classes, size=(n_samples,), dtype=np.int64)

    x_t, y_t = _to_tensor(x, y)

    n = len(y_t)
    shared_n = max(128, n // 8)
    x_shared, y_shared = x_t[:shared_n], y_t[:shared_n]
    x_rest, y_rest = x_t[shared_n:], y_t[shared_n:]

    client_sets = []
    per = len(y_rest) // n_clients
    for i in range(n_clients):
        s = i * per
        e = (i + 1) * per if i < n_clients - 1 else len(y_rest)
        client_sets.append((x_rest[s:e], y_rest[s:e]))

    return SplitData(x_shared=x_shared, y_shared=y_shared, client_sets=client_sets)
