from __future__ import annotations

import torch
from torch import nn

from fedbkdms.models import build_model


class Client:
    def __init__(self, model_kind: str, n_classes: int, device: torch.device):
        self.model = build_model(model_kind, n_classes=n_classes).to(device)
        self.device = device

    def local_train(self, x: torch.Tensor, y: torch.Tensor, epochs: int = 1, lr: float = 1e-3) -> None:
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        ce = nn.CrossEntropyLoss()

        x = x.to(self.device)
        y = y.to(self.device)
        for _ in range(epochs):
            logits = self.model(x)
            loss = ce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    @torch.no_grad()
    def infer_shared(self, x_shared: torch.Tensor):
        self.model.eval()
        x_shared = x_shared.to(self.device)
        logits, feat = self.model(x_shared, return_feat=True)
        return logits.detach().cpu(), feat.detach().cpu()
