from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from fedbkdms.distill import kd_feature_loss, kd_logits_loss
from fedbkdms.models import build_model


class Server:
    def __init__(self, n_classes: int, device: torch.device):
        self.model = build_model("large", n_classes=n_classes).to(device)
        self.device = device

    def pretrain(self, x: torch.Tensor, y: torch.Tensor, epochs: int = 2, lr: float = 1e-3) -> None:
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        ce = nn.CrossEntropyLoss()
        x, y = x.to(self.device), y.to(self.device)
        for _ in range(epochs):
            logits = self.model(x)
            loss = ce(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    def distill_round(
        self,
        x_shared: torch.Tensor,
        y_shared: torch.Tensor,
        client_logits: list[torch.Tensor],
        client_feats: list[torch.Tensor],
        hard_indices: list[torch.Tensor],
        lr: float,
        alpha_ce: float,
        alpha_logit: float,
        alpha_feature: float,
        temperature: float,
    ) -> float:
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr)
        ce = nn.CrossEntropyLoss()

        x = x_shared.to(self.device)
        y = y_shared.to(self.device)
        s_logits, s_feat = self.model(x, return_feat=True)

        logits_target = torch.stack(client_logits, dim=0).mean(dim=0).to(self.device)

        selected_feats = []
        idx0 = hard_indices[0].to(self.device)
        for feat, idx in zip(client_feats, hard_indices):
            reduced = feat[idx].mean(dim=1, keepdim=True)
            reduced = F.adaptive_avg_pool1d(reduced, 64).squeeze(1)
            selected_feats.append(reduced)
        feat_target = torch.stack(selected_feats, dim=0).mean(dim=0).to(self.device)

        s_feat_selected = s_feat[idx0].mean(dim=1, keepdim=True)
        s_feat_selected = F.adaptive_avg_pool1d(s_feat_selected, 64).squeeze(1)

        loss = (
            alpha_ce * ce(s_logits, y)
            + alpha_logit * kd_logits_loss(s_logits, logits_target, temperature=temperature)
            + alpha_feature * kd_feature_loss(s_feat_selected, feat_target)
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return float(loss.item())
