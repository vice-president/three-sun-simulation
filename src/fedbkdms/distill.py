from __future__ import annotations

import torch
import torch.nn.functional as F


def kd_logits_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    p = F.log_softmax(student_logits / temperature, dim=1)
    q = F.softmax(teacher_logits / temperature, dim=1)
    return F.kl_div(p, q, reduction="batchmean") * (temperature**2)


def kd_feature_loss(student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(student_feat)
    t = torch.sigmoid(teacher_feat)
    return F.mse_loss(s, t)


def select_hard_sample_indices(logits: torch.Tensor, labels: torch.Tensor, ratio: float = 0.2) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    hard_scores = 1.0 - probs.gather(1, labels.view(-1, 1)).squeeze(1)
    k = max(1, int(len(labels) * ratio))
    return torch.topk(hard_scores, k=k).indices
