"""Two modality adapters and a sample-local router for RCMT PPMI."""
import torch
from torch import nn


class MultiAgentFusion(nn.Module):
    """Return two weighted vectors, retaining RCMT's 100-D fusion interface."""

    def __init__(self, width=50, bottleneck=25):
        super().__init__()
        self.width = width
        self.adapters = nn.ModuleList([
            nn.Sequential(nn.Linear(width, bottleneck), nn.GELU(), nn.Linear(bottleneck, width))
            for _ in range(2)
        ])
        self.router = nn.Sequential(nn.Linear(2 * width + 2, 25), nn.GELU(), nn.Linear(25, 2))

    def evidence(self, a, b, available=None):
        if a.ndim != 2 or a.shape != b.shape or a.shape[1] != self.width:
            raise ValueError('Expected equally shaped [batch,width] features')
        mask = torch.ones((len(a), 2), dtype=torch.bool, device=a.device) if available is None else available
        if mask.shape != (len(a), 2) or mask.dtype != torch.bool or mask.device != a.device:
            raise ValueError('Availability must be a boolean [batch,2] tensor on feature device')
        if not mask.any(dim=1).all():
            raise ValueError('Both modalities absent: prediction refused')
        # where also protects masked inputs containing NaN, unlike multiplication.
        a = torch.where(mask[:, :1], a, torch.zeros_like(a))
        b = torch.where(mask[:, 1:], b, torch.zeros_like(b))
        za = torch.where(mask[:, :1], a + self.adapters[0](a), torch.zeros_like(a))
        zb = torch.where(mask[:, 1:], b + self.adapters[1](b), torch.zeros_like(b))
        logits = self.router(torch.cat((za, zb, mask.to(a.dtype)), dim=1))
        weights = logits.masked_fill(~mask, float('-inf')).softmax(dim=1)
        return za, zb, weights, mask

    def forward(self, a, b, layer_num=1, available=None):
        # layer_num is a compatibility argument. There is one coordination step.
        za, zb, weights, _ = self.evidence(a, b, available)
        return weights[:, :1] * za, weights[:, 1:] * zb

    @staticmethod
    def balance_loss(weights, available):
        complete = available.all(dim=1)
        if not complete.any():
            return weights.sum() * 0
        mean = weights[complete].mean(dim=0)
        return (mean * (2 * mean).clamp_min(torch.finfo(mean.dtype).tiny).log()).sum()

    def head_input(self, a, b, available=None):
        za, zb, weights, mask = self.evidence(a, b, available)
        a = torch.where(mask[:, :1], a, torch.zeros_like(a))
        b = torch.where(mask[:, 1:], b, torch.zeros_like(b))
        merged = torch.cat((a, b, weights[:, :1] * za, weights[:, 1:] * zb), dim=1)
        return merged, weights, self.balance_loss(weights, mask)
