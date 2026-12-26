"""Frozen single-modality predictions as extra inputs to the P2 router."""

import math

import torch
from torch import nn

from multi_agent import MultiAgentFusion


def routing_evidence(branch_logits, available):
    """Build RNA/MRI confidence, entropy and Jensen-Shannon divergence."""
    if (
        branch_logits.ndim != 3
        or branch_logits.shape[:2] != available.shape
        or branch_logits.shape[2] < 2
        or branch_logits.device != available.device
    ):
        raise ValueError("Expected branch logits [batch,2,classes] on the mask device")
    logits = branch_logits.detach()
    logits = torch.where(available.unsqueeze(-1), logits, 0)
    log_prob = logits.log_softmax(dim=-1)
    prob = log_prob.exp()
    confidence = prob.amax(dim=-1).masked_fill(~available, 0)
    log_classes = math.log(prob.shape[-1])
    entropy = -(prob * log_prob).sum(dim=-1) / log_classes
    entropy = entropy.masked_fill(~available, 0)
    log_average = torch.logaddexp(log_prob[:, 0], log_prob[:, 1]) - math.log(2)
    divergence = (prob * (log_prob - log_average[:, None])).sum(dim=(1, 2))
    divergence = (divergence / (2 * math.log(2))).masked_fill(~available.all(dim=1), 0)
    return torch.cat((confidence, entropy, divergence[:, None]), dim=1)


class EvidenceFusion(MultiAgentFusion):
    """Retain P2 routing and add a zero-initialized evidence contribution."""

    def __init__(self, width=50, bottleneck=25):
        super().__init__(width, bottleneck)
        self.evidence_projection = self._new_evidence_projection()

    def _new_evidence_projection(self):
        first_layer = self.router[0]
        # The constructor's discarded random weights must not change the
        # sequence used to initialize the rest of a paired experiment.
        with torch.random.fork_rng(devices=[]):
            projection = nn.Linear(5, first_layer.out_features, bias=False, device="cpu")
        projection.to(first_layer.weight)
        nn.init.zeros_(projection.weight)
        return projection

    @classmethod
    def from_base(cls, base):
        width = base.width
        bottleneck = base.adapters[0][0].out_features
        with torch.random.fork_rng(devices=[]):
            model = cls(width, bottleneck)
        model.to(base.router[0].weight)
        expected = set(base.state_dict()) | {"evidence_projection.weight"}
        if expected != set(model.state_dict()):
            raise ValueError("Expected an unmodified P2 fusion module")
        model.load_state_dict({**model.state_dict(), **base.state_dict()}, strict=True)
        return model.train(base.training)

    def evidence(self, a, b, available=None, branch_logits=None):
        if branch_logits is None:
            raise ValueError("EvidenceFusion requires frozen single-modality logits")
        if a.ndim != 2 or a.shape != b.shape or a.shape[1] != self.width:
            raise ValueError("Expected equally shaped [batch,width] features")
        mask = available
        if mask is None:
            mask = torch.ones((len(a), 2), dtype=torch.bool, device=a.device)
        if mask.shape != (len(a), 2) or mask.dtype != torch.bool or mask.device != a.device:
            raise ValueError("Availability must be a boolean [batch,2] tensor on feature device")
        if not mask.any(dim=1).all():
            raise ValueError("Both modalities absent: prediction refused")

        a = torch.where(mask[:, :1], a, 0)
        b = torch.where(mask[:, 1:], b, 0)
        za = torch.where(mask[:, :1], a + self.adapters[0](a), 0)
        zb = torch.where(mask[:, 1:], b + self.adapters[1](b), 0)
        features = torch.cat((za, zb, mask.to(a.dtype)), dim=1)
        extra = routing_evidence(branch_logits, mask).to(a.dtype)
        hidden = self.router[0](features) + self.evidence_projection(extra)
        logits = self.router[2](self.router[1](hidden))
        weights = logits.masked_fill(~mask, float("-inf")).softmax(dim=1)
        return za, zb, weights, mask

    def forward(self, a, b, layer_num=1, available=None, branch_logits=None):
        za, zb, weights, _ = self.evidence(a, b, available, branch_logits)
        return weights[:, :1] * za, weights[:, 1:] * zb

    def head_input(self, a, b, available=None, branch_logits=None):
        za, zb, weights, mask = self.evidence(a, b, available, branch_logits)
        a = torch.where(mask[:, :1], a, 0)
        b = torch.where(mask[:, 1:], b, 0)
        merged = torch.cat((a, b, weights[:, :1] * za, weights[:, 1:] * zb), dim=1)
        return merged, weights, self.balance_loss(weights, mask)
