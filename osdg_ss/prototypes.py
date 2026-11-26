"""Pixel-wise single-prototype contrastive learning, paper Eqs. (1)–(2)."""

import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist


class PrototypeLearning(nn.Module):
    def __init__(self, classes=13, dimensions=1024, momentum=0.9, temperature=0.1):
        super().__init__()
        if not 0 <= momentum < 1 or temperature <= 0:
            raise ValueError("Invalid prototype momentum or temperature")
        self.momentum, self.temperature = momentum, temperature
        self.matched = False
        self.register_buffer("prototypes", torch.zeros(classes, dimensions))
        self.register_buffer("counts", torch.zeros(classes, dtype=torch.long))
        self.register_buffer("frozen", torch.tensor(False))

    @torch.no_grad()
    def update(self, features, labels):
        if self.frozen:
            return
        classes, dim = self.prototypes.shape
        if self.matched:
            for cls in labels[labels != 255].unique().tolist():
                selected = labels == cls
                self.prototypes[cls] = (1 - self.momentum) * features.detach()[
                    selected
                ].mean(0) + self.prototypes[cls] * self.momentum
                self.counts[cls] += selected.sum()
            return
        sums = features.new_zeros(classes, dim)
        counts = features.new_zeros(classes)
        valid = (labels >= 0) & (labels < classes)
        sums.index_add_(0, labels[valid], features.detach()[valid])
        counts.index_add_(
            0, labels[valid], torch.ones_like(labels[valid], dtype=features.dtype)
        )
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
            dist.all_reduce(counts)
        present = counts > 0
        self.prototypes[present] = (
            self.momentum * self.prototypes[present]
            + (1 - self.momentum) * sums[present] / counts[present, None]
        )
        self.counts += counts.long()

    def forward(self, features, labels):
        if features.ndim != 4 or labels.shape != (
            features.shape[0],
            *features.shape[-2:],
        ):
            raise ValueError("Expected features [B,D,H,W] and aligned labels [B,H,W]")
        if features.shape[1] != self.prototypes.shape[1]:
            raise ValueError("Feature dimension differs from prototype dimension")
        flat = features.permute(0, 2, 3, 1).reshape(-1, features.shape[1])
        labels = labels.reshape(-1)
        self.update(flat, labels)
        valid = (labels >= 0) & (labels < len(self.prototypes))
        if not valid.any():
            return flat.sum() * 0
        feat = F.normalize(flat[valid], dim=1)
        target = labels[valid]
        p = self.prototypes.detach()
        # CE on cosine logits is the stable log-softmax form of Eq. (2).
        # All known prototypes occur in the denominator, including classes not
        # present in the batch. Zero prototypes are safely normalized to zero.
        logits = feat @ F.normalize(p, dim=1).t()
        return F.cross_entropy(logits / self.temperature, target)

    def freeze(self):
        self.frozen.fill_(True)

    def unfreeze(self):
        self.frozen.fill_(False)
