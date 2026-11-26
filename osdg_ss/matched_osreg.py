"""Cosine-distance boundary sampling and outlier synthesis."""

import torch
from torch.nn import functional as F

from .osreg import OutlierSynthesis


class MatchedOutlierSynthesis(OutlierSynthesis):
    @torch.no_grad()
    def select_seeds(self, vectors, classes):
        distances = []
        for vector, cls in zip(vectors, classes):
            history = list(self.queues[cls])
            if len(history) < self.cfg["knn_k"]:
                distances.append(1.0)
            else:
                reference = F.normalize(torch.stack(history).to(vector), dim=1)
                scores = 1 - F.normalize(vector, dim=0)[None] @ reference.t()
                distances.append(
                    scores.topk(self.cfg["knn_k"], dim=1).values.mean().item()
                )
        indices = list(range(len(vectors)))
        if len(indices) > 10:
            indices.sort(key=lambda index: distances[index], reverse=True)
            indices = indices[:10]
        return indices

    def forward(self, features, labels, prototypes):
        vectors, classes = [], []
        for feature, label in zip(features, labels):
            for cls in label.unique().tolist():
                if not 0 <= cls < 13:
                    continue
                mask = (label == cls).float()
                if mask.sum() >= self.cfg["min_mask_pixels"]:
                    vectors.append(
                        (feature * mask[None]).sum((1, 2)) / (mask.sum() + 1e-8)
                    )
                    classes.append(cls)
        indices = self.select_seeds(vectors, classes)
        self.enqueue(vectors, classes)
        normalized = F.normalize(prototypes.detach(), dim=1)
        retained = []
        for index in indices:
            seed = vectors[index]
            proposals = (
                seed[None].expand(self.cfg["candidates_per_seed"], -1)
                + torch.randn(
                    self.cfg["candidates_per_seed"], len(seed), device=seed.device
                )
                * self.cfg["noise_std"]
            )
            for proposal in proposals:
                maximum = (F.normalize(proposal, dim=0)[None] @ normalized.t()).max()
                if maximum.item() < self.cfg["reject_threshold"]:
                    retained.append(proposal)
        loss = features.sum() * 0
        if retained:
            loss = sum(
                -torch.log(
                    1
                    - torch.sigmoid(
                        (F.normalize(vector, dim=0)[None] @ normalized.t()).max()
                        * self.cfg["osreg_scale"]
                    )
                    + 1e-8
                )
                for vector in retained
            ) / len(retained)
        self.last_stats = dict(
            mask_features=len(vectors),
            seeds=len(indices),
            candidates=len(indices) * self.cfg["candidates_per_seed"],
            retained=len(retained),
            queued=sum(map(len, self.queues.values())),
        )
        return loss
