"""Mask pooling, class feature queues, sparse seeds and virtual outliers.

Mining is nondifferentiable; the chosen
current-batch seeds and Gaussian candidates retain their feature gradient.
"""

from collections import deque
import torch
from torch import nn
from torch.nn import functional as F


def mask_pool(features, labels, min_pixels=10):
    vectors, classes = [], []
    for feature, label in zip(features, labels):
        for cls in label.unique().tolist():
            if not 0 <= cls < 13:
                continue
            mask = label == cls
            if mask.sum() >= min_pixels:
                vectors.append(feature[:, mask].mean(1))
                classes.append(cls)
    return vectors, classes


class OutlierSynthesis(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.queues = {c: deque(maxlen=cfg["queue_size"]) for c in range(13)}
        self.last_stats = {}

    @torch.no_grad()
    def select_seeds(self, vectors, classes):
        """Rank current mask features within each class against PRIOR history.

        Current features are inserted only after mining: no query is its own
        reference. The score is mean distance to the k NEAREST queue features.
        """
        selected = []
        k = self.cfg["knn_k"]
        for cls in sorted(set(classes)):
            if len(self.queues[cls]) < k:
                continue
            indices = [i for i, c in enumerate(classes) if c == cls]
            query = torch.stack([vectors[i].detach() for i in indices])
            history = torch.stack(list(self.queues[cls])).to(query)
            # Euclidean feature distance, Eq. 3. No Gaussian
            # shape assumption is imposed on class queues.
            distances = torch.cdist(query, history)
            scores = distances.topk(k, dim=1, largest=False).values.mean(1)
            take = min(len(indices), self.cfg["boundary_samples"])
            selected.extend(
                indices[i] for i in scores.topk(take, largest=True).indices.tolist()
            )
        return selected

    @torch.no_grad()
    def enqueue(self, vectors, classes):
        for vector, cls in zip(vectors, classes):
            self.queues[cls].append(vector.detach().cpu().clone())

    def forward(self, features, labels, prototypes):
        vectors, classes = mask_pool(features, labels, self.cfg["min_mask_pixels"])
        indices = self.select_seeds(vectors, classes)
        candidates = []
        for index in indices:
            seed = vectors[index]
            candidates.append(
                seed[None]
                + self.cfg["noise_std"]
                * torch.randn(
                    self.cfg["candidates_per_seed"],
                    len(seed),
                    device=seed.device,
                    dtype=seed.dtype,
                )
            )
        retained = 0
        retained_score_mean = None
        loss = features.sum() * 0
        if candidates:
            proposals = torch.cat(candidates)
            scores = (
                F.normalize(proposals, dim=1)
                @ F.normalize(prototypes.detach(), dim=1).t()
            )
            maximum = scores.max(1).values
            keep = maximum.detach() < self.cfg["reject_threshold"]
            retained = int(keep.sum())
            if retained:
                # softplus(a) == -log(1-sigmoid(a)), without cancellation.
                loss = F.softplus(self.cfg["osreg_scale"] * maximum[keep]).mean()
                if self.cfg.get("log_outlier_scores", False):
                    retained_score_mean = maximum[keep].detach().mean().item()
        # Keep all ranks' queued references identical under torchrun.
        if torch.distributed.is_initialized():
            local = [(v.detach().cpu(), c) for v, c in zip(vectors, classes)]
            gathered = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(gathered, local)
            for pairs in gathered:
                self.enqueue([v for v, _ in pairs], [c for _, c in pairs])
        else:
            self.enqueue(vectors, classes)
        self.last_stats = dict(
            mask_features=len(vectors),
            seeds=len(indices),
            candidates=len(indices) * self.cfg["candidates_per_seed"],
            retained=retained,
            queued=sum(map(len, self.queues.values())),
        )
        if retained_score_mean is not None:
            self.last_stats["retained_score_mean"] = retained_score_mean
        return loss

    def queue_state(self):
        return {
            c: torch.stack(list(q)) if q else torch.empty(0, 1024)
            for c, q in self.queues.items()
        }

    def restore_queue(self, state):
        self.queues = {
            c: deque(
                (v.cpu().clone() for v in state.get(c, [])),
                maxlen=self.cfg["queue_size"],
            )
            for c in range(13)
        }
