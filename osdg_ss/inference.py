"""PCRS keeps class prediction and known acceptance separate."""

import torch
from torch.nn import functional as F


def acceptance_score(output, prototypes, mode="pcrs", size=None):
    logits = output["logits"]
    size = size or logits.shape[-2:]
    if mode == "msp":
        logits = F.interpolate(logits, size, mode="bilinear", align_corners=False)
        return logits.softmax(1).max(1).values
    if mode != "pcrs":
        raise ValueError(mode)
    proto = F.normalize(prototypes, dim=1)[:, :, None, None]
    score = (
        F.conv2d(F.normalize(output["features"], dim=1), proto)
        .max(1, keepdim=True)
        .values
    )
    return F.interpolate(score, size, mode="bilinear", align_corners=False)[:, 0]


def classify(output, score, threshold, size=None):
    logits = output["logits"]
    if size is not None:
        logits = F.interpolate(logits, size, mode="bilinear", align_corners=False)
    return logits.argmax(1).masked_fill(score < threshold, 13)
