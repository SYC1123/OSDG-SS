"""Open-set segmentation metrics for the public protocol."""

from __future__ import annotations

import numpy as np


def confusion_matrix(pred, target, num_known=13, ignore=255):
    pred = np.asarray(pred).astype(np.int64)
    target = np.asarray(target).astype(np.int64)
    valid = target != ignore
    size = num_known + 1
    if pred.shape != target.shape:
        raise ValueError("Prediction and target shapes differ")
    if np.any((target[valid] < 0) | (target[valid] >= size)):
        raise ValueError("Target contains labels outside known+unknown range")
    if np.any((pred[valid] < 0) | (pred[valid] >= size)):
        raise ValueError("prediction contains labels outside known+unknown range")
    return np.bincount(
        size * target[valid] + pred[valid], minlength=size * size
    ).reshape(size, size)


def scores_from_confusion(matrix, num_known=13):
    matrix = np.asarray(matrix, dtype=np.float64)
    diagonal = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - diagonal
    iou = np.divide(diagonal, union, out=np.zeros_like(diagonal), where=union > 0)
    common = float(iou[:num_known].mean())
    private = float(iou[num_known])
    h = 2 * common * private / (common + private) if common + private else 0.0
    return {
        "KnownToUnknownRate": float(100 * matrix[:num_known, num_known].sum() / max(1, matrix[:num_known].sum())),
        "Common": 100 * common,
        "Private": 100 * private,
        "H": 100 * h,
        "class_iou": (100 * iou).tolist(),
    }
