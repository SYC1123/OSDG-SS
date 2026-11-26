"""Source-private masking used before feature extraction.

The training protocol hides each private region with a white bounding rectangle
and removes the same rectangle from the supervision. This prevents the encoder
from receiving private-class appearance while keeping the public segmentation
objective unchanged elsewhere.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from .constants import IGNORE_LABEL


def private_rectangles(mask: np.ndarray, private_ids: set[int], min_area: int = 1):
    """Return connected-component bounding boxes for private labels.

    Boxes are ``(left, top, right, bottom)`` with an exclusive right/bottom.
    Components are computed per private semantic class using SciPy.
    """
    from scipy import ndimage

    boxes = []
    # Separate classes before connected components so touching private objects of
    # different semantic categories do not become one oversized rectangle.
    for class_id in sorted(private_ids):
        components, _ = ndimage.label(mask == class_id)
        sizes = np.bincount(components.ravel())
        for index, slices in enumerate(ndimage.find_objects(components), 1):
            if slices is not None and sizes[index] >= min_area:
                ys, xs = slices
                boxes.append((xs.start, ys.start, xs.stop, ys.stop))
    return boxes


def hide_private_regions(
    image: Image.Image, mask: np.ndarray, private_ids: set[int], min_area: int = 1
):
    """White-mask private rectangles and ignore their supervision."""
    if mask.ndim != 2:
        raise ValueError("mask must be a single-channel array")
    out_image = image.copy().convert("RGB")
    out_mask = mask.copy()
    draw = ImageDraw.Draw(out_image)
    boxes = private_rectangles(mask, private_ids, min_area=min_area)
    for left, top, right, bottom in boxes:
        draw.rectangle((left, top, right - 1, bottom - 1), fill=(255, 255, 255))
        out_mask[top:bottom, left:right] = IGNORE_LABEL
    return out_image, out_mask, boxes
