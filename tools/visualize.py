"""Inspect source-private white masking and the actual transformed training input."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from osdg_ss.config import load_config
from osdg_ss.data import (
    SegmentationDataset,
    PRIVATE_IDS,
    open_labels,
    colorize,
    MEAN,
    STD,
)
from osdg_ss.masking import hide_private_regions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--samples", type=int, default=4)
    args = p.parse_args()
    cfg = load_config(args.config)
    dataset = SegmentationDataset(args.manifest, cfg, "train")
    args.output.mkdir(parents=True, exist_ok=True)
    for index in range(min(args.samples, len(dataset))):
        image, raw, _ = dataset._raw(index)
        hidden, labels, _ = hide_private_regions(image, raw, PRIVATE_IDS)
        image.save(args.output / f"{index:03d}_original.png")
        hidden.save(args.output / f"{index:03d}_masked.png")
        colorize(open_labels(labels, True)).save(
            args.output / f"{index:03d}_supervision.png"
        )
        tensor, target, _ = dataset[index]
        pixels = (
            ((tensor.numpy().transpose(1, 2, 0) * np.array(STD) + np.array(MEAN)) * 255)
            .clip(0, 255)
            .round()
            .astype(np.uint8)
        )
        Image.fromarray(pixels).save(args.output / f"{index:03d}_train_input.png")
        colorize(target.numpy()).save(args.output / f"{index:03d}_train_labels.png")


if __name__ == "__main__":
    main()
