"""Evaluate Common, Private and H-Score, at the source-calibrated threshold."""

import argparse
import csv
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
import torch
from osdg_ss.data import SegmentationDataset, colorize, fingerprint
from osdg_ss.inference import acceptance_score, classify
from osdg_ss.metrics import confusion_matrix, scores_from_confusion
from osdg_ss.runtime import (
    setup,
    loader,
    build,
    read_checkpoint,
    load_weights,
    sha256,
    write_json,
    log_to,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--calibration", required=True, type=Path)
    p.add_argument("--mode", choices=["pcrs", "msp"], default="pcrs")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit-images", type=int)
    p.add_argument("--save-predictions", type=int, default=0)
    p.add_argument(
        "--size-mismatch", choices=["error", "resize-image"], default="error"
    )
    args = p.parse_args()
    saved = read_checkpoint(args.checkpoint)
    cfg = saved["config"]
    device, _, world = setup(args.device, cfg["seed"])
    if world != 1:
        raise ValueError("Evaluation is single-process; no padding/duplicate images")
    log_to(args.output)
    checkpoint_hash = sha256(args.checkpoint)
    calibration = json.loads(args.calibration.read_text())
    if (
        calibration["checkpoint_sha256"] != checkpoint_hash
        or calibration["mode"] != args.mode
    ):
        raise ValueError("Calibration checkpoint or score mode mismatch")
    threshold = calibration["threshold"]
    model, pcl = build(cfg, device, imagenet=False)
    load_weights(model, pcl, saved)
    model.eval()
    dataset = SegmentationDataset(
        args.manifest,
        cfg,
        "evaluate",
        args.limit_images,
        size_mismatch=args.size_mismatch,
    )
    if len({x["dataset"] for x in dataset.records}) != 1:
        raise ValueError("Evaluate target domains separately")
    matrix = np.zeros((14, 14), dtype=np.int64)
    with torch.inference_mode():
        for index, (image, labels, names) in enumerate(loader(dataset, cfg)):
            output = model(image.to(device))
            scores = acceptance_score(
                output, pcl.prototypes, args.mode, size=labels.shape[-2:]
            )
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Nonfinite rejection scores")
            decision = (
                classify(output, scores, threshold, labels.shape[-2:]).cpu().numpy()
            )
            matrix += confusion_matrix(decision, labels.numpy())
            if index < args.save_predictions:
                prediction = decision[0].astype(np.uint8)
                folder = args.output / "predictions"
                folder.mkdir(exist_ok=True)
                name = f"{index:05d}_{names[0]}"
                Image.fromarray(prediction).save(folder / f"{name}_ids.png")
                colorize(prediction).save(folder / f"{name}_color.png")
                colorize(labels[0].numpy()).save(folder / f"{name}_gt.png")
            if (index + 1) % 50 == 0:
                logging.info("Evaluated %d/%d images", index + 1, len(dataset))
    row = dict(tau=threshold, **scores_from_confusion(matrix))
    logging.info(
        "Threshold %.6f Common=%.5f Private=%.5f H=%.5f Known→Unknown=%.5f%%",
        threshold,
        row["Common"],
        row["Private"],
        row["H"],
        row["KnownToUnknownRate"],
    )
    result = dict(
        size_mismatch=args.size_mismatch,
        source=cfg["source"],
        target=dataset.records[0]["dataset"],
        images=len(dataset),
        mode=args.mode,
        selected_threshold=threshold,
        checkpoint_sha256=checkpoint_hash,
        manifest_sha256=fingerprint(args.manifest),
        metrics=[row],
        confusion_matrices=[matrix.tolist()],
        protocol="Common is mean over all 13 known classes for BOTH sources; no Synthia terrain exclusion",
    )
    write_json(args.output / "metrics.json", result)
    with (args.output / "threshold_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["tau", "Common", "Private", "H", "KnownToUnknownRate"]
        )
        writer.writeheader()
        writer.writerow({key: row[key] for key in writer.fieldnames})


if __name__ == "__main__":
    main()
