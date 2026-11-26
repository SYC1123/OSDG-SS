"""Evaluate Common, Private and H-Score, with fixed calibration or a full sweep."""

import argparse
import csv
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
    p.add_argument("--calibration", help="JSON from tools/calibrate.py")
    p.add_argument(
        "--threshold",
        type=float,
        help="Explicit diagnostic threshold; prefer source calibration for reporting",
    )
    p.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        help="Optional diagnostic operating-curve thresholds",
    )
    p.add_argument("--mode", choices=["pcrs", "msp"], default="pcrs")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit-images", type=int)
    p.add_argument("--save-predictions", type=int, default=0)
    p.add_argument(
        "--size-mismatch", choices=["error", "resize-image"], default="error"
    )
    p.add_argument("--legacy-config")
    args = p.parse_args()
    if not any([args.calibration, args.threshold is not None, args.thresholds]):
        p.error("Provide calibration or explicit thresholds")
    saved = read_checkpoint(args.checkpoint)
    legacy = saved.get("format_version") != 1
    from osdg_ss.config import load_config
    if legacy and not args.legacy_config:
        raise ValueError("Legacy evaluation requires --legacy-config")
    cfg = load_config(args.legacy_config) if legacy else saved["config"]
    device, _, world = setup(args.device, cfg["seed"])
    if world != 1:
        raise ValueError("Evaluation is single-process; no padding/duplicate images")
    log_to(args.output)
    checkpoint_hash = sha256(args.checkpoint)
    threshold = args.threshold
    if args.calibration:
        import json

        calibration = json.loads(Path(args.calibration).read_text())
        if (
            calibration["checkpoint_sha256"] != checkpoint_hash
            or calibration["mode"] != args.mode
        ):
            raise ValueError("Calibration checkpoint or score mode mismatch")
        threshold = calibration["threshold"]
    taus = sorted(
        set((args.thresholds or []) + ([threshold] if threshold is not None else []))
    )
    model, pcl = build(cfg, device, imagenet=False)
    load_weights(model, pcl, saved, legacy=legacy)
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
    matrices = [np.zeros((14, 14), dtype=np.int64) for _ in taus]
    closed = np.zeros((14, 14), dtype=np.int64)
    with torch.inference_mode():
        for index, (image, labels, names) in enumerate(loader(dataset, cfg)):
            output = model(image.to(device))
            scores = acceptance_score(
                output, pcl.prototypes, args.mode, size=labels.shape[-2:]
            )
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Nonfinite rejection scores")
            pred = output["logits"].argmax(1)
            closed += confusion_matrix(pred.cpu().numpy(), labels.numpy())
            for tau, matrix in zip(taus, matrices):
                decision = classify(output, scores, tau, labels.shape[-2:])
                matrix += confusion_matrix(decision.cpu().numpy(), labels.numpy())
            if index < args.save_predictions:
                tau = threshold if threshold is not None else taus[0]
                decision = (
                    classify(output, scores, tau, labels.shape[-2:])[0]
                    .cpu()
                    .numpy()
                    .astype(np.uint8)
                )
                folder = args.output / "predictions"
                folder.mkdir(exist_ok=True)
                name = f"{index:05d}_{names[0]}"
                Image.fromarray(decision).save(folder / f"{name}_ids.png")
                colorize(decision).save(folder / f"{name}_color.png")
                colorize(labels[0].numpy()).save(folder / f"{name}_gt.png")
            if (index + 1) % 50 == 0:
                logging.info("Evaluated %d/%d images", index + 1, len(dataset))
    rows = [
        dict(tau=tau, **scores_from_confusion(matrix))
        for tau, matrix in zip(taus, matrices)
    ]
    for row in rows:
        logging.info("Threshold %.6f Common=%.5f Private=%.5f H=%.5f Known→Unknown=%.5f%%", row["tau"], row["Common"], row["Private"], row["H"], row["KnownToUnknownRate"])
    result = dict(
        size_mismatch=args.size_mismatch,
        source=cfg["source"],
        target=dataset.records[0]["dataset"],
        images=len(dataset),
        mode=args.mode,
        selected_threshold=threshold,
        checkpoint_sha256=checkpoint_hash,
        manifest_sha256=fingerprint(args.manifest),
        metrics=rows,
        no_rejection=scores_from_confusion(closed),
        confusion_matrices=[m.tolist() for m in matrices],
        protocol="Common is mean over all 13 known classes for BOTH sources; no Synthia terrain exclusion",
    )
    write_json(args.output / "metrics.json", result)
    with (args.output / "threshold_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["tau", "Common", "Private", "H", "KnownToUnknownRate"])
        writer.writeheader()
        writer.writerows({k: r[k] for k in writer.fieldnames} for r in rows)
    if len(taus) > 1:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for key in ["Common", "Private", "H"]:
            axes[0].plot(taus, [r[key] for r in rows], marker="o", label=key)
        if threshold is not None:
            axes[0].axvline(threshold, color="grey", ls="--")
        axes[0].set(xlabel="Rejection threshold", ylabel="Score (%)")
        axes[0].legend()
        axes[1].plot(
            [r["Common"] for r in rows], [r["Private"] for r in rows], marker="o"
        )
        axes[1].set(xlabel="Common mIoU (%)", ylabel="Private IoU (%)")
        for ax in axes:
            ax.grid(alpha=0.2)
        for ext in ["png", "pdf"]:
            fig.savefig(args.output / f"operating_curves.{ext}", dpi=180)
        plt.close(fig)
    print([{k: r[k] for k in ["tau", "Common", "Private", "H", "KnownToUnknownRate"]} for r in rows])


if __name__ == "__main__":
    main()
