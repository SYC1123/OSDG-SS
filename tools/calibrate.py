"""Choose a source-only threshold at a prescribed known-pixel acceptance rate."""

import argparse
from pathlib import Path
import sys
import logging
import time
import shlex
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osdg_ss.config import load_config
import numpy as np
import torch
from osdg_ss.data import SegmentationDataset, read_manifest, fingerprint
from osdg_ss.inference import acceptance_score
from osdg_ss.runtime import (
    setup,
    log_to,
    loader,
    build,
    read_checkpoint,
    load_weights,
    sha256,
    write_json,
)


class CheckedCalibration(SegmentationDataset):
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except OSError as error:
            return {"index": index, "record": self.records[index], "error": str(error)}


def single_item(batch):
    return batch[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--mode", choices=["pcrs", "msp"], default="pcrs")
    p.add_argument("--acceptance", type=float, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit-images", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument(
        "--legacy-config",
        help="Explicit config for legacy model/prototype initialization",
    )
    args = p.parse_args()
    if args.workers < 0:
        p.error("workers must be nonnegative")
    saved = read_checkpoint(args.checkpoint)
    legacy = saved.get("format_version") != 1
    if legacy and not args.legacy_config:
        raise ValueError("Legacy calibration requires --legacy-config")
    cfg = load_config(args.legacy_config) if legacy else saved["config"]
    if legacy:
        command = shlex.split(saved.get("command", ""))
        if "--wt_layer" not in command:
            raise ValueError("Legacy checkpoint has no verifiable wt_layer")
        position = command.index("--wt_layer")
        if list(map(int, command[position + 1 : position + 8])) != cfg["wt_layer"]:
            raise ValueError("Legacy wt_layer mismatch")
    device, rank, world = setup(args.device, cfg["seed"])
    args.acceptance = (
        cfg["known_acceptance"] if args.acceptance is None else args.acceptance
    )
    if not 0 < args.acceptance < 1:
        p.error("acceptance must lie in (0,1)")
    if world != 1:
        raise ValueError("Calibration is deterministic single-process inference")
    log_to(args.output.parent)
    records = read_manifest(args.manifest)
    if not legacy and {r["image"] for r in records} & set(
        saved["source_train_image_ids"]
    ):
        raise ValueError("Calibration images overlap checkpoint training images")
    if not legacy and fingerprint(args.manifest) != saved["source_calibration_sha256"]:
        raise ValueError("Use the source calibration manifest declared during training")
    model, pcl = build(cfg, device, imagenet=False)
    load_weights(model, pcl, saved, legacy=legacy)
    model.eval()
    dataset = CheckedCalibration(args.manifest, cfg, "calibrate", args.limit_images)
    rng = np.random.default_rng(cfg["seed"])
    samples = []
    known_pixels = 0
    excluded = []
    completed = 0
    started = last_report = time.monotonic()
    logging.info(
        "Calibration started: %d images, workers=%d, device=%s",
        len(dataset),
        args.workers,
        device,
    )
    data = DataLoader(
        dataset,
        batch_size=1,
        num_workers=args.workers,
        collate_fn=single_item,
        pin_memory=True,
    )

    with torch.inference_mode():
        for index, item in enumerate(data):
            if isinstance(item, dict):
                excluded.append(item)
                logging.warning("Excluded unreadable calibration pair: %s", item)
                write_json(args.output.parent / "calibration_excluded.json", excluded)
                continue
            image, labels, _ = item
            image, labels = image[None], labels[None]

            output = model(image.to(device))
            score = (
                acceptance_score(
                    output, pcl.prototypes, args.mode, size=labels.shape[-2:]
                )
                .cpu()
                .numpy()
            )
            values = score[(labels.numpy() >= 0) & (labels.numpy() < 13)]
            known_pixels += len(values)
            cap = cfg["calibration_pixels_per_image"]
            if len(values) > cap:
                values = values[rng.choice(len(values), cap, replace=False)]
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite calibration scores")
            samples.append(values)
            completed += 1
            now = time.monotonic()
            if completed == 1 or now - last_report >= 15 or index + 1 == len(dataset):
                elapsed = now - started
                rate = (index + 1) / max(elapsed, 1e-6)
                logging.info(
                    "Calibration %d/%d (%.1f%%), usable=%d excluded=%d, %.2f images/s, elapsed=%.0fs ETA=%.0fs",
                    index + 1,
                    len(dataset),
                    100 * (index + 1) / len(dataset),
                    completed,
                    len(excluded),
                    rate,
                    elapsed,
                    (len(dataset) - index - 1) / max(rate, 1e-6),
                )
                last_report = now
    if not samples:
        raise ValueError("No readable calibration images")
    logging.info("Computing quantile from %d usable images", completed)
    values = np.concatenate(samples)
    if not len(values):
        raise ValueError("No known pixels in source calibration set")
    threshold = float(np.quantile(values, 1 - args.acceptance))
    write_json(
        args.output,
        dict(
            threshold=threshold,
            legacy_initialization=legacy,
            historical_source_split_verified=not legacy,
            mode=args.mode,
            source=cfg["source"],
            target_known_acceptance=args.acceptance,
            sampled_known_acceptance=float((values >= threshold).mean()),
            quantile=1 - args.acceptance,
            known_pixels=known_pixels,
            sampled_pixels=len(values),
            images=completed,
            requested_images=len(dataset),
            excluded=excluded,
            checkpoint_sha256=sha256(args.checkpoint),
            manifest_sha256=fingerprint(args.manifest),
            note="Final model; same pixel score/interpolation as inference; white-masked source known pixels only; no target tuning",
        ),
    )
    logging.info(
        "Calibration complete: threshold=%.8f known acceptance=%.5f excluded=%d",
        threshold,
        (values >= threshold).mean(),
        len(excluded),
    )
    print(
        f"{args.mode}: threshold={threshold:.8f}, sampled known acceptance={(values>=threshold).mean():.5f}"
    )


if __name__ == "__main__":
    main()
