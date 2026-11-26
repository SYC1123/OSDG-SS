"""Generate portable dataset manifests and explicit source train/calibration splits."""

import argparse
import json
import random
from pathlib import Path
import sys
import time
from datetime import datetime
import shutil
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osdg_ss.data import discover, source_split_folder


def pair_dimensions(record):
    # Only read headers; a small thread pool overlaps network/disk latency.
    with Image.open(record["image"]) as image, Image.open(record["mask"]) as mask:
        return image.size, mask.size


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        required=True,
        choices=["gtav", "synthia", "cityscapes", "bdd100k", "mapillary"],
    )
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--encoding", choices=["rgb", "train_ids", "label_ids", "synthia", "mapillary"]
    )
    p.add_argument("--calibration-fraction", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=304)
    p.add_argument(
        "--limit", type=int, help="Limit source or target image pairs; omit for the full dataset"
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Replace existing manifests after validating the new split",
    )
    args = p.parse_args()
    started = time.monotonic()
    print(f"[{args.dataset}] Scanning image/label pairs in {args.root} ...", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)

    def write_outputs(outputs):
        existing = [
            args.output / name for name in outputs if (args.output / name).exists()
        ]
        if existing and not args.force:
            raise FileExistsError(f"Refusing to overwrite splits: {existing}")
        if existing:
            backup = (
                args.output
                / "backups"
                / f"{args.dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}"
            )
            backup.mkdir(parents=True)
            for path in existing:
                shutil.copy2(path, backup / path.name)
            print(f"Backed up previous manifests to {backup}", flush=True)
        for name, records in outputs.items():
            write(name, records)

    def write(name, records):
        dest = args.output / name
        if dest.exists() and not args.force:
            raise FileExistsError(f"Refusing to overwrite split: {dest}")
        # Source and target data stay outside the release; paths are generated
        # locally from the caller-provided root, never embedded in public config.
        temporary = dest.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(records, indent=2) + "\n")
        temporary.replace(dest)
        if isinstance(records, list):
            print(f"{dest}: {len(records)} images", flush=True)
        else:
            print(f"{dest}: metadata", flush=True)

    if args.dataset in ["gtav", "synthia"]:
        if not 0 < args.calibration_fraction < 1:
            p.error("calibration fraction must lie in (0,1)")
        native_val = False
        try:
            source_split_folder(args.root, args.dataset, "val")
            native_val = True
        except FileNotFoundError:
            pass
        pairs = discover(args.root, args.dataset, "train", args.encoding)
        print(
            f"[{args.dataset}] Found {len(pairs)} pairs; checking image/label dimensions (first run only) ...",
            flush=True,
        )
        # Some repackaged GTAV archives contain image/mask size mismatches.
        # Exclude them explicitly instead of replacing a failed sample on the fly.
        valid = []
        excluded = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            for index, (record, sizes) in enumerate(
                zip(pairs, executor.map(pair_dimensions, pairs)), 1
            ):
                image_size, mask_size = sizes
                if image_size == mask_size:
                    valid.append(record)
                else:
                    excluded.append(
                        dict(**record, image_size=image_size, mask_size=mask_size)
                    )
                if index == 1 or index % 250 == 0 or index == len(pairs):
                    elapsed = time.monotonic() - started
                    print(
                        f"[{args.dataset}] Checked {index}/{len(pairs)} pairs; "
                        f"excluded={len(excluded)}, elapsed={elapsed:.0f}s",
                        flush=True,
                    )
        pairs = valid
        if args.limit:
            pairs = pairs[: args.limit]
        if len(pairs) < 2:
            raise ValueError("Need at least two source images")
        if native_val:
            calibration = discover(args.root, args.dataset, "val", args.encoding)
            calibration_valid = []
            print(
                f"[{args.dataset}] Using native validation: checking {len(calibration)} pairs ...",
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=8) as executor:
                for index, (record, sizes) in enumerate(
                    zip(calibration, executor.map(pair_dimensions, calibration)), 1
                ):
                    image_size, mask_size = sizes
                    if image_size == mask_size:
                        calibration_valid.append(record)
                    else:
                        excluded.append(
                            dict(**record, image_size=image_size, mask_size=mask_size)
                        )
                    if index == 1 or index % 250 == 0 or index == len(calibration):
                        print(
                            f"[{args.dataset}] Validation checked {index}/{len(calibration)}",
                            flush=True,
                        )
            if args.limit:
                calibration_valid = calibration_valid[: max(1, args.limit // 20)]
            train_records = pairs
            calibration_records = calibration_valid
            protocol = dict(
                protocol="official_source_validation",
                train_split="train",
                calibration_split=source_split_folder(
                    args.root, args.dataset, "val"
                ).name,
                images=len(train_records),
                calibration_images=len(calibration_records),
                excluded_size_mismatches=excluded,
                note="Uses the dataset-provided source train and validation splits; no training images are withheld.",
            )
        else:
            random.Random(args.seed).shuffle(pairs)
            n = max(
                1, min(len(pairs) - 1, round(len(pairs) * args.calibration_fraction))
            )
            calibration_records, train_records = pairs[:n], pairs[n:]
            protocol = dict(
                protocol="deterministic_train_holdout",
                seed=args.seed,
                calibration_fraction=args.calibration_fraction,
                images=len(pairs),
                excluded_size_mismatches=excluded,
                note="Fallback for source archives without an official validation split.",
            )
        if not train_records or not calibration_records:
            raise ValueError(
                "Source training and calibration splits must both contain valid pairs"
            )
        if {r["image"] for r in train_records} & {
            r["image"] for r in calibration_records
        }:
            raise ValueError("Source training/calibration overlap")
        write_outputs(
            {
                f"{args.dataset}_calibration.json": calibration_records,
                f"{args.dataset}_train.json": train_records,
                f"{args.dataset}_split_protocol.json": protocol,
            }
        )
    else:
        records = discover(args.root, args.dataset, "val", args.encoding)
        if args.limit:
            records = records[: args.limit]
        write_outputs({f"{args.dataset}_val.json": records})


if __name__ == "__main__":
    main()
