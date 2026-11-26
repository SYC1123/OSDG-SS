"""One entry point: prepare datasets, train, calibrate and evaluate."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["gtav", "synthia"], default="gtav")
    parser.add_argument("--config", type=Path, help="Override the experiment preset")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "datasets_root",
        help="Parent containing GTAV, synthia, cityscapes, bdd-100k and mapillary; may also be a symlink",
    )
    parser.add_argument(
        "--gpu", default="1", help="Physical GPU number for this single-GPU pipeline"
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check paths and show commands without running them",
    )
    args = parser.parse_args()
    folders = {
        "gtav": "GTAV",
        "synthia": "synthia",
        "cityscapes": "cityscapes",
        "bdd100k": "bdd-100k",
        "mapillary": "mapillary",
    }
    datasets = [args.source, "cityscapes", "bdd100k", "mapillary"]
    base = args.data_root.expanduser().resolve()
    missing = [
        base / folders[name] for name in datasets if not (base / folders[name]).is_dir()
    ]
    if missing:
        parser.error(
            "Missing dataset directories: "
            + ", ".join(map(str, missing))
            + ". Set --data-root to the parent of the dataset directories, or create datasets_root symlink (see README)."
        )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, PYTHONUNBUFFERED="1")

    def run(command):
        print(" ".join(map(str, command)), flush=True)
        if not args.check_only:
            subprocess.run(list(map(str, command)), cwd=ROOT, env=env, check=True)

    for name in datasets:
        expected = (
            [
                f"{name}_train.json",
                f"{name}_calibration.json",
                f"{name}_split_protocol.json",
            ]
            if name == args.source
            else [f"{name}_val.json"]
        )
        files = [ROOT / "data" / filename for filename in expected]
        refresh_source = False
        if name == args.source and all(path.exists() for path in files):
            protocol = json.loads(files[2].read_text())
            # Prefer the native source validation split when available.
            if protocol.get("protocol") != "official_source_validation":
                try:
                    from osdg_ss.data import source_split_folder

                    source_split_folder(base / folders[name], name, "val")
                    refresh_source = True
                except FileNotFoundError:
                    pass
        if refresh_source:
            if args.check_only:
                print(
                    f"Would migrate cached {name} holdout to its official validation split",
                    flush=True,
                )
            else:
                if any((ROOT / "runs" / name).rglob("*.pth")):
                    parser.error(
                        f"Cannot migrate {name} splits while checkpoints exist in runs/{name}. "
                        "Preserve the old run and move its directory before preparing the new split."
                    )
                print(
                    f"Migrating {name} manifests to the native source validation split",
                    flush=True,
                )
                previous = json.loads(files[0].read_text())
                encoding = previous[0].get("encoding") if previous else None
                run(
                    [
                        sys.executable,
                        ROOT / "tools/prepare_data.py",
                        "--dataset",
                        name,
                        "--root",
                        base / folders[name],
                        "--output",
                        ROOT / "data",
                        "--force",
                    ]
                    + (["--encoding", encoding] if encoding else [])
                )
        elif any(path.exists() for path in files):
            if not all(path.exists() for path in files):
                parser.error(
                    f"Incomplete cached preparation for {name}; move its files out of data/ and rerun."
                )
            # Cached manifests must refer to the requested dataset root.
            for path in files:
                if path.name.endswith("_split_protocol.json"):
                    continue
                for record in json.loads(path.read_text()):
                    for key in ["image", "mask"]:
                        file = Path(record[key])
                        if not file.is_absolute():
                            file = path.parent / file
                        file = file.resolve()
                        if (
                            not file.is_relative_to(base / folders[name])
                            or not file.is_file()
                        ):
                            parser.error(
                                f"Cached manifest {path} does not match --data-root or contains missing files."
                            )
            print(f"Reuse prepared {name} manifests", flush=True)
        else:
            run(
                [
                    sys.executable,
                    ROOT / "tools/prepare_data.py",
                    "--dataset",
                    name,
                    "--root",
                    base / folders[name],
                    "--output",
                    ROOT / "data",
                ]
            )
    if args.prepare_only:
        return
    source = args.source
    common = [
        "--config",
        str(
            args.config
            or (
                f"configs/{source}_r50_matched.json"
                if source == "gtav"
                else f"configs/{source}_r50.json"
            )
        ),
        "--train-manifest",
        f"data/{source}_train.json",
        "--calibration-manifest",
        f"data/{source}_calibration.json",
    ]
    for stage in ["representation", "regularization"]:
        folder = ROOT / "runs" / source / stage
        # Fail rather than accidentally restarting an existing training run.
        if (folder / "last.pth").exists() and not args.check_only:
            parser.error(
                f"{folder}/last.pth already exists. Use the documented stage-specific resume command."
            )
        command = [
            sys.executable,
            ROOT / "tools/train.py",
            *common,
            "--stage",
            stage,
            "--output",
            f"runs/{source}/{stage}",
        ]
        if stage == "regularization":
            command += ["--initialize", f"runs/{source}/representation/last.pth"]
        run(command)
    checkpoint = f"runs/{source}/regularization/last.pth"
    calibration = f"runs/{source}/calibration_pcrs.json"
    run(
        [
            sys.executable,
            ROOT / "tools/calibrate.py",
            "--checkpoint",
            checkpoint,
            "--manifest",
            f"data/{source}_calibration.json",
            "--output",
            calibration,
        ]
    )
    for target in datasets[1:]:
        run(
            [
                sys.executable,
                ROOT / "tools/evaluate.py",
                "--checkpoint",
                checkpoint,
                "--manifest",
                f"data/{target}_val.json",
                "--calibration",
                calibration,
                "--output",
                f"runs/{source}/evaluation/{target}",
            ]
        )


if __name__ == "__main__":
    main()
