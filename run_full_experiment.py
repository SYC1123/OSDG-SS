"""Run source warmup, OSReg fine-tuning and final target evaluation."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="6")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/gtav_r50_matched.json"
    )
    args = parser.parse_args()
    from osdg_ss.config import load_config
    from osdg_ss.runtime import validate_source_manifests

    cfg = load_config(args.config.resolve())
    source = cfg["source"]
    train = ROOT / "data" / f"{source}_train.json"
    calibration_manifest = ROOT / "data" / f"{source}_calibration.json"
    validate_source_manifests(cfg, train, calibration_manifest)
    for target in ["cityscapes", "bdd100k", "mapillary"]:
        if not (ROOT / "data" / f"{target}_val.json").is_file():
            parser.error(f"Missing prepared {target} manifest")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "experiment_config.json"
    if config_path.exists() or any(output.glob("*/last.pth")):
        parser.error(f"Existing experiment: {output}; use stage-specific resume")
    config_path.write_text(json.dumps(cfg, indent=2) + "\n")
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, PYTHONUNBUFFERED="1")

    def run(arguments):
        command = [sys.executable, "-u", *map(str, arguments)]
        print("START " + " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, env=environment, check=True)

    for stage in ["representation", "regularization"]:
        arguments = [
            ROOT / "tools/train.py",
            "--config",
            config_path,
            "--stage",
            stage,
            "--train-manifest",
            train,
            "--calibration-manifest",
            calibration_manifest,
            "--output",
            output / stage,
        ]
        if stage == "regularization":
            arguments += ["--initialize", output / "representation/last.pth"]
        run(arguments)
    checkpoint = output / "regularization/last.pth"
    calibration = output / "regularization" / "calibration_pcrs.json"
    run(
        [
            ROOT / "tools/calibrate.py",
            "--checkpoint",
            checkpoint,
            "--manifest",
            calibration_manifest,
            "--output",
            calibration,
        ]
    )
    for target in ["cityscapes", "bdd100k", "mapillary"]:
        run(
            [
                ROOT / "tools/evaluate.py",
                "--checkpoint",
                checkpoint,
                "--manifest",
                ROOT / "data" / f"{target}_val.json",
                "--calibration",
                calibration,
                "--output",
                output / "evaluation" / target,
            ]
        )
    print(f"COMPLETE {output}", flush=True)


if __name__ == "__main__":
    main()
