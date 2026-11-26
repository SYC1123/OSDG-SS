"""Train the actual ResNet-50/OS8 OSDG-SS model in two explicit stages."""

import argparse
from contextlib import nullcontext
import logging
from pathlib import Path
import sys
import time
import shutil
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
from torch.nn import functional as F

from osdg_ss.config import load_config
from osdg_ss.data import SegmentationDataset, fingerprint
from osdg_ss.osreg import OutlierSynthesis
from osdg_ss.matched_osreg import MatchedOutlierSynthesis
from osdg_ss.runtime import (
    setup,
    log_to,
    loader,
    build,
    model_ref,
    freeze_batchnorm,
    safe_ce,
    save_checkpoint,
    read_checkpoint,
    load_weights,
    restore_rng,
    validate_source_manifests,
    write_json,
    training_steps,
    rng_state,
)


def calibrate_covariance(model, dataset, cfg, device, rank, world, epoch):
    """ISW statistics from paired, white-masked SOURCE images only."""
    ref = model_ref(model)
    if not ref.cov_matrix_layer:
        return
    was_training = model.training
    model.eval()
    if cfg.get("training_profile") == "matched_pwpcl":
        source = SegmentationDataset(
            dataset.manifest_path, cfg, "covariance", len(dataset.records)
        )
        from torch.utils.data import DataLoader

        with torch.no_grad():
            for index, (image, paired, _) in enumerate(
                DataLoader(
                    source, batch_size=1, shuffle=True, num_workers=cfg["workers"]
                )
            ):
                ref.collect_covariance(
                    ref(torch.cat([paired.to(device), image.to(device)]))["whitening"],
                    unbiased=True,
                )
                if index + 1 >= cfg["covariance_batches"]:
                    break
        for layer in ref.cov_matrix_layer:
            layer.set_mask_matrix()
        model.train(was_training)
        logging.info("Source covariance collected: %d image pairs", index + 1)
        return
    data = loader(dataset, cfg, False, epoch=epoch)
    with torch.no_grad():
        for index, (image, _, _) in enumerate(data):
            if index >= cfg["covariance_batches"]:
                break
            image = image.to(device)
            # A photometric pair of the same masked source crop, as in the
            # original covariance collection. Keep the white mask exactly white.
            std = image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            mean = image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            rgb = image * std + mean
            white = (rgb > 0.999).all(1, keepdim=True)
            jitter = (
                rgb * torch.empty(1, 3, 1, 1, device=device).uniform_(0.6, 1.4)
            ).clamp(0, 1)
            jitter = torch.where(white, torch.ones_like(jitter), jitter)
            output = ref(torch.cat([image, (jitter - mean) / std]))
            ref.collect_covariance(output["whitening"])
    for layer in ref.cov_matrix_layer:
        if world > 1:
            torch.distributed.all_reduce(layer.var_matrix)
            layer.count_var_cov *= world
        layer.set_mask_matrix()
    model.train(was_training)
    logging.info("Source-only covariance masks calibrated (%d paired images)", index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--stage", required=True, choices=["representation", "regularization"]
    )
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--calibration-manifest", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--initialize",
        help="Stage transition: weights/prototypes only; reset optimizer",
    )
    parser.add_argument(
        "--resume", help="Same-stage checkpoint; restore optimizer, queue and RNG"
    )
    parser.add_argument(
        "--legacy-initialize",
        action="store_true",
        help="Initialize weights and prototypes from a compatible older checkpoint format",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--max-steps",
        type=int,
        help="Override the optimization-step cap",
    )
    parser.add_argument("--limit-images", type=int)
    parser.add_argument("--evaluation-limit-images", type=int)
    parser.add_argument(
        "--stop-after-epochs",
        type=int,
        help="Stop after this many epochs at a resumable epoch boundary",
    )
    args = parser.parse_args()
    if args.limit_images is not None and args.limit_images < 1:
        parser.error("limit-images must be positive")
    if args.evaluation_limit_images is not None and args.evaluation_limit_images < 1:
        parser.error("evaluation-limit-images must be positive")
    if args.stop_after_epochs is not None and args.stop_after_epochs < 1:
        parser.error("stop-after-epochs must be positive")
    if args.initialize and args.resume:
        parser.error("Choose initialize OR resume")
    if args.stage == "regularization" and not (args.initialize or args.resume):
        parser.error("regularization requires a representation checkpoint")
    cfg = load_config(args.config, {"max_steps": args.max_steps})
    matched = cfg["training_profile"] == "matched_pwpcl"
    validate_source_manifests(cfg, args.train_manifest, args.calibration_manifest)
    device, rank, world = setup(args.device, cfg["seed"])
    log_to(args.output, rank)
    if cfg["batch_size"] == 1 and not cfg["freeze_bn"] and world == 1:
        raise ValueError(
            "ASPP pooling BatchNorm needs batch_size >=2; use freeze_bn=true for batch_size=1"
        )
    # No download is required when initializing or resuming an existing model.
    model, pcl = build(
        cfg, device, imagenet=cfg["imagenet"] and not (args.initialize or args.resume)
    )
    osreg = MatchedOutlierSynthesis(cfg) if matched else OutlierSynthesis(cfg)
    dataset = SegmentationDataset(args.train_manifest, cfg, "train", args.limit_images)
    epoch_count = (
        cfg["representation_epochs"]
        if args.stage == "representation"
        else cfg["regularization_epochs"]
    )
    schedule_steps = training_steps(len(dataset), cfg, world, epoch_count)
    if matched:
        if world != 1:
            raise ValueError("This training profile requires one GPU")
        schedule_steps = cfg["max_steps"]
    if world > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index], find_unused_parameters=True
        )
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg["lr"],
        momentum=cfg["optimizer_momentum"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: max(0.0, 1 - step / schedule_steps) ** cfg["poly_power"],
    )
    step, start_epoch = 0, 0
    if args.initialize or args.resume:
        saved = read_checkpoint(args.resume or args.initialize)
        if (
            not args.legacy_initialize
            and saved.get("config", {}).get("source") != cfg["source"]
        ):
            raise ValueError("Source domain differs from checkpoint")
        load_weights(model_ref(model), pcl, saved, args.legacy_initialize)
        if "source_train_sha256" in saved:
            if saved["source_train_sha256"] != fingerprint(
                args.train_manifest
            ) or saved["source_calibration_sha256"] != fingerprint(
                args.calibration_manifest
            ):
                raise ValueError("Checkpoint/source split mismatch")
        if args.resume:
            if saved.get("schedule_steps") != schedule_steps:
                raise ValueError(
                    "Resume learning-rate schedule differs from the checkpoint; use its original configuration"
                )
            if saved.get("training_limit_images") != args.limit_images:
                raise ValueError("Resume requires the same --limit-images setting")
            if saved["stage"] != args.stage:
                raise ValueError("Use --initialize to change training stages")
            for key, value in saved["config"].items():
                if cfg[key] != value:
                    raise ValueError(
                        f"Resume config mismatch: {key}; use original config"
                    )
            if saved["world_size"] != world:
                raise ValueError("Exact resume requires the original world size")
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            osreg.restore_queue(saved["queue"])
            restore_rng(saved["rng"][rank])
            step, start_epoch = saved["step"], saved["next_epoch"]
    if args.stage == "regularization":
        if not (pcl.counts > 0).any():
            raise ValueError("Cannot freeze uninitialized prototypes")
        pcl.freeze()
    else:
        pcl.unfreeze()
    if world > 1:
        # Synchronize the main prototype state; class statistics are all-reduced.
        for buffer in pcl.buffers():
            torch.distributed.broadcast(buffer, 0)
    if rank == 0:
        write_json(args.output / "config.json", cfg)
    logging.info(
        "Stage=%s source=%s train=%d world=%d effective_batch=%d start_epoch=%d step=%d",
        args.stage,
        cfg["source"],
        len(dataset),
        world,
        cfg["batch_size"] * cfg["accum_steps"] * world,
        start_epoch,
        step,
    )
    start = time.monotonic()
    logging.info(
        "Polynomial LR horizon: %d %s",
        schedule_steps,
        (
            "scheduler ticks (microbatches + updates)"
            if matched
            else "optimizer updates"
        ),
    )
    # Track synthetic supervision across batches between logging intervals.
    total_retained = 0
    synthesis_totals = dict(mask_features=0, seeds=0, candidates=0, retained=0)
    for epoch in range(start_epoch, epoch_count):
        if step >= cfg["max_steps"]:
            break
        dataset.build_epoch(epoch)
        data = loader(dataset, cfg, True, rank, world, epoch)
        if not len(data):
            raise ValueError(
                "No full batches: reduce batch size or provide more source images"
            )
        ref = model_ref(model)
        use_isw = bool(ref.cov_matrix_layer) and (
            epoch > cfg["historical_wtloss_active_after_epoch"]
            if matched
            else args.stage == "regularization" or epoch >= cfg["isw_start_epoch"]
        )
        if use_isw and not all(x.mask_matrix is not None for x in ref.cov_matrix_layer):
            calibrate_covariance(model, dataset, cfg, device, rank, world, epoch)
        model.train()
        if cfg["freeze_bn"]:
            freeze_batchnorm(model)
        optimizer.zero_grad(set_to_none=True)
        # Main prototypes remain fixed throughout the OSReg stage.
        frozen_before = (
            pcl.prototypes.clone() if args.stage == "regularization" else None
        )
        for batch_index, (images, labels, _) in enumerate(data):
            if step >= cfg["max_steps"]:
                break
            images, labels = images.to(device, non_blocking=True), labels.to(
                device, non_blocking=True
            )
            group_start = (batch_index // cfg["accum_steps"]) * cfg["accum_steps"]
            group_size = min(cfg["accum_steps"], len(data) - group_start)
            do_step = (batch_index - group_start + 1) == group_size
            context = model.no_sync() if world > 1 and not do_step else nullcontext()
            with context:
                output = model(images)
                feature_labels = F.interpolate(
                    labels[:, None].float(),
                    output["features"].shape[-2:],
                    mode="nearest",
                )[:, 0].long()
                segmentation = safe_ce(output["logits"], labels)
                aux_labels = F.interpolate(
                    labels[:, None].float(),
                    output["auxiliary"].shape[-2:],
                    mode="nearest",
                )[:, 0].long()
                auxiliary = safe_ce(output["auxiliary"], aux_labels)
                if cfg["use_pcl"]:
                    proto = pcl(output["features"], feature_labels)
                else:
                    pcl.update(
                        output["features"].permute(0, 2, 3, 1).reshape(-1, 1024),
                        feature_labels.reshape(-1),
                    )
                    proto = output["features"].sum() * 0
                outlier = output["features"].sum() * 0
                if args.stage == "regularization" and cfg["use_osreg"]:
                    outlier = osreg(output["features"], feature_labels, pcl.prototypes)
                    total_retained += osreg.last_stats["retained"]
                    for key in synthesis_totals:
                        synthesis_totals[key] += osreg.last_stats[key]
                if matched:
                    ref.matched_head_forward(output["features"], images.shape[-2:])
                whitening = (
                    ref.whitening_loss(output["whitening"])
                    if use_isw
                    else segmentation * 0
                )
                total = (
                    segmentation
                    + cfg["auxiliary_weight"] * auxiliary
                    + cfg["proto_weight"] * proto
                    + cfg["osreg_weight"] * outlier
                    + cfg["isw_weight"] * whitening
                )
                if not torch.isfinite(total):
                    raise FloatingPointError("Nonfinite training loss")
                (total / (cfg["accum_steps"] if matched else group_size)).backward()
            if do_step:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                step += 1
                if step % 10 == 0 or step <= 3:
                    logging.info(
                        "epoch=%d micro_batch=%d/%d accumulation=%d/%d optimizer_step=%d loss=%.5f CE=%.5f PCL=%.5f OSReg=%.5f ISW=%.5f lr=%.6g synthesis=%s",
                        epoch + 1,
                        batch_index + 1,
                        len(data),
                        group_size,
                        cfg["accum_steps"],
                        step,
                        total.item(),
                        segmentation.item(),
                        proto.item(),
                        outlier.item(),
                        whitening.item(),
                        optimizer.param_groups[0]["lr"],
                        osreg.last_stats,
                    )
            if matched:
                scheduler.step()
        if (
            matched
            and epoch == cfg["historical_wtloss_active_after_epoch"]
            and ref.cov_matrix_layer
        ):
            for trial in range(cfg["covariance_trials"]):
                logging.info(
                    "Covariance trial %d/%d", trial + 1, cfg["covariance_trials"]
                )
                calibrate_covariance(model, dataset, cfg, device, rank, world, epoch)
        if frozen_before is not None and not torch.equal(frozen_before, pcl.prototypes):
            raise AssertionError(
                "Frozen main prototypes changed during OSReg optimization"
            )
        save_checkpoint(
            args.output / "last.pth",
            model,
            pcl,
            osreg,
            optimizer,
            scheduler,
            cfg,
            args.stage,
            epoch + 1,
            step,
            args.train_manifest,
            args.calibration_manifest,
            rank,
            world,
            training_limit_images=args.limit_images,
            schedule_steps=schedule_steps,
            legacy_initialization=(
                args.legacy_initialize
                or bool(saved.get("legacy_initialization", False))
                if args.initialize or args.resume
                else False
            ),
        )
        logging.info(
            "Saved epoch=%d step=%d (%.1f seconds)",
            epoch + 1,
            step,
            time.monotonic() - start,
        )
        if cfg["epoch_evaluation"]:
            if world != 1:
                raise ValueError(
                    "Epoch evaluation currently supports a single training GPU"
                )
            epoch_folder = args.output / f"epoch_{epoch + 1:03d}"
            epoch_folder.mkdir(parents=True, exist_ok=True)
            epoch_checkpoint = epoch_folder / "model.pth"
            shutil.copy2(args.output / "last.pth", epoch_checkpoint)
            random_state = rng_state()
            model.cpu()
            pcl.cpu()
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.cpu()
            del (
                output,
                images,
                labels,
                feature_labels,
                segmentation,
                auxiliary,
                proto,
                outlier,
                whitening,
                total,
            )
            torch.cuda.empty_cache()
            release_root = Path(__file__).resolve().parents[1]
            calibration = epoch_folder / "calibration_pcrs.json"
            limit_arguments = (
                ["--limit-images", str(args.evaluation_limit_images)]
                if args.evaluation_limit_images is not None
                else []
            )
            try:
                if args.stage == "regularization":
                    subprocess.run(
                        [
                            sys.executable,
                            str(release_root / "tools/calibrate.py"),
                            "--checkpoint",
                            str(epoch_checkpoint.resolve()),
                            "--manifest",
                            str(Path(args.calibration_manifest).resolve()),
                            "--output",
                            str(calibration.resolve()),
                        ]
                        + limit_arguments,
                        check=True,
                    )
                command = [
                    sys.executable,
                    str(release_root / "tools/evaluate.py"),
                    "--checkpoint",
                    str(epoch_checkpoint.resolve()),
                    "--manifest",
                    str(release_root / "data/cityscapes_val.json"),
                    "--thresholds",
                    *map(str, cfg["evaluation_thresholds"]),
                    "--output",
                    str((epoch_folder / "cityscapes").resolve()),
                ]
                if args.stage == "regularization":
                    command += ["--calibration", str(calibration.resolve())]
                subprocess.run(command + limit_arguments, check=True)
            finally:
                model.to(device)
                pcl.to(device)
                for state in optimizer.state.values():
                    for key, value in state.items():
                        if torch.is_tensor(value):
                            state[key] = value.to(device)
                restore_rng(random_state)
        if args.stop_after_epochs and epoch - start_epoch + 1 >= args.stop_after_epochs:
            break
    logging.info("Training finished. Checkpoint: %s", args.output / "last.pth")
    logging.info("OSReg totals (rank %d, this invocation): %s", rank, synthesis_totals)
    logging.info("Prototype pixel counts: %s", pcl.counts.tolist())
    if args.stage == "regularization" and total_retained == 0:
        logging.warning(
            "No virtual outlier passed screening in this run. Check prototype initialization and candidate statistics before claiming OSReg supervision was active."
        )
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
