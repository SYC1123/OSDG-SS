"""Checkpoint I/O, distributed execution and reproducible data loading."""

import hashlib
import json
import logging
import os
from pathlib import Path
import random
import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from network.deepv3 import DeepLabV3Plus
from .data import read_manifest, assert_disjoint, fingerprint
from .prototypes import PrototypeLearning


def setup(device="cuda", seed=304):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        torch.cuda.set_device(local)
        torch.distributed.init_process_group("nccl")
        device = f"cuda:{local}"
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", local)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed + rank)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return dev, rank, world


def log_to(output, rank=0):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        force=True,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output / f"run_rank{rank}.log"),
        ],
    )


def seed_worker(worker):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def loader(dataset, cfg, training=False, rank=0, world=1, epoch=0):
    generator = torch.Generator().manual_seed(cfg["seed"] + epoch + rank)
    if cfg.get("training_profile") == "matched_pwpcl":
        generator = None
    sampler = (
        DistributedSampler(dataset, world, rank, shuffle=training, seed=cfg["seed"])
        if world > 1
        else None
    )
    if sampler:
        sampler.set_epoch(epoch)
    return DataLoader(
        dataset,
        batch_size=cfg["batch_size"] if training else 1,
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=cfg["workers"],
        drop_last=training,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def build(cfg, device, imagenet=None):
    model = DeepLabV3Plus(
        wt_layer=cfg["wt_layer"],
        clusters=cfg["clusters"],
        imagenet=cfg["imagenet"] if imagenet is None else imagenet,
        device=device,
    ).to(device)
    pcl = PrototypeLearning(
        momentum=cfg["proto_momentum"],
        temperature=cfg["proto_temperature"],
    ).to(device)
    pcl.matched = cfg.get("training_profile") == "matched_pwpcl"
    return model, pcl


def model_ref(model):
    return model.module if hasattr(model, "module") else model


def freeze_batchnorm(model):
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def safe_ce(logits, labels):
    if not (labels != 255).any():
        return logits.sum() * 0
    return nn.functional.cross_entropy(logits, labels, ignore_index=255)


def training_steps(images, cfg, world, epochs):
    """Match sampler padding, dropped batches and partial accumulation."""
    batches = math.ceil(images / world) // cfg["batch_size"]
    if not batches:
        raise ValueError("No full batches: reduce batch size or provide more images")
    return min(cfg["max_steps"], epochs * math.ceil(batches / cfg["accum_steps"]))


def rng_state():
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def save_checkpoint(
    path,
    model,
    pcl,
    osreg,
    optimizer,
    scheduler,
    cfg,
    stage,
    epoch,
    step,
    training_manifest,
    calibration_manifest,
    rank=0,
    world=1,
    training_limit_images=None,
    legacy_initialization=False,
    schedule_steps=None,
):
    states = [None] * world
    current = rng_state()
    if world > 1:
        torch.distributed.all_gather_object(states, current)
    else:
        states = [current]
    if rank != 0:
        return
    ref = model_ref(model)
    payload = dict(
        format_version=1,
        config=cfg,
        state_dict=ref.state_dict(),
        prototype_learning=pcl.state_dict(),
        covariance=ref.covariance_state(),
        queue=osreg.queue_state(),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        stage=stage,
        next_epoch=epoch,
        step=step,
        schedule_steps=schedule_steps,
        rng=states,
        world_size=world,
        training_limit_images=training_limit_images,
        legacy_initialization=legacy_initialization,
        source_train_manifest=str(Path(training_manifest).resolve()),
        source_calibration_manifest=str(Path(calibration_manifest).resolve()),
        source_train_sha256=fingerprint(training_manifest),
        source_calibration_sha256=fingerprint(calibration_manifest),
        source_train_image_ids=[
            str(Path(x["image"]).resolve()) for x in read_manifest(training_manifest)
        ],
        protocol="13 known classes + merged unknown; source-private white rectangles; no target adaptation",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_weights(model, pcl, checkpoint, legacy=False):
    if (
        "prototype_learning" in checkpoint
        and checkpoint.get("config", {}).get("pcl_implementation") != "pw_pcl"
    ):
        raise ValueError(
            "Checkpoint prototype format is incompatible with PW-PCL. "
            "Use a compatible representation checkpoint."
        )
    state = checkpoint["state_dict"]
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    if "prototype_learning" in checkpoint:
        pcl.load_state_dict(checkpoint["prototype_learning"], strict=True)
    elif legacy and "proto_feat_estimator" in checkpoint:
        saved = checkpoint["proto_feat_estimator"]
        pcl.prototypes.copy_(saved["Proto"].to(pcl.prototypes))
        pcl.counts.copy_(saved["Amount"].to(pcl.counts))
        pcl.frozen.fill_(saved.get("frozen", False))
        logging.warning(
            "Checkpoint initialization: source training provenance is not verified"
        )
    else:
        raise ValueError("No prototype state in checkpoint")
    if "covariance" in checkpoint:
        model.restore_covariance(checkpoint["covariance"])


def validate_source_manifests(cfg, train, calibration):
    tr, cal = read_manifest(train), read_manifest(calibration)
    assert_disjoint(tr, cal)
    if any(x["dataset"] != cfg["source"] for x in tr + cal):
        raise ValueError(
            "Train/calibration manifests must contain only the configured source"
        )


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
