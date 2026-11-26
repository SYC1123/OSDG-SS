"""Explicit, validated JSON experiment configuration."""

import json
from pathlib import Path

DEFAULTS = dict(
    training_profile="paper",
    white_private_mask=True,
    source="gtav",
    seed=304,
    crop_size=768,
    batch_size=6,
    accum_steps=5,
    workers=4,
    representation_epochs=20,
    regularization_epochs=1,
    max_steps=100000,
    lr=0.01,
    weight_decay=0.0005,
    optimizer_momentum=0.9,
    poly_power=0.9,
    proto_weight=0.1,
    pcl_implementation="pw_pcl",
    osreg_weight=0.1,
    auxiliary_weight=0.4,
    proto_temperature=0.1,
    proto_momentum=0.9,
    use_pcl=True,
    use_osreg=True,
    queue_size=1000,
    knn_k=5,
    boundary_samples=5,
    candidates_per_seed=5,
    noise_std=1.0,
    reject_threshold=0.3,
    osreg_scale=10.0,
    min_mask_pixels=10,
    color_aug=0.5,
    gaussian_blur=True,
    scale_min=0.5,
    scale_max=2.0,
    class_uniform_pct=0.5,
    class_uniform_tile=512,
    wt_layer=[0, 0, 2, 2, 2, 0, 0],
    isw_weight=0.6,
    isw_start_epoch=9,
    covariance_batches=100,
    covariance_trials=1,
    historical_wtloss_active_after_epoch=8,
    clusters=3,
    imagenet=True,
    freeze_bn=False,
    known_acceptance=0.98,
    calibration_pixels_per_image=50000,
    epoch_evaluation=False,
    evaluation_thresholds=[
        0,
        0.05,
        0.1,
        0.14,
        0.15,
        0.2,
        0.25,
        0.3,
        0.33,
        0.35,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        1,
    ],
)


def load_config(path, overrides=None):
    supplied = json.loads(Path(path).read_text())
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    cfg = {**DEFAULTS, **supplied}
    cfg.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if cfg["training_profile"] not in ("paper", "matched_pwpcl"):
        raise ValueError("Unknown training profile")
    if cfg["source"] not in ("gtav", "synthia"):
        raise ValueError("source must be gtav or synthia")
    if cfg["pcl_implementation"] != "pw_pcl":
        raise ValueError("This release implements the paper's single-prototype PW-PCL")
    if cfg["proto_temperature"] <= 0 or not 0 <= cfg["proto_momentum"] < 1:
        raise ValueError("Invalid prototype temperature or momentum")
    for key in [
        "batch_size",
        "accum_steps",
        "crop_size",
        "max_steps",
        "knn_k",
        "boundary_samples",
        "candidates_per_seed",
        "queue_size",
        "covariance_batches",
        "calibration_pixels_per_image",
    ]:
        if cfg[key] < 1:
            raise ValueError(f"{key} must be positive")
    if not 0 < cfg["known_acceptance"] < 1 or cfg["workers"] < 0:
        raise ValueError("Invalid acceptance or worker count")
    if not 0 <= cfg["class_uniform_pct"] <= 1 or cfg["noise_std"] < 0:
        raise ValueError("Invalid sampling or perturbation parameters")
    if cfg["representation_epochs"] < 1 or cfg["regularization_epochs"] < 1:
        raise ValueError("Both training stages require at least one epoch")
    return cfg
