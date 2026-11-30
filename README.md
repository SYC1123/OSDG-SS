# OSDG-SS

Open-set domain-generalized semantic segmentation with DeepLabV3+/ResNet-50,
pixel-wise prototype contrastive learning (PW-PCL), outlier synthesis
regularization (OSReg), and prototype cosine rejection (PCRS).

## Installation

Use Python 3.10 or later and a CUDA-enabled PyTorch installation:

```bash
python -m pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

ImageNet initialization is downloaded automatically by PyTorch when starting
representation learning. It is not required when loading a trained checkpoint.
Training uses FP32. The default GTAV configuration uses one GPU, batch size 6,
and five gradient accumulation steps.

## Datasets

Arrange the dataset parent as follows:

```text
datasets_root/
  GTAV/
    images/train/
    images/valid/
    labels/train/
    labels/valid/
  synthia/
    RGB/train/
    RGB/val/
    GT/LABELS/train/
    GT/LABELS/val/
  cityscapes/
    leftImg8bit/val/
    gtFine/val/
  bdd-100k/
    images/val/
    labels/val/
  mapillary/
    validation/images/
    validation/v1.2/labels/
```

The dataset parent can be supplied with `--data-root`; alternatively create a
local `datasets_root` symlink. The Cityscapes `*_trainvaltest` parent layout is
also supported. Source archives with a flat image directory are supported;
without a native source validation split, preparation creates a deterministic
5% calibration holdout. Source test images are excluded.

GTAV labels default to Cityscapes RGB colors. Converted integer labels must
declare `--encoding train_ids` or `--encoding label_ids` when using
`tools/prepare_data.py`. SYNTHIA uses its original semantic red channel,
BDD100K uses 19-class train IDs, and Mapillary uses v1.2 labels.

Preparation writes local manifests to `data/`. Datasets, manifests and weights
are not included in this package.

## Training and evaluation

Prepare all manifests, train both stages, calibrate on the source validation
split, and evaluate the target datasets:

```bash
python -u run.py --source gtav --gpu 0 --data-root /path/to/dataset/parent
```

Use `--prepare-only` to prepare datasets without training. After preparation,
the complete GTAV experiment can also be run in a separate output directory:

```bash
python -u run_full_experiment.py --gpu 0 --output runs/gtav/experiment
```

The GTAV preset uses 20 representation epochs followed by two regularization
epochs. It updates class prototypes during representation learning and freezes
them during regularization. Each stage starts its own optimizer and scheduler.
Training writes progress logs and a resumable checkpoint at the end of each epoch.
The GTAV model collects ISW statistics from source training pairs after warmup
epoch 9 and applies the ISW loss from epoch 10 through epoch 20. After the second
regularization epoch, the pipeline calibrates one source-derived threshold and
performs the final target evaluation. Final evaluation covers Cityscapes,
BDD100K and Mapillary. Target data is used only for evaluation.

Individual stages are available through:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_representation.sh gtav
CUDA_VISIBLE_DEVICES=0 bash scripts/train_regularization.sh gtav
CUDA_VISIBLE_DEVICES=0 bash scripts/calibrate_source.sh gtav
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_targets.sh gtav
```

Source-specific presets are in `configs/`. Replace `gtav` with `synthia` for
the SYNTHIA preset. Select a custom preset with `run.py --config` or the shell
scripts' `CONFIG` environment variable. The default GTAV preset requires one
GPU. Changing micro-batch size affects normalization and prototype updates,
even if gradient accumulation preserves the nominal effective batch size.

## Method settings

Source-private connected components are covered with white bounding rectangles
before feature extraction. The entire rectangle, including known pixels inside
it, is assigned ignore label 255. Image and label share geometric transforms;
the cover is repainted white after photometric augmentation. These locations
are excluded from segmentation supervision, PW-PCL and OSReg mask pooling.
Source calibration applies the same cover policy. Target images are evaluated
in full, without source-private covers.

PW-PCL maintains one 1024-dimensional prototype per known class using EMA
momentum 0.9. The pixel-wise contrastive objective uses cosine logits with
temperature 0.1. The GTAV loss weight is 0.1 during warmup and 0.2 during
regularization. Prototypes are frozen during regularization.

OSReg pools one feature vector per image and semantic class from annotated
source labels. Per-class queues contain up to 1000 features. The default GTAV
preset averages the Euclidean distances to the five nearest same-class
features in the queue and selects up to five seeds per class with the largest
average distance. Each seed generates five Gaussian candidates with standard
deviation 1.
Candidates with maximum prototype cosine similarity below 0.3 are retained.
The outlier objective uses scale 10 and weight 0.01 in the GTAV preset.

The model uses output stride 8, 768-pixel crops, SGD learning rate 0.01,
momentum 0.9, weight decay 0.0005, auxiliary CE weight 0.4, and ISW weight 0.6
when enabled by the epoch schedule. Known-class crop sampling uses proportion
0.5 and 1024-pixel tiles in the default GTAV profile. Crop indexes are cached
under `data/crop_indexes/`. Resolved parameters are saved with each run.

## Calibration and inference

PCRS scores each pixel by its maximum cosine similarity to the known
prototypes. Predictions below the source-calibrated threshold become unknown;
other pixels retain the segmentation head's predicted class. Calibration uses
the lower 2% score quantile for 98% sampled known-pixel acceptance. It uses
source validation only and samples at most 50,000 known pixels per image.

```bash
python tools/calibrate.py --checkpoint runs/gtav/regularization/last.pth \
  --manifest data/gtav_calibration.json --output runs/gtav/calibration.json

python tools/evaluate.py --checkpoint runs/gtav/regularization/last.pth \
  --manifest data/cityscapes_val.json --calibration runs/gtav/calibration.json \
  --output runs/gtav/cityscapes
```

Results include Common mIoU, merged-private IoU, harmonic mean H, and the
known-to-unknown error rate. Metrics use pooled confusion matrices and are
reported as percentages. Both source presets use 13 known classes and six
merged private classes. Ignore label is 255.

## Checkpoints and logs

Training writes `run_rank0.log`, the resolved configuration and `last.pth`.
The final checkpoint, calibration result, metrics JSON/CSV and logs are
written after the last regularization epoch. Resume a stage with its original
configuration and manifests:

```bash
CUDA_VISIBLE_DEVICES=0 python tools/train.py --config configs/gtav_r50.json \
  --stage representation --train-manifest data/gtav_train.json \
  --calibration-manifest data/gtav_calibration.json \
  --resume runs/gtav/representation/last.pth --output runs/gtav/representation
```

`--resume` restores optimizer, scheduler, prototype, queue and RNG state.
`--initialize` loads model/prototype state for a new stage and resets its
optimizer. Source-private input and supervision can be inspected with:

```bash
python tools/visualize.py --config configs/gtav_r50.json \
  --manifest data/gtav_train.json --output runs/input_examples
```

## License

See `LICENSE` and `THIRD_PARTY_NOTICES.md` for licensing and source attribution.
