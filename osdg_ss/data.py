"""Dataset decoding, source masking, augmentation and image-pair manifests."""

from pathlib import Path
import hashlib
import json
import random
import logging
import time
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

from datasets.cityscapes_labels import color2trainId, label2trainid
from transforms.joint_transforms import RandomSizeAndCrop
from .masking import hide_private_regions, private_rectangles

KNOWN_IDS = [0, 1, 2, 3, 4, 6, 8, 9, 10, 13, 15, 17, 18]
PRIVATE_IDS = {5, 7, 11, 12, 14, 16}
PALETTE = np.array(
    [
        (128, 64, 128),
        (244, 35, 232),
        (70, 70, 70),
        (102, 102, 156),
        (190, 153, 153),
        (250, 170, 30),
        (107, 142, 35),
        (152, 251, 152),
        (70, 130, 180),
        (0, 0, 142),
        (0, 60, 100),
        (0, 0, 230),
        (119, 11, 32),
        (255, 0, 0),
    ],
    dtype=np.uint8,
)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SYNTHIA_MAP = {
    0: 255,
    1: 10,
    2: 2,
    3: 0,
    4: 1,
    5: 4,
    6: 8,
    7: 5,
    8: 13,
    9: 7,
    10: 11,
    11: 18,
    12: 17,
    13: 255,
    14: 255,
    15: 6,
    16: 9,
    17: 12,
    18: 14,
    19: 15,
    20: 16,
    21: 3,
    22: 255,
}
MAPILLARY_MAP = {
    13: 0,
    24: 0,
    41: 0,
    2: 1,
    15: 1,
    17: 2,
    6: 3,
    3: 4,
    45: 5,
    47: 5,
    48: 6,
    50: 7,
    30: 8,
    29: 9,
    27: 10,
    19: 11,
    20: 12,
    21: 12,
    22: 12,
    55: 13,
    61: 14,
    54: 15,
    58: 16,
    57: 17,
    52: 18,
}


def remap(values, mapping):
    out = np.full(values.shape, 255, dtype=np.uint8)
    for old, new in mapping.items():
        out[values == old] = new
    return out


def decode_mask(path, encoding):
    if encoding == "synthia":
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise OSError(f"Unable to read Synthia mask: {path}")
        # OpenCV is BGR: Synthia semantic IDs are in the original red channel.
        raw = raw[..., 2] if raw.ndim == 3 else raw
        return remap(raw, SYNTHIA_MAP)
    with Image.open(path) as image:
        raw = np.array(image.convert("RGB") if encoding == "rgb" else image)
    if encoding == "rgb":
        # Packed RGB lookup avoids 19 full-resolution three-channel comparisons.
        lut = np.full(1 << 24, 255, dtype=np.uint8)
        for color, train_id in color2trainId.items():
            if 0 <= train_id < 19:
                lut[(color[0] << 16) | (color[1] << 8) | color[2]] = train_id
        packed = raw.astype(np.uint32)
        return lut[(packed[..., 0] << 16) | (packed[..., 1] << 8) | packed[..., 2]]
    if raw.ndim != 2:
        raise ValueError(f"Expected single-channel {encoding} mask: {path}")
    if encoding == "label_ids":
        return remap(raw, label2trainid)
    if encoding == "mapillary":
        return remap(raw, MAPILLARY_MAP)
    if encoding == "train_ids":
        if not np.isin(raw, list(range(19)) + [255]).all():
            raise ValueError(f"Unexpected train IDs in {path}")
        return raw.astype(np.uint8)
    raise ValueError(f"Unknown mask encoding: {encoding}")


def open_labels(mask, training=False):
    result = remap(mask, {old: new for new, old in enumerate(KNOWN_IDS)})
    if not training:
        result[np.isin(mask, list(PRIVATE_IDS))] = 13
    return result


def colorize(mask):
    result = np.zeros((*mask.shape, 3), dtype=np.uint8)
    valid = mask < len(PALETTE)
    result[valid] = PALETTE[mask[valid]]
    return Image.fromarray(result)


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(path):
    path = Path(path).resolve()
    items = json.loads(path.read_text())
    if not isinstance(items, list) or not items:
        raise ValueError(f"Manifest must contain a nonempty image-pair list: {path}")
    result = []
    for item in items:
        record = dict(item)
        for key in ["image", "mask"]:
            file = Path(record[key]).expanduser()
            file = file if file.is_absolute() else path.parent / file
            if not file.is_file():
                raise FileNotFoundError(file)
            record[key] = str(file.resolve())
        if record.get("dataset") not in [
            "gtav",
            "synthia",
            "cityscapes",
            "bdd100k",
            "mapillary",
        ]:
            raise ValueError("Every record needs an explicit dataset field")
        record["id"] = record.get("id", Path(record["image"]).stem)
        result.append(record)
    return result


def assert_disjoint(training, calibration):
    def files(records):
        return {str(Path(r["image"]).resolve()) for r in records}

    overlap = files(training) & files(calibration)
    if overlap:
        raise ValueError(f"Training/calibration overlap: {len(overlap)} images")


class SegmentationDataset(Dataset):
    def __init__(self, manifest, cfg, mode="train", limit=None, size_mismatch="error"):
        self.size_mismatch = size_mismatch
        self.records = read_manifest(manifest)
        self.cfg, self.mode = cfg, mode
        if mode in ["train", "calibrate"] and any(
            r["dataset"] != cfg["source"] for r in self.records
        ):
            raise ValueError(
                "Training and calibration may use only the configured source domain"
            )
        if limit:
            self.records = self.records[:limit]
        self.geometry = RandomSizeAndCrop(
            cfg["crop_size"],
            False,
            scale_min=cfg["scale_min"],
            scale_max=cfg["scale_max"],
            ignore_index=255,
        )
        strength = cfg["color_aug"]
        self.jitter = T.ColorJitter(strength, strength, strength, min(strength, 0.3))
        self.epoch_items = [(i, None) for i in range(len(self.records))]
        self.class_tiles = None
        self.manifest_path = Path(manifest).resolve()
        self.matched = cfg.get("training_profile") == "matched_pwpcl"
        if self.matched:
            self.jitter = T.ColorJitter(0.8, 0.8, 0.8, 0.3)

    def _class_tiles(self, index):
        from scipy import ndimage

        record = self.records[index]
        raw = decode_mask(record["mask"], record["encoding"])
        if self.cfg.get("white_private_mask", True):
            for left, top, right, bottom in private_rectangles(raw, PRIVATE_IDS):
                raw[top:bottom, left:right] = 255
        labels = open_labels(raw, training=True)
        height, width = labels.shape
        tile = self.cfg["class_uniform_tile"]
        locations = (
            [(0, 0)]
            if min(height, width) < tile
            else [
                (x * tile, y * tile)
                for y in range(height // tile)
                for x in range(width // tile)
            ]
        )
        found = []
        for left, top in locations:
            patch = labels[top : top + tile, left : left + tile]
            for cls in np.unique(patch):
                if cls != 255:
                    cy, cx = ndimage.center_of_mass((patch == cls).astype(int))
                    found.append((int(cls), index, (left + int(cx), top + int(cy))))
        return found

    def _matched_epoch(self):
        if self.class_tiles is None:
            signature = hashlib.sha256(
                json.dumps(
                    dict(
                        records=self.records,
                        tile=self.cfg["class_uniform_tile"],
                        white=self.cfg.get("white_private_mask", True),
                        version=1,
                    ),
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            cache = self.manifest_path.parent / "crop_indexes" / f"{signature}.json"
            self.class_tiles = {cls: [] for cls in range(13)}
            if cache.exists():
                saved = json.loads(cache.read_text())
                self.class_tiles = {int(cls): items for cls, items in saved.items()}
                logging.info("Reuse source crop index: %s", cache)
            else:
                started = report = time.monotonic()
                with ThreadPoolExecutor(
                    max_workers=min(8, max(1, self.cfg["workers"]))
                ) as pool:
                    for done, found in enumerate(
                        pool.map(self._class_tiles, range(len(self.records))), 1
                    ):
                        for cls, index, center in found:
                            self.class_tiles[cls].append((index, center))
                        now = time.monotonic()
                        if done == 1 or now - report >= 15 or done == len(self.records):
                            logging.info(
                                "Source crop index %d/%d elapsed=%.0fs",
                                done,
                                len(self.records),
                                now - started,
                            )
                            report = now
                cache.parent.mkdir(parents=True, exist_ok=True)
                temporary = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
                temporary.write_text(json.dumps(self.class_tiles))
                temporary.replace(cache)
                logging.info("Exported reusable source crop index: %s", cache)
        count = len(self.records)
        per_class = int(count * self.cfg["class_uniform_pct"] / 13)

        def sample(items, amount):
            if not items:
                return []
            order = np.arange(len(items))
            np.random.shuffle(order)
            return [items[order[index % len(order)]] for index in range(amount)]

        self.epoch_items = sample(
            [(index, None) for index in range(count)], count - per_class * 13
        )
        for cls in range(13):
            self.epoch_items.extend(sample(self.class_tiles[cls], per_class))

    def _raw(self, index):
        record = self.records[index]
        with Image.open(record["image"]) as image:
            image = image.convert("RGB")
        mask = decode_mask(record["mask"], record["encoding"])
        if image.size != (mask.shape[1], mask.shape[0]):
            if self.mode == "evaluate" and self.size_mismatch == "resize-image":
                logging.warning("Resize image to label dimensions: %s", record["image"])
                image = image.resize(
                    (mask.shape[1], mask.shape[0]), Image.Resampling.BICUBIC
                )
            else:
                raise ValueError(f'Image/mask size mismatch: {record["image"]}')
        return image, mask, record

    def build_epoch(self, epoch):
        """Copied class-uniform tile-centroid sampling, cached after masking."""
        if self.mode != "train" or self.cfg["class_uniform_pct"] == 0:
            return
        if self.matched:
            self._matched_epoch()
            return
        if self.class_tiles is None:
            from scipy import ndimage

            self.class_tiles = {c: [] for c in range(13)}
            tile = self.cfg["class_uniform_tile"]
            started = last_report = time.monotonic()
            logging.info(
                "Building class-uniform crop index for %d source images (CPU/disk preprocessing)",
                len(self.records),
            )
            for index in range(len(self.records)):
                # Indexing needs label support, not RGB pixels. Match the exact
                # rectangle supervision mask without decoding the source image.
                record = self.records[index]
                raw = decode_mask(record["mask"], record["encoding"])
                for left, top, right, bottom in private_rectangles(raw, PRIVATE_IDS):
                    raw[top:bottom, left:right] = 255
                labels = open_labels(raw, training=True)
                height, width = labels.shape
                for y in range(0, height, tile):
                    for x in range(0, width, tile):
                        patch = labels[y : y + tile, x : x + tile]
                        for cls in np.unique(patch):
                            if cls == 255:
                                continue
                            cy, cx = ndimage.center_of_mass(patch == cls)
                            self.class_tiles[int(cls)].append(
                                (index, (int(x + cx), int(y + cy)))
                            )
                now = time.monotonic()
                if (
                    index == 0
                    or now - last_report >= 10
                    or index + 1 == len(self.records)
                ):
                    logging.info(
                        "Crop index: %d/%d source images, elapsed %.0fs",
                        index + 1,
                        len(self.records),
                        now - started,
                    )
                    last_report = now
        rng = random.Random(self.cfg["seed"] + epoch)
        count = len(self.records)
        uniform_count = int(count * self.cfg["class_uniform_pct"])
        classes = [c for c, items in self.class_tiles.items() if items]
        if not classes:
            raise ValueError("No known pixels remain after source-private masking")
        self.epoch_items = [
            (rng.randrange(count), None) for _ in range(count - uniform_count)
        ]
        self.epoch_items += [
            rng.choice(self.class_tiles[rng.choice(classes)])
            for _ in range(uniform_count)
        ]
        rng.shuffle(self.epoch_items)

    def __len__(self):
        return len(self.epoch_items)

    def __getitem__(self, index):
        record_index, centroid = self.epoch_items[index]
        image, mask, record = self._raw(record_index)
        is_source = self.mode in ["train", "calibrate", "covariance"]
        boxes = []
        if is_source and self.cfg.get("white_private_mask", True):
            # Before any interpolation/blur, remove private appearance completely.
            image, mask, boxes = hide_private_regions(image, mask, PRIVATE_IDS)
        if self.mode == "covariance":
            from skimage.filters import gaussian

            paired = self.jitter(image)
            sigma = 0.15 + random.random() * 1.15
            paired_pixels = (
                gaussian(np.array(paired), sigma=sigma, channel_axis=-1) * 255
            ).astype(np.uint8)
            for left, top, right, bottom in boxes:
                paired_pixels[top:bottom, left:right] = 255
            return (
                TF.normalize(TF.to_tensor(image), MEAN, STD),
                TF.normalize(TF.to_tensor(Image.fromarray(paired_pixels)), MEAN, STD),
                record["id"],
            )
        mapped = open_labels(mask, training=is_source)
        if self.mode == "train":
            # Temporary ID tracks ONLY the rectangular covers, not unrelated
            # void pixels or crop padding. Nearest-neighbour geometry preserves it.
            for left, top, right, bottom in boxes:
                mapped[top:bottom, left:right] = 254
        mask = Image.fromarray(mapped)
        if self.mode == "train":
            image, mask = self.geometry(image, mask, centroid)
            if self.matched:
                target_size = (self.cfg["crop_size"],) * 2
                image = image.resize(target_size, Image.Resampling.BICUBIC)
                mask = mask.resize(target_size, Image.Resampling.NEAREST)
            if random.random() < 0.5:
                image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
            # A joint auxiliary mask tracks white rectangles/padding through
            # geometry. Repaint AFTER photometric augmentation so they stay white.
            labels_array = np.array(mask)
            ignored = labels_array == 254
            labels_array[ignored] = 255
            mask = Image.fromarray(labels_array)
            if self.cfg["color_aug"] > 0 and random.random() < 0.5:
                image = self.jitter(image)
            if self.cfg["gaussian_blur"]:
                if self.matched:
                    from skimage.filters import gaussian

                    sigma = 0.15 + random.random() * 1.15
                    image = Image.fromarray(
                        (
                            gaussian(np.array(image), sigma=sigma, channel_axis=-1)
                            * 255
                        ).astype(np.uint8)
                    )
                elif random.random() < 0.5:
                    image = image.filter(
                        ImageFilter.GaussianBlur(random.uniform(0.1, 2.0))
                    )
            pixels = np.array(image)
            pixels[ignored] = 255
            image = Image.fromarray(pixels)
        elif self.mode == "evaluate" and record["dataset"] == "mapillary":
            # Same resize-height/center-crop convention, with correct ignore padding.
            w, h = image.size
            new_w = round(w * 1536 / h)
            image = image.resize((new_w, 1536), Image.Resampling.BICUBIC)
            mask = mask.resize((new_w, 1536), Image.Resampling.NEAREST)
            if new_w < 1536:
                left = (1536 - new_w) // 2
                border = (left, 0, 1536 - new_w - left, 0)
                image = ImageOps.expand(image, border, fill=0)
                mask = ImageOps.expand(mask, border, fill=255)
            left = (image.width - 1536) // 2
            image = image.crop((left, 0, left + 1536, 1536))
            mask = mask.crop((left, 0, left + 1536, 1536))
        return (
            TF.normalize(TF.to_tensor(image), MEAN, STD),
            torch.from_numpy(np.array(mask).astype(np.int64)),
            record["id"],
        )


def source_split_folder(root, dataset, split):
    """Resolve source splits without silently mixing validation/test into train."""
    image_root = Path(root) / ("images" if dataset == "gtav" else "RGB")
    names = ("valid", "val") if split == "val" else (split,)
    for name in names:
        if (image_root / name).is_dir():
            return image_root / name
    # Flat source archives may use a deterministic holdout, but a missing val
    # directory must never resolve to the entire archive.
    if (
        split == "train"
        and image_root.is_dir()
        and not any(
            (image_root / name).is_dir() for name in ("train", "val", "valid", "test")
        )
    ):
        return image_root
    raise FileNotFoundError(f"No {dataset} {split} directory in {image_root}")


def discover(root, dataset, split="train", encoding=None):
    """Discover source and target image/label pairs in supported layouts."""
    root = Path(root).expanduser().resolve()
    if dataset == "gtav":
        image_root = root / "images"
        folder = source_split_folder(root, dataset, split)
        images = sorted(folder.rglob("*.png"))
        pairs = [(p, root / "labels" / p.relative_to(image_root)) for p in images]
        encoding = encoding or "rgb"
    elif dataset == "synthia":
        image_root = root / "RGB"
        folder = source_split_folder(root, dataset, split)
        pairs = [
            (p, root / "GT/LABELS" / p.relative_to(image_root))
            for p in sorted(folder.rglob("*.png"))
        ]
        encoding = encoding or "synthia"
    elif dataset == "cityscapes":
        imgroot = root / "leftImg8bit_trainvaltest/leftImg8bit"
        if not imgroot.exists():
            imgroot = root / "leftImg8bit"
        gtroot = root / "gtFine_trainvaltest/gtFine"
        if not gtroot.exists():
            gtroot = root / "gtFine"
        pairs = [
            (
                p,
                gtroot
                / p.relative_to(imgroot).parent
                / p.name.replace("_leftImg8bit", "_gtFine_labelIds"),
            )
            for p in sorted((imgroot / split).rglob("*_leftImg8bit.png"))
        ]
        encoding = "label_ids"
    elif dataset == "bdd100k":
        imgroot = root / "images" / split
        pairs = [
            (p, root / "labels" / split / (p.stem + "_train_id.png"))
            for p in sorted(imgroot.rglob("*.jpg"))
        ]
        encoding = "train_ids"
    elif dataset == "mapillary":
        base = root / ("validation" if split == "val" else "training")
        pairs = [
            (p, base / "v1.2/labels" / (p.stem + ".png"))
            for p in sorted((base / "images").glob("*.jpg"))
        ]
        if pairs and not pairs[0][1].exists():
            pairs = [(p, base / "labels" / (p.stem + ".png")) for p, _ in pairs]
        encoding = "mapillary"
    else:
        raise ValueError(dataset)
    if not pairs:
        raise ValueError(f"No {dataset} images found in {root}")
    records = []
    for image, mask in pairs:
        if not mask.is_file():
            raise FileNotFoundError(mask)
        records.append(
            dict(
                image=str(image),
                mask=str(mask),
                dataset=dataset,
                encoding=encoding,
                id=image.stem,
            )
        )
    return records
