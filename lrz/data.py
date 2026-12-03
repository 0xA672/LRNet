"""Data layer: few-label CIFAR splits, dual-view augmentation, synthetic dataset.

Unlabeled samples are used only for teacher soft targets (KD) and for
weak-view pseudo-labels / strong-view consistency (FixMatch).

Reference: Sohn et al., *FixMatch*, NeurIPS 2020, arXiv:2001.07685.
"""
from __future__ import annotations

import colorsys
import random
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler
import torchvision.transforms.functional as TF

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def _to_pil(img):
    return Image.fromarray(img) if isinstance(img, np.ndarray) else img


class WeakAug:
    """Flip-and-shift weak view (FixMatch). Eval mode only normalizes."""

    def __init__(self, size: int = 32, pad: int = 4, eval_mode: bool = False,
                 mean=CIFAR_MEAN, std=CIFAR_STD):
        self.size, self.pad, self.eval_mode = size, pad, eval_mode
        self.mean, self.std = mean, std

    def _crop(self, img: Image.Image) -> Image.Image:
        if self.eval_mode or self.pad == 0:
            return img
        img = TF.pad(img, [self.pad] * 4)
        x = random.randint(0, 2 * self.pad)
        y = random.randint(0, 2 * self.pad)
        return TF.crop(img, y, x, self.size, self.size)

    def __call__(self, img) -> torch.Tensor:
        img = self._crop(_to_pil(img))
        if not self.eval_mode and random.random() < 0.5:
            img = TF.hflip(img)
        return TF.normalize(TF.to_tensor(img), self.mean, self.std)


class StrongAug(WeakAug):
    """Weak view plus two random strong distortions and Cutout (FixMatch strong view)."""

    def __init__(self, *args, cutout: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        self.cutout = cutout

    @staticmethod
    def _ops():
        return [
            lambda im: TF.adjust_brightness(im, random.uniform(0.5, 1.5)),
            lambda im: TF.adjust_contrast(im, random.uniform(0.5, 1.5)),
            lambda im: TF.adjust_saturation(im, random.uniform(0.4, 1.6)),
            lambda im: TF.adjust_hue(im, random.uniform(-0.15, 0.15)),
            lambda im: TF.to_grayscale(im, num_output_channels=3),
            lambda im: ImageOps.solarize(im, threshold=random.randint(32, 160)),
            lambda im: im.rotate(random.uniform(-15, 15), resample=Image.BILINEAR),
            lambda im: ImageOps.posterize(im, bits=random.randint(4, 7)),
        ]

    def __call__(self, img) -> torch.Tensor:
        img = self._crop(_to_pil(img))
        if not self.eval_mode and random.random() < 0.5:
            img = TF.hflip(img)
        if not self.eval_mode:
            for op in random.sample(self._ops(), k=2):
                try:
                    img = op(img)
                except Exception:
                    pass
            if img.mode != "RGB":
                img = img.convert("RGB")
        t = TF.normalize(TF.to_tensor(img), self.mean, self.std)
        if not self.eval_mode and self.cutout > 0:
            _, h, w = t.shape
            y, x = random.randint(0, h), random.randint(0, w)
            y1, y2 = max(0, y - self.cutout // 2), min(h, y + self.cutout // 2)
            x1, x2 = max(0, x - self.cutout // 2), min(w, x + self.cutout // 2)
            t = t.clone()
            t[:, y1:y2, x1:x2] = 0.0
        return t


class SemiDataset(Dataset):
    """Indices ``0..n_labeled-1`` are labeled; the rest are unlabeled."""

    def __init__(self, images, labels, labeled_idx, unlabeled_idx,
                 weak: WeakAug, strong: StrongAug):
        self.labeled_idx = list(map(int, labeled_idx))
        self.unlabeled_idx = list(map(int, unlabeled_idx))
        self.items = (
            [(images[i], int(labels[i]), 1) for i in self.labeled_idx]
            + [(images[i], int(labels[i]), 0) for i in self.unlabeled_idx]
        )
        self.weak, self.strong = weak, strong
        self.n_labeled = len(self.labeled_idx)
        self.n_total = len(self.items)

    def __len__(self):
        return self.n_total

    def __getitem__(self, idx):
        img, y, flag = self.items[idx]
        return self.weak(img), self.strong(img), y, flag


class PlainDataset(Dataset):
    def __init__(self, images, labels, transform: WeakAug):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i]), int(self.labels[i])


class SemiSampler(Sampler):
    """Compose batches with exactly ``n_labeled_per_batch`` labeled samples.

    Two modes:

    * Semi-supervised: ``k`` labeled indices from ``[0, n_labeled)`` plus
      ``bs - k`` unlabeled indices from ``[n_labeled, n_total)``.
    * Purely supervised (``n_unlabeled <= 0``): every batch is drawn from the
      labeled pool only, cycling with repetition when ``n_labeled < bs``. No
      out-of-range index is ever produced in this branch.
    """

    def __init__(self, n_labeled: int, n_total: int, batch_size: int,
                 n_labeled_per_batch: int, seed: int = 42):
        self.n_lab = int(n_labeled)
        self.n_unl = int(n_total - n_labeled)
        self.bs = int(batch_size)
        if self.n_lab <= 0:
            raise ValueError("SemiSampler requires at least one labeled sample")
        if self.n_unl < 0:
            raise ValueError("n_total must be >= n_labeled")
        self.k = min(int(n_labeled_per_batch), self.bs)
        self.pure_supervised = self.n_unl <= 0
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, e: int):
        self.epoch = e

    def _num_batches(self) -> int:
        return max(1, (self.n_lab + self.n_unl) // self.bs)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        lab = rng.permutation(self.n_lab)
        unl = (self.n_lab + rng.permutation(self.n_unl)
               if self.n_unl > 0 else np.empty(0, dtype=np.int64))
        k = self.bs if self.pure_supervised else min(self.k, self.n_lab, self.bs)
        lp = up = 0
        for _ in range(self._num_batches()):
            take_l = k
            take_u = self.bs - take_l
            batch = [int(lab[(lp + i) % self.n_lab]) for i in range(take_l)]
            if take_u > 0:
                batch += [int(unl[(up + i) % self.n_unl]) for i in range(take_u)]
            lp += take_l
            up += take_u
            yield batch

    def __len__(self):
        return self._num_batches()


@dataclass
class DataBundle:
    train_loader: DataLoader
    test_loader: DataLoader
    num_classes: int
    n_labeled: int
    n_unlabeled: int
    labeled_idx: list
    weak_eval: WeakAug
    synthetic: bool


def stratified_split(labels, per_class: int, num_classes: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    lab, unl = [], []
    for c in range(num_classes):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        k = min(per_class, len(idx))
        lab.extend(idx[:k].tolist())
        unl.extend(idx[k:].tolist())
    rng.shuffle(lab)
    rng.shuffle(unl)
    return lab, unl


def make_synthetic(n: int, num_classes: int, size: int = 32, seed: int = 0):
    """Class-correlated colored stripes + noise; no download needed, loss converges offline."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    images = np.zeros((n, size, size, 3), dtype=np.uint8)
    labels = np.zeros(n, dtype=np.int64)
    for i in range(n):
        c = int(rng.integers(0, num_classes))
        angle = np.pi * c / num_classes
        freq = 0.12 + 0.045 * (c % 5)
        phase = rng.uniform(0, 2 * np.pi)
        stripe = np.sin(2 * np.pi * freq * (xx * np.cos(angle) + yy * np.sin(angle)) + phase)
        r, g, b = colorsys.hsv_to_rgb(c / num_classes, 0.85, 0.95)
        color = np.array([r, g, b], dtype=np.float32) * 255
        base = 128 + 0.55 * stripe[..., None] * color[None, None, :]
        noise = rng.normal(0, 10, (size, size, 3))
        images[i] = np.clip(base + noise, 0, 255).astype(np.uint8)
        labels[i] = c
    return images, labels


def _prepare_data(cfg: dict):
    d = cfg["data"]
    seed = cfg.get("seed", 42)
    name = d["dataset"].lower()
    size = int(d.get("image_size", 32))
    num_classes = 100 if name == "cifar100" else 10
    synthetic = name == "synthetic"

    if synthetic:
        n = int(d.get("synthetic_size", 512))
        images, labels = make_synthetic(n, num_classes, size, seed=seed)
        test_images, test_labels = make_synthetic(max(128, n // 4), num_classes, size, seed=seed + 1)
    else:
        from torchvision import datasets
        cls = datasets.CIFAR100 if name == "cifar100" else datasets.CIFAR10
        root = d.get("root", "./data")
        tr = cls(root, train=True, download=True)
        te = cls(root, train=False, download=True)
        images, labels = tr.data, np.asarray(tr.targets)
        test_images, test_labels = te.data, np.asarray(te.targets)

    per_class = int(d.get("labels_per_class", 25))
    lab_idx, unl_idx = stratified_split(labels, per_class, num_classes, seed=seed)
    return dict(images=images, labels=labels, test_images=test_images,
                test_labels=test_labels, num_classes=num_classes, size=size,
                seed=seed, synthetic=synthetic, labeled_idx=lab_idx,
                unlabeled_idx=unl_idx)


def get_loaders(cfg: dict) -> DataBundle:
    d = cfg["data"]
    p = _prepare_data(cfg)
    weak = WeakAug(size=p["size"], pad=4, eval_mode=False)
    strong = StrongAug(size=p["size"], pad=4, cutout=p["size"] // 4)
    weak_eval = WeakAug(size=p["size"], pad=4, eval_mode=True)

    train_ds = SemiDataset(p["images"], p["labels"], p["labeled_idx"],
                           p["unlabeled_idx"], weak, strong)
    test_ds = PlainDataset(p["test_images"], p["test_labels"], weak_eval)

    t = cfg["train"]
    sampler = SemiSampler(train_ds.n_labeled, len(train_ds), t["batch_size"],
                          t.get("labeled_batch", t["batch_size"] // 2), seed=p["seed"])
    train_loader = DataLoader(train_ds, batch_sampler=sampler,
                              num_workers=int(d.get("workers", 2)), pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False,
                             num_workers=int(d.get("workers", 2)), pin_memory=False)

    return DataBundle(train_loader, test_loader, p["num_classes"],
                      len(p["labeled_idx"]), len(p["unlabeled_idx"]),
                      p["labeled_idx"], weak_eval, p["synthetic"])


def get_supervised_loader(cfg: dict, batch_size: int | None = None) -> DataLoader:
    """Labeled-subset-only loader shared by teacher training, fine-tuning and PTQ calibration.

    The teacher never sees ground-truth labels of the unlabeled subset, so the
    few-label protocol is not leaked.
    """
    d = cfg["data"]
    p = _prepare_data(cfg)
    weak = WeakAug(size=p["size"], pad=4, eval_mode=False)
    ds = PlainDataset(
        [p["images"][i] for i in p["labeled_idx"]],
        [int(p["labels"][i]) for i in p["labeled_idx"]], weak)
    bs = batch_size or int(cfg["train"]["batch_size"])
    return DataLoader(ds, batch_size=bs, shuffle=True, drop_last=False,
                      num_workers=int(d.get("workers", 2)), pin_memory=False)
