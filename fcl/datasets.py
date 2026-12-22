"""
datasets.py — dataset registry.

Every dataset is described by a DatasetSpec, so scenarios and clients never
name a dataset directly. Adding a dataset means adding one entry here;
nothing else in the codebase changes.

    from fcl.datasets import get_dataset
    spec = get_dataset("cifar100")
    train = spec.build(train=True, transform=spec.train_transform())

Datasets that ship their own domains (PACS, CIFAR-100-C) expose them
through `native_domains`; the domain-incremental scenario uses those in
preference to synthetic corruptions, which is what makes the "real versus
synthetic shift" ablation a one-line config change.

    python -m fcl.datasets                       # list datasets
    python -m fcl.datasets --download cifar100   # fetch or verify one

The Slurm launcher calls --download once before starting clients, so they
never race on the same archive. To fetch every dataset up front, including
the ones this cannot download (PACS, Tiny ImageNet, CIFAR-100-C), run
`sbatch slurm/fetch.sh`.
"""

import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder

DATA_ROOT = os.environ.get("FL_DATA_ROOT", "./data")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class DatasetSpec:
    name: str
    num_classes: int
    builder: Callable          # (root, train, transform, domain) -> Dataset
    class_names: list = field(default_factory=list)
    mean: list = field(default_factory=lambda: IMAGENET_MEAN)
    std: list = field(default_factory=lambda: IMAGENET_STD)
    image_size: int = 224
    native_domains: Optional[list] = None    # set for PACS-style datasets
    needs_manual_download: bool = False
    data_dir: Optional[str] = None           # folder under DATA_ROOT that a
                                             # manual download must create
    fetch: Optional[Callable] = None         # (root) -> None, for datasets
                                             # whose builder never downloads
    notes: str = ""

    # ── transforms ──────────────────────────────────────────────────
    def _transform(self, train: bool, corruption=None):
        """resize -> (flip) -> tensor -> (corruption) -> normalise."""
        steps = [transforms.Resize((self.image_size, self.image_size))]
        if train:
            steps.append(transforms.RandomHorizontalFlip())
        steps.append(transforms.ToTensor())
        if corruption is not None:
            steps.append(corruption)
        steps.append(transforms.Normalize(self.mean, self.std))
        return transforms.Compose(steps)

    def train_transform(self, corruption=None):
        return self._transform(True, corruption)

    def eval_transform(self, corruption=None):
        return self._transform(False, corruption)

    # ── access ──────────────────────────────────────────────────────
    def build(self, train: bool, transform=None, domain: str = None):
        """Returns a dataset exposing `.targets` as a list of int labels."""
        return self.builder(DATA_ROOT, train, transform, domain)

    def ensure(self):
        """Download or verify. Safe to call repeatedly."""
        if self.needs_manual_download:
            root = os.path.join(DATA_ROOT, self.data_dir or self.name)
            if not os.path.isdir(root):
                raise SystemExit(
                    f"{self.name} must be fetched manually into {root}.\n"
                    f"{self.notes}")
            print(f"  {self.name}: found at {os.path.abspath(root)}")
            return
        if self.fetch is not None:
            self.fetch(DATA_ROOT)
        for train in (True, False):
            ds = self.build(train, transform=None)
            print(f"  {self.name} {'train' if train else 'test':<5}: "
                  f"{len(ds)} images")


# ── builders ────────────────────────────────────────────────────────────
def _cifar(cls):
    def build(root, train, transform, domain=None):
        return cls(root, train=train, download=True, transform=transform)
    return build


def _imagefolder(subdir, split_dirs=("train", "val")):
    """ImageFolder laid out as <root>/<subdir>/[<domain>/]<split>/<class>/*"""
    def build(root, train, transform, domain=None):
        parts = [root, subdir]
        if domain is not None:
            parts.append(domain)
        parts.append(split_dirs[0] if train else split_dirs[1])
        ds = ImageFolder(os.path.join(*parts), transform=transform)
        ds.targets = [s[1] for s in ds.samples]
        return ds
    return build


def _pacs():
    """PACS: <root>/pacs/<domain>/<class>/*.jpg. There is no train/test
    split on disk and none is carved here, so train=True and train=False
    return the SAME images: evaluation on PACS currently scores images the
    clients may have trained on."""
    def build(root, train, transform, domain=None):
        path = os.path.join(root, "pacs", domain or "photo")
        ds = ImageFolder(path, transform=transform)
        ds.targets = [s[1] for s in ds.samples]
        return ds
    return build


# torchvision 0.19 downloads EuroSAT from DFKI, whose certificate fails;
# later torchvision releases switched to this Hugging Face mirror of the
# same zip (same checksum).
EUROSAT_URL = ("https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
               "c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip")
EUROSAT_MD5 = "c8fa014336c82ac7804f0398fcb19387"


def _eurosat_fetch(root):
    """Put the zip where torchvision looks (<root>/eurosat/2750), so its own
    download step finds the data and never contacts DFKI."""
    from torchvision.datasets.utils import download_and_extract_archive
    base = os.path.join(root, "eurosat")
    if not os.path.isdir(os.path.join(base, "2750")):
        download_and_extract_archive(EUROSAT_URL, download_root=base,
                                     md5=EUROSAT_MD5, remove_finished=True)


def _eurosat():
    """EuroSAT ships as a flat ImageFolder with no train/test split, so one
    is carved deterministically (80/20, fixed seed) to keep evaluation
    honest across runs."""
    def build(root, train, transform, domain=None):
        from torchvision.datasets import EuroSAT
        from torch.utils.data import Subset

        full = EuroSAT(root, download=True, transform=transform)
        targets = np.asarray([s[1] for s in full.samples])
        rng = np.random.default_rng(12345)
        keep = []
        for c in np.unique(targets):
            idx = rng.permutation(np.where(targets == c)[0])
            cut = int(0.8 * len(idx))
            keep += (idx[:cut] if train else idx[cut:]).tolist()
        keep.sort()
        ds = Subset(full, keep)
        ds.targets = [int(targets[i]) for i in keep]
        ds.classes = full.classes
        return ds
    return build


CIFAR100C_SEVERITY = 3
CIFAR100C_CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
    "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
    "brightness", "contrast", "elastic_transform", "pixelate",
    "jpeg_compression",
]


def _cifar100c():
    """CIFAR-100-C (Hendrycks & Dietterich): corruptions arrive as .npy
    arrays of 50,000 images, five severities of 10,000 each, sharing
    CIFAR-100's test labels.

    `domain` selects the corruption; severity is fixed by
    CIFAR100C_SEVERITY. Training data is clean CIFAR-100, since the
    benchmark only provides corrupted *test* images, so this spec measures
    robustness rather than training through shift. Use the synthetic
    corruptions in scenarios.py for the latter.
    """
    def build(root, train, transform, domain=None):
        from torch.utils.data import Dataset
        from PIL import Image

        if train or domain in (None, "clean"):
            return CIFAR100(root, train=train, download=True,
                            transform=transform)

        base = os.path.join(root, "CIFAR-100-C")
        arr = np.load(os.path.join(base, f"{domain}.npy"))
        labels = np.load(os.path.join(base, "labels.npy"))
        s = max(1, min(5, CIFAR100C_SEVERITY))
        lo, hi = (s - 1) * 10000, s * 10000

        class _C(Dataset):
            def __init__(self):
                self.data = arr[lo:hi]
                self.targets = labels[lo:hi].astype(int).tolist()
                self.transform = transform

            def __len__(self):
                return len(self.targets)

            def __getitem__(self, i):
                img = Image.fromarray(self.data[i])
                if self.transform is not None:
                    img = self.transform(img)
                return img, self.targets[i]

        return _C()
    return build


def _import_medmnist():
    try:
        import medmnist
        return medmnist
    except ImportError:
        raise SystemExit("medmnist is not installed. It is in "
                         "requirements.txt; rebuild the image, or "
                         "`pip install --user medmnist` as a stopgap.")


def _medmnist(flag, n_classes):
    """MedMNIST v2: medical imaging, far outside ImageNet's distribution,
    which is precisely why it is useful for the pretraining ablation.
    28x28 images, upscaled by the usual transform pipeline. The builder
    never downloads (each client calls it several times); `ensure()` does
    that once via _medmnist_fetch."""
    def build(root, train, transform, domain=None):
        medmnist = _import_medmnist()
        from torch.utils.data import Dataset

        info = medmnist.INFO[flag]
        cls = getattr(medmnist, info["python_class"])
        inner = cls(split="train" if train else "test", root=root,
                    download=False, transform=transform, as_rgb=True)

        class _Flat(Dataset):
            """MedMNIST yields labels of shape (1,); cross-entropy needs a
            scalar per sample, so squeeze on the way out."""

            def __init__(self):
                self.inner = inner
                self.targets = [int(x) for x in inner.labels.reshape(-1)]
                self.classes = [info["label"][str(i)]
                                for i in range(n_classes)]

            def __len__(self):
                return len(self.targets)

            def __getitem__(self, i):
                img, _ = self.inner[i]
                return img, self.targets[i]

        return _Flat()
    return build


# MedMNIST's own downloader uses Zenodo, which some clusters cannot reach.
# This Hugging Face mirror holds the same files. Either way the download is
# checked against the MD5 that medmnist publishes, so a copy that differs
# from the official one is rejected.
MEDMNIST_MIRROR = ("https://huggingface.co/datasets/albertvillanova/"
                   "medmnist-v2/resolve/main/data/{flag}.npz")


def _medmnist_fetch(flag):
    def fetch(root):
        import socket
        from torchvision.datasets.utils import check_integrity, download_url
        medmnist = _import_medmnist()
        info = medmnist.INFO[flag]
        path = os.path.join(root, f"{flag}.npz")
        os.makedirs(root, exist_ok=True)
        old_timeout = socket.getdefaulttimeout()
        socket.setdefaulttimeout(60)      # an unreachable host fails, not hangs
        try:
            if not check_integrity(path, info["MD5"]):
                try:
                    download_url(MEDMNIST_MIRROR.format(flag=flag), root,
                                 filename=f"{flag}.npz", md5=info["MD5"])
                except Exception as e:
                    print(f"  {flag}: mirror failed ({e}); trying Zenodo")
                    if os.path.exists(path):
                        os.remove(path)       # never leave a bad copy behind
            cls = getattr(medmnist, info["python_class"])
            for split in ("train", "test"):  # Zenodo, only if still missing
                cls(split=split, root=root, download=True, as_rgb=True)
        finally:
            socket.setdefaulttimeout(old_timeout)
    return fetch


# ── registry ────────────────────────────────────────────────────────────
_REGISTRY = {}


def register(spec: DatasetSpec):
    _REGISTRY[spec.name] = spec
    return spec


register(DatasetSpec(
    name="cifar100", num_classes=100, builder=_cifar(CIFAR100),
    notes="Primary benchmark. Adequate headroom under a pretrained ViT."))

register(DatasetSpec(
    name="cifar10", num_classes=10, builder=_cifar(CIFAR10),
    notes="Retained for the historical DIL runs; pretrained ceiling is "
          "too high for new work."))

register(DatasetSpec(
    name="tinyimagenet", num_classes=200,
    builder=_imagefolder("tiny-imagenet-200"),
    needs_manual_download=True, data_dir="tiny-imagenet-200",
    notes="Fetch with: sbatch slurm/fetch.sh --only tinyimagenet (it also "
          "reorganises val/ into class folders)."))

register(DatasetSpec(
    name="pacs", num_classes=7, builder=_pacs(),
    native_domains=["photo", "art_painting", "cartoon", "sketch"],
    needs_manual_download=True,
    notes="Four real domains, 7 classes, ~10k images. The cheap answer to "
          "the objection that synthetic corruptions are not domain shift. "
          "Fetch with: sbatch slurm/fetch.sh --only pacs"))

register(DatasetSpec(
    name="eurosat", num_classes=10, builder=_eurosat(),
    fetch=_eurosat_fetch,
    mean=[0.344, 0.380, 0.408], std=[0.203, 0.137, 0.115],
    notes="Satellite imagery, auto-downloaded. ImageNet pretraining "
          "transfers poorly here, which is the point: it tests whether the "
          "findings are properties of FCL or of a backbone that already "
          "knows the classes. 27k images, deterministic 80/20 split."))

register(DatasetSpec(
    name="cifar100c", num_classes=100, builder=_cifar100c(),
    native_domains=["clean"] + CIFAR100C_CORRUPTIONS,
    needs_manual_download=True, data_dir="CIFAR-100-C",
    notes="Standard corruption benchmark (Hendrycks & Dietterich 2019). "
          "Fetch with: sbatch slurm/fetch.sh --only cifar100c, or extract "
          "CIFAR-100-C.tar from https://zenodo.org/records/3555552 so that "
          "<root>/CIFAR-100-C/*.npy exists. Corruptions apply to "
          "evaluation only."))

register(DatasetSpec(
    name="pathmnist", num_classes=9, builder=_medmnist("pathmnist", 9),
    fetch=_medmnist_fetch("pathmnist"),
    notes="MedMNIST: 107k colon histology patches, 9 tissue classes. The "
          "pretraining ablation: a domain ImageNet knows nothing about."))

register(DatasetSpec(
    name="dermamnist", num_classes=7, builder=_medmnist("dermamnist", 7),
    fetch=_medmnist_fetch("dermamnist"),
    notes="MedMNIST: 10k dermatoscopic images, 7 lesion classes. Smaller "
          "and more imbalanced than pathmnist, so a useful second point "
          "for the class-migration scenario."))

register(DatasetSpec(
    name="bloodmnist", num_classes=8, builder=_medmnist("bloodmnist", 8),
    fetch=_medmnist_fetch("bloodmnist"),
    notes="MedMNIST: 17k blood cell microscopy images, 8 classes. Well "
          "balanced, quick to train, good for rapid ablations."))


def get_dataset(name: str) -> DatasetSpec:
    if name not in _REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; "
                       f"available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available() -> list:
    return sorted(_REGISTRY)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--download", nargs="*", default=None, metavar="NAME",
                    help="datasets to fetch or verify (no names: every "
                         "auto-downloadable one)")
    args = ap.parse_args(argv)

    if args.download is None:
        print(f"data root: {os.path.abspath(DATA_ROOT)}\n")
        for n in available():
            s = get_dataset(n)
            dom = (f", {len(s.native_domains)} native domains"
                   if s.native_domains else "")
            man = "  [manual download]" if s.needs_manual_download else ""
            print(f"  {n:<14} {s.num_classes:>4} classes{dom}{man}")
            if s.notes:
                print(f"                 {s.notes}")
        return

    names = args.download or [n for n in available()
                              if not get_dataset(n).needs_manual_download]
    os.makedirs(DATA_ROOT, exist_ok=True)
    for n in names:
        get_dataset(n).ensure()
    print("done.")


if __name__ == "__main__":
    main()
