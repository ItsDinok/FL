"""
fetch_data.py — download and prepare every dataset the experiments use.

    python -m tools.fetch_data                     # everything not on disk
    python -m tools.fetch_data --only pacs eurosat
    python -m tools.fetch_data --probe             # which hosts answer

On the cluster, `sbatch slurm/fetch.sh` runs this inside the container
after installing the extra packages it needs.

Anything already on disk is skipped without touching the network, so it is
safe to rerun after a partial failure. Downloads are retried, and checked
against their published checksums where one exists. At the end every
requested dataset is loaded through the registry to prove it is usable;
the exit status is 1 if any is still missing.

Where each dataset comes from:
    cifar10, cifar100      torchvision (cs.toronto.edu)
    eurosat                Hugging Face mirror (torchgeo/eurosat)
    pathmnist, dermamnist,
    bloodmnist             Hugging Face mirror (albertvillanova/medmnist-v2),
                           then Zenodo; checked against medmnist's MD5s
    tinyimagenet           cs231n.stanford.edu; val/ is reorganised into
                           class folders for ImageFolder
    cifar100c              Zenodo record 3555552 only. If this machine cannot
                           reach Zenodo, download CIFAR-100-C.tar elsewhere,
                           copy it into data/ and rerun: it is checked and
                           unpacked without touching the network
    pacs                   Hugging Face (flwrlabs/pacs: one parquet file,
                           unpacked to <domain>/<class>/ image folders),
                           falling back to DomainBed's Google Drive zip

Extra packages: medmnist for the MedMNIST sets, pyarrow for PACS, and
gdown only for the PACS fallback.
"""

import argparse
import hashlib
import json
import os
import shutil
import socket
import tarfile
import time
import urllib.error
import urllib.request
import zipfile

DATA = os.environ.get("FL_DATA_ROOT", "./data")
TIMEOUT = 30
RETRIES = 3
UA = {"User-Agent": "Mozilla/5.0"}

TINYIMAGENET_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
TINYIMAGENET_MD5 = "90528d7ca1a48142e341f4ef8d21d0de"
CIFAR100C_URL = ("https://zenodo.org/records/3555552/files/"
                 "CIFAR-100-C.tar?download=1")
CIFAR100C_MD5 = "11f0ed0f1191edbf9fa23466ae6021d3"
PACS_PARQUET_URL = ("https://huggingface.co/datasets/flwrlabs/pacs/resolve/"
                    "main/data/train-00000-of-00001.parquet")
PACS_GDRIVE_ID = "1JFr8f805nMUelQWWmfnJR3y4_SYoN5Pd"    # DomainBed's copy
PACS_DOMAINS = ("photo", "art_painting", "cartoon", "sketch")
PACS_CLASSES = ("dog", "elephant", "giraffe", "guitar", "horse", "house",
                "person")


# ── helpers ─────────────────────────────────────────────────────────────
def reachable(url, timeout=TIMEOUT):
    """True if the host answers at all."""
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 400
    except (urllib.error.URLError, socket.timeout, OSError):
        return False


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_once(url, dest, label):
    """True on success, False on a failure worth retrying, None on one that
    is not (the server says the file does not exist or is forbidden)."""
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r, \
                open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done, next_report = 0, 10
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                # at most one line per 10%, so the Slurm log stays readable
                pct = 100 * done // total if total else 0
                if pct >= next_report:
                    print(f"    {label}: {pct // 10 * 10}% "
                          f"({done >> 20}/{total >> 20} MB)", flush=True)
                    next_report = pct // 10 * 10 + 10
        os.replace(tmp, dest)
        return True
    except Exception as e:
        print(f"    failed: {type(e).__name__}: {e}")
        if os.path.exists(tmp):
            os.remove(tmp)
        code = getattr(e, "code", None)
        if isinstance(code, int) and 400 <= code < 500 and code != 429:
            return None
        return False


def download(url, dest, label, md5=None):
    """Stream url to dest, retrying, and verify md5 if given."""
    for attempt in range(1, RETRIES + 1):
        ok = _download_once(url, dest, label)
        if ok is None:
            return False
        if ok:
            if md5 is None or md5sum(dest) == md5:
                return True
            print("    checksum mismatch; discarding the file")
            os.remove(dest)
        if attempt < RETRIES:
            print(f"    retrying in {10 * attempt}s "
                  f"(attempt {attempt + 1} of {RETRIES})")
            time.sleep(10 * attempt)
    return False


def obtain(url, dest, label, md5=None):
    """Use a copy already at dest if it checks out, else download it."""
    if os.path.exists(dest):
        if md5 is None or md5sum(dest) == md5:
            print(f"    using the {os.path.basename(dest)} already in "
                  f"{os.path.dirname(dest) or '.'}/")
            return True
        print(f"    {os.path.basename(dest)} is there but its checksum is "
              "wrong; downloading again")
        os.remove(dest)
    return download(url, dest, label, md5=md5)


def extract(path, into):
    print(f"    extracting {os.path.basename(path)} ...", flush=True)
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            z.extractall(into)
    else:
        with tarfile.open(path) as t:
            try:
                t.extractall(into, filter="data")   # refuses unsafe paths
            except TypeError:                       # Python < 3.11.4
                t.extractall(into)
    os.remove(path)


def size_of(path):
    if not os.path.exists(path):
        return "-"
    if os.path.isfile(path):
        return f"{os.path.getsize(path) >> 20} MB"
    total = sum(os.path.getsize(os.path.join(r, f))
                for r, _, fs in os.walk(path) for f in fs)
    return f"{total >> 20} MB"


def move_aside(path):
    """A half-finished folder would be mistaken for data; keep it, renamed."""
    if os.path.exists(path):
        old = path + ".incomplete"
        shutil.rmtree(old, ignore_errors=True)
        os.replace(path, old)
        print(f"    moved an incomplete {os.path.basename(path)}/ to {old}")


# ── per-dataset handlers: each returns (ok, hint for fetching by hand) ──
def via_registry(name):
    """torchvision datasets, EuroSAT and MedMNIST: the dataset registry
    knows how to fetch each (fcl/datasets.py)."""
    def fetch():
        from fcl.datasets import get_dataset
        get_dataset(name).ensure()
        return True, None
    return fetch


def fetch_tinyimagenet():
    root = os.path.join(DATA, "tiny-imagenet-200")
    if not os.path.isdir(os.path.join(root, "train")):
        z = os.path.join(DATA, "tiny-imagenet-200.zip")
        if not obtain(TINYIMAGENET_URL, z, "tiny-imagenet",
                      md5=TINYIMAGENET_MD5):
            return False, TINYIMAGENET_URL
        extract(z, DATA)

    # val/ ships flat with an annotations file; ImageFolder needs class dirs
    val = os.path.join(root, "val")
    ann = os.path.join(val, "val_annotations.txt")
    if os.path.isfile(ann) and os.path.isdir(os.path.join(val, "images")):
        print("    reorganising val/ into class folders")
        with open(ann) as f:
            pairs = [line.split("\t")[:2] for line in f if line.strip()]
        for fname, cls in pairs:
            d = os.path.join(val, cls)
            os.makedirs(d, exist_ok=True)
            src = os.path.join(val, "images", fname)
            if os.path.exists(src):
                shutil.move(src, os.path.join(d, fname))
        shutil.rmtree(os.path.join(val, "images"), ignore_errors=True)
        os.remove(ann)
        print(f"    reorganised {len(pairs)} validation images")
    return True, None


def fetch_cifar100c():
    tar = os.path.join(DATA, "CIFAR-100-C.tar")
    if not obtain(CIFAR100C_URL, tar, "CIFAR-100-C", md5=CIFAR100C_MD5):
        return False, CIFAR100C_URL
    move_aside(os.path.join(DATA, "CIFAR-100-C"))
    extract(tar, DATA)
    return True, None


def _pacs_label_names(parquet_path):
    """Class names as Hugging Face recorded them in the file's schema."""
    import pyarrow.parquet as pq
    try:
        meta = pq.read_schema(parquet_path).metadata or {}
        info = json.loads(meta[b"huggingface"])
        return list(info["info"]["features"]["label"]["names"])
    except Exception:
        return None


def _pacs_from_huggingface(final):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        print("    pyarrow is not installed; skipping the Hugging Face copy")
        return False
    print("    source: Hugging Face (flwrlabs/pacs)")
    parquet = os.path.join(DATA, "pacs.parquet")
    if not obtain(PACS_PARQUET_URL, parquet, "PACS"):
        return False

    names = _pacs_label_names(parquet) or list(PACS_CLASSES)
    if sorted(names) != sorted(PACS_CLASSES):
        print(f"    unexpected class names {names}; not unpacking")
        return False
    table = pq.read_table(parquet, columns=["image", "domain", "label"])
    domains = table.column("domain").to_pylist()
    if set(domains) != set(PACS_DOMAINS):
        print(f"    unexpected domains {sorted(set(domains))}; not unpacking")
        return False

    # unpack to <domain>/<class>/<original file name>, the layout of the
    # original PACS release, via a temporary folder so an interrupted run
    # never looks finished
    tmp = final + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    labels = table.column("label").to_pylist()
    images = table.column("image").to_pylist()
    for i, (img, dom, lab) in enumerate(zip(images, domains, labels)):
        data = img["bytes"]
        ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        folder = os.path.join(tmp, dom, names[lab])
        os.makedirs(folder, exist_ok=True)
        stem = os.path.splitext(os.path.basename(img.get("path") or ""))[0]
        path = os.path.join(folder, (stem or f"{i:05d}") + ext)
        if os.path.exists(path):
            path = os.path.join(folder, f"{stem}_{i:05d}{ext}")
        with open(path, "wb") as f:
            f.write(data)
    os.replace(tmp, final)
    os.remove(parquet)
    print(f"    unpacked {len(labels)} images")
    return True


def _pacs_from_google_drive(final):
    try:
        import gdown
    except ImportError:
        print("    gdown is not installed; skipping Google Drive")
        return False
    print("    source: Google Drive (DomainBed's PACS.zip)")
    z = os.path.join(DATA, "PACS.zip")
    try:
        if not gdown.download(id=PACS_GDRIVE_ID, output=z, quiet=True):
            return False
    except Exception as e:
        print(f"    failed: {type(e).__name__}: {e}")
        return False
    extract(z, DATA)                     # the zip unpacks to kfold/
    kfold = os.path.join(DATA, "kfold")
    if not os.path.isdir(os.path.join(kfold, "photo")):
        print("    the zip did not contain kfold/photo")
        return False
    os.replace(kfold, final)
    return True


def fetch_pacs():
    final = os.path.join(DATA, "pacs")
    move_aside(final)
    if _pacs_from_huggingface(final) or _pacs_from_google_drive(final):
        return True, None
    return False, "https://huggingface.co/datasets/flwrlabs/pacs"


# ── what to fetch ───────────────────────────────────────────────────────
# name -> (handler, host to probe first; None = the handler tries several)
HANDLERS = {
    "cifar100": (via_registry("cifar100"), "https://www.cs.toronto.edu"),
    "cifar10": (via_registry("cifar10"), "https://www.cs.toronto.edu"),
    "eurosat": (via_registry("eurosat"), "https://huggingface.co"),
    "tinyimagenet": (fetch_tinyimagenet, "http://cs231n.stanford.edu"),
    "cifar100c": (fetch_cifar100c, "https://zenodo.org"),
    "pacs": (fetch_pacs, None),
    "pathmnist": (via_registry("pathmnist"), "https://huggingface.co"),
    "dermamnist": (via_registry("dermamnist"), "https://huggingface.co"),
    "bloodmnist": (via_registry("bloodmnist"), "https://huggingface.co"),
}

# a file copied into data/ by hand that the handler can finish from without
# the network, so an unreachable host is no reason to skip it
BROUGHT_IN = {"tinyimagenet": "tiny-imagenet-200.zip",
              "cifar100c": "CIFAR-100-C.tar",
              "pacs": "pacs.parquet"}

# what must exist under the data root for a dataset to count as fetched
ON_DISK = {"cifar100": "cifar-100-python",
           "cifar10": "cifar-10-batches-py",
           "eurosat": "eurosat/2750",
           "tinyimagenet": "tiny-imagenet-200/train",
           "cifar100c": "CIFAR-100-C/labels.npy",
           "pacs": "pacs/photo",
           "pathmnist": "pathmnist.npz",
           "dermamnist": "dermamnist.npz",
           "bloodmnist": "bloodmnist.npz"}

BY_HAND = {
    "cifar100": "put cifar-100-python.tar.gz from www.cs.toronto.edu/~kriz/ "
                "in data/ and rerun",
    "cifar10": "put cifar-10-python.tar.gz from www.cs.toronto.edu/~kriz/ "
               "in data/ and rerun",
    "eurosat": "unzip EuroSAT.zip from huggingface.co/datasets/torchgeo/"
               "eurosat into data/eurosat/ (giving data/eurosat/2750/)",
    "tinyimagenet": f"put {os.path.basename(TINYIMAGENET_URL)} from "
                    "cs231n.stanford.edu in data/ and rerun (the rerun "
                    "unzips it and fixes val/)",
    "cifar100c": "download CIFAR-100-C.tar (2.9 GB) from zenodo.org/records/"
                 "3555552 on a machine that reaches Zenodo, copy it into "
                 "data/ and rerun",
    "pacs": "put data/train-00000-of-00001.parquet from huggingface.co/"
            "datasets/flwrlabs/pacs in data/ as pacs.parquet and rerun",
    "pathmnist": "copy pathmnist.npz from huggingface.co/datasets/albertvillanova/"
                 "medmnist-v2 (data/) or zenodo.org/records/10519652 into "
                 "data/ and rerun",
    "dermamnist": "copy dermamnist.npz from huggingface.co/datasets/albertvillanova/"
                  "medmnist-v2 (data/) or zenodo.org/records/10519652 into "
                  "data/ and rerun",
    "bloodmnist": "copy bloodmnist.npz from huggingface.co/datasets/albertvillanova/"
                  "medmnist-v2 (data/) or zenodo.org/records/10519652 into "
                  "data/ and rerun",
}


def present(name):
    if name == "tinyimagenet":   # val/ must also have been reorganised
        ann = os.path.join(DATA, "tiny-imagenet-200", "val",
                           "val_annotations.txt")
        if os.path.exists(ann):
            return False
    return os.path.exists(os.path.join(DATA, ON_DISK[name]))


def verify(name):
    """Load the dataset the way the experiments will, and describe it."""
    from fcl.datasets import get_dataset, CIFAR100C_CORRUPTIONS
    spec = get_dataset(name)
    if name == "cifar100c":
        import numpy as np
        root = os.path.join(DATA, "CIFAR-100-C")
        missing = [c for c in CIFAR100C_CORRUPTIONS
                   if not os.path.exists(os.path.join(root, f"{c}.npy"))]
        if missing:
            raise FileNotFoundError(f"missing {', '.join(missing)}")
        n = len(np.load(os.path.join(root, "labels.npy"), mmap_mode="r"))
        return f"{len(CIFAR100C_CORRUPTIONS)} corruptions x {n} images"
    if spec.native_domains:
        counts = [(d, len(spec.build(train=True, domain=d)))
                  for d in spec.native_domains]
        return ", ".join(f"{d} {n}" for d, n in counts)
    train, test = spec.build(train=True), spec.build(train=False)
    return f"{len(train)} train / {len(test)} test"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(HANDLERS),
                    metavar="NAME", help=", ".join(HANDLERS))
    ap.add_argument("--probe", action="store_true",
                    help="report which hosts answer, then stop")
    args = ap.parse_args(argv)
    names = args.only or list(HANDLERS)
    os.makedirs(DATA, exist_ok=True)
    print(f"data root: {os.path.abspath(DATA)}\n", flush=True)

    if args.probe:
        hosts = {HANDLERS[n][1] or "https://huggingface.co" for n in names}
        for h in sorted(hosts):
            print(f"  {h:<32} {'OK' if reachable(h) else 'UNREACHABLE'}")
        return 0

    for name in names:
        if present(name):
            continue
        handler, host = HANDLERS[name]
        print(f"=== {name} ===", flush=True)
        brought_in = name in BROUGHT_IN and \
            os.path.exists(os.path.join(DATA, BROUGHT_IN[name]))
        if host and not brought_in and not reachable(host):
            print(f"    {host} is unreachable from this node\n")
            continue
        try:
            handler()
        except (Exception, SystemExit) as e:   # SystemExit: missing package
            print(f"    failed: {type(e).__name__}: {e}")
        print()

    print("=== check: every dataset loads ===", flush=True)
    missing = []
    for name in names:
        top = os.path.join(DATA, ON_DISK[name].split("/")[0])
        try:
            if not present(name):
                raise FileNotFoundError("not on disk")
            desc = verify(name)
            print(f"  {name:<13} ready    {size_of(top):>9}   {desc}")
        except (Exception, SystemExit) as e:
            missing.append(name)
            print(f"  {name:<13} MISSING  {type(e).__name__}: {e}")

    if missing:
        print("\nStill missing. To fetch by hand:")
        for name in missing:
            print(f"  {name:<13} {BY_HAND[name]}")
        print("\nOr try from the login node, which often reaches more hosts "
              "than a compute node:\n"
              f"  python -m tools.fetch_data --only {' '.join(missing)}")
        return 1
    print(f"\nAll {len(names)} datasets ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
