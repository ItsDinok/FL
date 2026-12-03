"""
fetch_data.py — download and prepare every reachable dataset.

Everything goes through urllib, so it works without wget or curl.
Datasets already on disk are skipped without touching the network.
Compute nodes reach only some hosts, so each download is preceded by a
short reachability probe and an unreachable host is reported rather than
retried until the job times out.

    python -m tools.fetch_data              # fetch everything reachable
    python -m tools.fetch_data --probe      # reachability only, no fetch
    python -m tools.fetch_data --only cifar100 tinyimagenet

Anything unreachable from a compute node can be fetched on the login
node (which usually has wider access) or locally and copied up; the
summary prints the exact command for each. On the cluster, slurm/fetch.sh
runs this inside the container.
"""

import argparse
import os
import shutil
import socket
import tarfile
import urllib.error
import urllib.request
import zipfile

DATA = os.environ.get("FL_DATA_ROOT", "./data")
TIMEOUT = 20
UA = {"User-Agent": "Mozilla/5.0"}


# ── helpers ─────────────────────────────────────────────────────────────
def reachable(url, timeout=TIMEOUT):
    """True if the host answers. Uses a HEAD-ish GET since some hosts
    reject HEAD outright."""
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return 200 <= r.status < 400
    except (urllib.error.URLError, socket.timeout, OSError):
        return False


def download(url, dest, label):
    """Stream to disk with progress. Returns True on success."""
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r, \
                open(tmp, "wb") as f:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if total:
                    pct = 100 * done / total
                    print(f"\r    {label}: {pct:5.1f}% "
                          f"({done >> 20}/{total >> 20} MB)",
                          end="", flush=True)
        print()
        os.replace(tmp, dest)
        return True
    except Exception as e:
        print(f"\n    FAILED: {type(e).__name__}: {e}")
        if os.path.exists(tmp):
            os.remove(tmp)
        return False


def extract(path, into):
    print(f"    extracting {os.path.basename(path)} ...")
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            z.extractall(into)
    else:
        with tarfile.open(path) as t:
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


# ── per-dataset handlers ────────────────────────────────────────────────
def fetch_via_registry(name):
    """CIFAR-10, CIFAR-100 and EuroSAT come through torchvision, and the
    MedMNIST sets through the medmnist package; the dataset registry
    knows how to fetch each."""
    from fcl.datasets import get_dataset
    get_dataset(name).ensure()
    return True, None


def fetch_tinyimagenet():
    root = os.path.join(DATA, "tiny-imagenet-200")
    if os.path.isdir(os.path.join(root, "train")):
        print("    already present")
    else:
        url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
        if not reachable(url):
            return False, url
        z = os.path.join(DATA, "tiny-imagenet-200.zip")
        if not download(url, z, "tiny-imagenet"):
            return False, url
        extract(z, DATA)

    # val/ ships flat with an annotations file; ImageFolder needs class dirs
    val = os.path.join(root, "val")
    ann = os.path.join(val, "val_annotations.txt")
    if os.path.isfile(ann) and os.path.isdir(os.path.join(val, "images")):
        print("    reorganising val/ into class subdirectories")
        with open(ann) as f:
            pairs = [l.split("\t")[:2] for l in f]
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
    root = os.path.join(DATA, "CIFAR-100-C")
    if os.path.isfile(os.path.join(root, "labels.npy")):
        print("    already present")
        return True, None
    url = "https://zenodo.org/record/3555552/files/CIFAR-100-C.tar"
    if not reachable(url):
        return False, url
    tar = os.path.join(DATA, "CIFAR-100-C.tar")
    if not download(url, tar, "CIFAR-100-C"):
        return False, url
    extract(tar, DATA)
    return True, None


def check_pacs():
    if os.path.isdir(os.path.join(DATA, "pacs", "photo")):
        print("    already present")
        return True, None
    return False, "https://drive.google.com (manual)"


# ── main ────────────────────────────────────────────────────────────────
def registry(name):
    return lambda: fetch_via_registry(name)


HANDLERS = [
    ("cifar100", registry("cifar100"), "https://www.cs.toronto.edu"),
    ("cifar10", registry("cifar10"), "https://www.cs.toronto.edu"),
    ("eurosat", registry("eurosat"), "https://madm.dfki.de"),
    ("tinyimagenet", fetch_tinyimagenet,
     "http://cs231n.stanford.edu"),
    ("cifar100c", fetch_cifar100c,
     "https://zenodo.org"),
    ("pacs", check_pacs, "https://drive.google.com"),
    ("pathmnist", registry("pathmnist"), "https://zenodo.org"),
    ("dermamnist", registry("dermamnist"), "https://zenodo.org"),
    ("bloodmnist", registry("bloodmnist"), "https://zenodo.org"),
]

# where each dataset lives under the data root once fetched
ON_DISK = {"cifar100": "cifar-100-python",
           "cifar10": "cifar-10-batches-py",
           "eurosat": "eurosat",
           "tinyimagenet": "tiny-imagenet-200/train",
           "cifar100c": "CIFAR-100-C/labels.npy",
           "pacs": "pacs/photo",
           "pathmnist": "pathmnist.npz",
           "dermamnist": "dermamnist.npz",
           "bloodmnist": "bloodmnist.npz"}


def present(name):
    if name == "tinyimagenet":   # val/ must also have been reorganised
        ann = os.path.join(DATA, "tiny-imagenet-200", "val",
                           "val_annotations.txt")
        if os.path.exists(ann):
            return False
    return os.path.exists(os.path.join(DATA, ON_DISK[name]))


MANUAL_HINT = {
    "pathmnist": "needs the medmnist package (in requirements.txt); "
                 "data comes from Zenodo",
    "dermamnist": "needs the medmnist package; data comes from Zenodo",
    "bloodmnist": "needs the medmnist package; data comes from Zenodo",
    "eurosat": "host madm.dfki.de appears to be down/blocked; "
               "consider pathmnist instead for the pretraining ablation",
    "tinyimagenet": "wget http://cs231n.stanford.edu/tiny-imagenet-200.zip "
                    "&& unzip -q tiny-imagenet-200.zip -d data/",
    "cifar100c": "wget https://zenodo.org/record/3555552/files/"
                 "CIFAR-100-C.tar && tar -xf CIFAR-100-C.tar -C data/",
    "pacs": "download from the PACS project page, then:\n"
            "        scp -r pacs <user>@<login node>:<path>/data/",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--probe", action="store_true",
                    help="report host reachability and exit")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these dataset names")
    args = ap.parse_args(argv)

    os.makedirs(DATA, exist_ok=True)
    print(f"data root: {os.path.abspath(DATA)}\n")

    todo = [h for h in HANDLERS
            if args.only is None or h[0] in args.only]
    done = [name for name, _, _ in todo if present(name)]

    print("=== host reachability ===")
    reach = {}
    for name, _, host in todo:
        if name in done and not args.probe:
            print(f"  {name:<14} {'(already on disk)':<32}")
            continue
        ok = reachable(host)
        reach[name] = ok
        print(f"  {name:<14} {host:<32} {'OK' if ok else 'UNREACHABLE'}")
    print()

    if args.probe:
        return

    failed = []
    for name, fn, host in todo:
        if name in done:
            continue
        print(f"=== {name} ===")
        if not reach[name] and name != "pacs":
            print("    host unreachable from this node, skipping")
            failed.append(name)
            print()
            continue
        try:
            ok, _ = fn()
        except (Exception, SystemExit) as e:   # SystemExit: missing package
            print(f"    ERROR: {type(e).__name__}: {e}")
            ok = False
        (done if ok else failed).append(name)
        print()

    print("=== summary ===")
    for name, _, _ in todo:
        top = ON_DISK[name].split("/")[0]
        mark = "ready" if name in done else "MISSING"
        print(f"  {name:<14} {mark:<9} {size_of(os.path.join(DATA, top))}")

    if failed:
        print("\n=== fetch these another way ===")
        print("Try the login node first; it usually has wider network "
              "access than compute nodes.\n")
        for name in failed:
            print(f"  {name}:\n        {MANUAL_HINT.get(name, '-')}")


if __name__ == "__main__":
    main()
