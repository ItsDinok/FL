"""
scenarios.py — continual-learning scenario builders.

A Scenario is the only thing the client talks to. Every scenario answers
the same questions:

    num_blocks                 how many training blocks
    block_name(b)              human label for logging
    partition(cid, n, b)       this client's train/val loaders for block b
    eval_units()               {unit -> loader} for retained-accuracy eval
    unit_mode                  "task" or "class", i.e. how analysis scores it

Scenarios compose with any DatasetSpec, so adding a dataset does not
require touching scenario code and vice versa. Three are provided:

    SplitScenario      class-incremental: disjoint class groups
    DomainScenario     domain-incremental: fixed labels, shifting inputs
                       (native domains if the dataset has them, else
                       synthetic corruptions)
    DirichletScenario  class migration: proportions resampled per block

    python -m fcl.scenarios --dataset cifar100 --scenario split
"""

import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, random_split

DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 32
NUM_WORKERS = 0          # keep 0 in containers (limited /dev/shm)


# ── synthetic corruptions, for datasets without native domains ──────────
class Identity:
    name = "clean"

    def __call__(self, x):
        return x


class Rotate90:
    """ViTs are not rotation invariant, and the positional embeddings make
    this a genuine representational shift."""
    name = "rotate_90"

    def __call__(self, x):
        return torch.rot90(x, k=1, dims=(-2, -1))


class ChannelPermute:
    """RGB -> BRG: destroys pretrained colour statistics, keeps structure."""
    name = "channel_permute"

    def __call__(self, x):
        return x[[2, 0, 1], :, :]


class GaussianNoise:
    name = "heavy_noise"

    def __init__(self, std=0.3):
        self.std = std

    def __call__(self, x):
        return (x + torch.randn_like(x) * self.std).clamp(0.0, 1.0)


CORRUPTIONS = [Identity(), Rotate90(), ChannelPermute(), GaussianNoise()]


class Scenario:
    """Interface. Subclasses set unit_mode and implement partition and
    eval_units."""
    unit_mode = "task"

    def __init__(self, spec, num_blocks, samples_per_client=4000,
                 eval_samples=1000, seed=DEFAULT_SEED,
                 batch_size=DEFAULT_BATCH_SIZE):
        self.spec = spec
        self.num_blocks = num_blocks
        self.samples_per_client = samples_per_client
        self.eval_samples = eval_samples
        self.num_classes = spec.num_classes
        self.seed = seed
        self.batch_size = batch_size

    def block_name(self, b):
        return f"block{b}"

    def unit_name(self, u):
        return f"task{u}"

    def partition(self, cid, num_clients, block):
        raise NotImplementedError

    def eval_units(self):
        raise NotImplementedError

    def describe(self):
        return (f"{type(self).__name__} on {self.spec.name}: "
                f"{self.num_blocks} blocks, "
                f"{self.num_classes} classes, mode={self.unit_mode}")

    # ── shared helpers ──────────────────────────────────────────────
    def _loader(self, dataset, shuffle):
        return DataLoader(dataset, batch_size=self.batch_size,
                          shuffle=shuffle, num_workers=NUM_WORKERS,
                          pin_memory=True)

    def _split_train_val(self, dataset, cid, block, val_fraction=0.1):
        n_val = int(len(dataset) * val_fraction)
        tr, va = random_split(
            dataset, [len(dataset) - n_val, n_val],
            generator=torch.Generator().manual_seed(
                self.seed + cid + block * 13))
        return self._loader(tr, True), self._loader(va, False)

    def _check(self, cid, num_clients, shard=None):
        if not 0 <= cid < num_clients:
            raise ValueError(f"cid {cid} outside [0, {num_clients - 1}]")
        if shard is not None and len(shard) < self.batch_size:
            raise ValueError(f"client {cid} got {len(shard)} samples; "
                             "check --clients")


# ── class-incremental ───────────────────────────────────────────────────
class SplitScenario(Scenario):
    """Disjoint class groups per block; one shared head, no task ID."""

    def _classes(self, block):
        order = np.random.default_rng(self.seed).permutation(self.num_classes)
        per = self.num_classes // self.num_blocks
        return order[block * per:(block + 1) * per].tolist()

    def block_name(self, b):
        cs = self._classes(b)
        return f"classes {cs[0]}..{cs[-1]}"

    def partition(self, cid, num_clients, block):
        self._check(cid, num_clients)
        full = self.spec.build(train=True,
                               transform=self.spec.train_transform())
        targets = np.asarray(full.targets)
        idx = np.where(np.isin(targets, self._classes(block)))[0]
        perm = np.random.default_rng(self.seed + block * 7).permutation(idx)
        size = len(perm) // num_clients
        shard = perm[cid * size:(cid + 1) * size].tolist()
        self._check(cid, num_clients, shard)
        return self._split_train_val(Subset(full, shard), cid, block)

    def eval_units(self):
        test = self.spec.build(train=False,
                               transform=self.spec.eval_transform())
        targets = np.asarray(test.targets)
        rng = np.random.default_rng(self.seed + 9999)
        per_class = max(1, self.eval_samples
                        // (self.num_classes // self.num_blocks))
        out = {}
        for b in range(self.num_blocks):
            idx = []
            for c in self._classes(b):
                pool = np.where(targets == c)[0]
                idx += rng.choice(pool, size=min(per_class, len(pool)),
                                  replace=False).tolist()
            out[b] = self._loader(Subset(test, idx), False)
        return out


# ── domain-incremental ──────────────────────────────────────────────────
class DomainScenario(Scenario):
    """Fixed label space, shifting inputs. Uses the dataset's native
    domains when it has them, otherwise synthetic corruptions. Every
    client trains domain d during block d (correlated drift)."""

    def __init__(self, spec, num_blocks=4, **kw):
        native = spec.native_domains
        if native:
            num_blocks = min(num_blocks, len(native))
        super().__init__(spec, num_blocks, **kw)
        self.native = native

    def _corruption(self, block):
        if self.native:
            return None
        c = CORRUPTIONS[block % len(CORRUPTIONS)]
        return None if isinstance(c, Identity) else c

    def _domain(self, block):
        return self.native[block] if self.native else None

    def block_name(self, b):
        return (self.native[b] if self.native
                else CORRUPTIONS[b % len(CORRUPTIONS)].name)

    def partition(self, cid, num_clients, block):
        self._check(cid, num_clients)
        full = self.spec.build(
            train=True,
            transform=self.spec.train_transform(self._corruption(block)),
            domain=self._domain(block))
        # same image shard across blocks, so only the inputs change
        perm = np.random.default_rng(self.seed).permutation(len(full))
        per = len(full) // num_clients
        size = min(self.samples_per_client, per)
        shard = perm[cid * per: cid * per + size].tolist()
        self._check(cid, num_clients, shard)
        return self._split_train_val(Subset(full, shard), cid, block)

    def eval_units(self):
        rng = np.random.default_rng(self.seed + 9999)
        out = {}
        for b in range(self.num_blocks):
            test = self.spec.build(
                train=False,
                transform=self.spec.eval_transform(self._corruption(b)),
                domain=self._domain(b))
            idx = rng.choice(len(test),
                             size=min(self.eval_samples, len(test)),
                             replace=False).tolist()
            out[b] = self._loader(Subset(test, idx), False)
        return out


# ── class migration ─────────────────────────────────────────────────────
class DirichletScenario(Scenario):
    """Each client independently resamples class proportions per block.
    Retained units are classes, so analysis runs in class mode."""
    unit_mode = "class"

    def __init__(self, spec, num_blocks=4, alpha=0.5, eval_per_class=25,
                 **kw):
        super().__init__(spec, num_blocks, **kw)
        self.alpha = alpha
        self.eval_per_class = eval_per_class

    def distribution(self, cid, block):
        rng = np.random.default_rng(self.seed + cid * 1000 + block * 7)
        return rng.dirichlet(self.alpha * np.ones(self.num_classes))

    def write_distribution(self, path, cid):
        """Per-block class proportions for one client. Class-mode scoring
        needs them to work out when each class stopped being trained.
        Deterministic, so safe to regenerate for an old run."""
        names = [self.unit_name(u) for u in range(self.num_classes)]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["block"] + [f"p_{n}" for n in names])
            for b in range(self.num_blocks):
                w.writerow([b] + [f"{v:.6f}"
                                  for v in self.distribution(cid, b)])

    def block_name(self, b):
        return f"block{b} (alpha={self.alpha})"

    def unit_name(self, u):
        names = self.spec.class_names
        return names[u] if u < len(names) else f"class{u}"

    def partition(self, cid, num_clients, block):
        self._check(cid, num_clients)
        props = self.distribution(cid, block)
        rng = np.random.default_rng(self.seed + cid * 1000 + block * 7 + 1)
        full = self.spec.build(train=True,
                               transform=self.spec.train_transform())
        targets = np.asarray(full.targets)

        # largest-remainder rounding, so allocations sum exactly to n
        n = self.samples_per_client
        alloc = (props * n).astype(int)
        fracs = props * n - alloc
        alloc[np.argsort(fracs)[::-1][:n - alloc.sum()]] += 1
        sel = []
        for c in range(self.num_classes):
            if alloc[c] == 0:
                continue
            pool = np.where(targets == c)[0]
            sel += rng.choice(pool, size=min(alloc[c], len(pool)),
                              replace=False).tolist()
        rng.shuffle(sel)
        return self._split_train_val(Subset(full, sel), cid, block)

    def eval_units(self):
        test = self.spec.build(train=False,
                               transform=self.spec.eval_transform())
        targets = np.asarray(test.targets)
        rng = np.random.default_rng(self.seed + 9999)
        out = {}
        for c in range(self.num_classes):
            pool = np.where(targets == c)[0]
            idx = rng.choice(pool,
                             size=min(self.eval_per_class, len(pool)),
                             replace=False).tolist()
            out[c] = self._loader(Subset(test, idx), False)
        return out


_SCENARIOS = {"split": SplitScenario,
              "domain": DomainScenario,
              "dirichlet": DirichletScenario}


def build_scenario(name, spec, **kw):
    if name not in _SCENARIOS:
        raise KeyError(f"unknown scenario {name!r}; "
                       f"available: {sorted(_SCENARIOS)}")
    return _SCENARIOS[name](spec, **kw)


def available() -> list:
    return sorted(_SCENARIOS)


def main(argv=None):
    import argparse
    from .datasets import get_dataset, available as ds_available

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--dataset", default="cifar100", choices=ds_available())
    ap.add_argument("--scenario", default="split", choices=available())
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--clients", type=int, default=3)
    args = ap.parse_args(argv)

    sc = build_scenario(args.scenario, get_dataset(args.dataset),
                        num_blocks=args.blocks)
    print(sc.describe())
    for b in range(sc.num_blocks):
        print(f"  block {b}: {sc.block_name(b)}")
    tr, va = sc.partition(0, args.clients, 0)
    print(f"client 0 block 0: train={len(tr.dataset)} val={len(va.dataset)}")
    ev = sc.eval_units()
    print(f"eval units: {len(ev)} ({sc.unit_mode} mode)")


if __name__ == "__main__":
    main()
