"""
common.py — shared helpers for the analysis scripts: reading the CSVs a
run leaves behind, averaging them across clients, and finding out how the
run was configured.

Runs made since the restructure carry run_config.json. Older runs do not,
so load_run() falls back to inferring what it can from the CSVs and to the
old defaults (5 rounds per block) for the rest, and says so.
"""

import csv
import glob
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

RUN_CONFIG = "run_config.json"          # written by fcl.server
DEFAULT_ROUNDS_PER_BLOCK = 5


# ── reading ─────────────────────────────────────────────────────────────
def parse_value(v):
    """float where possible, NaN for empty cells, the raw string otherwise."""
    if v in ("", None):
        return math.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def is_nan(v):
    return isinstance(v, float) and math.isnan(v)


def read_csv(path):
    """All rows of one CSV as dicts of parsed values; [] if missing."""
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [{k: parse_value(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def read_clients(logs, kind):
    """{client id: rows} for every <kind>_client*.csv in a run directory,
    e.g. kind="metrics", "signals" or "steps"."""
    out = {}
    for path in sorted(glob.glob(os.path.join(logs, f"{kind}_client*.csv"))):
        cid = "".join(ch for ch in os.path.basename(path) if ch.isdigit())
        out[cid] = read_csv(path)
    return out


def fleet_series(store, col, key="round"):
    """Average a column across clients -> {round (or step): value}."""
    acc = defaultdict(list)
    for rows in store.values():
        for r in rows:
            v = r.get(col, math.nan)
            if isinstance(v, float) and not math.isnan(v):
                acc[int(r[key])].append(v)
    return {k: sum(vs) / len(vs) for k, vs in sorted(acc.items())}


# ── small statistics ────────────────────────────────────────────────────
def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else math.nan


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return math.nan
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


# ── run configuration ───────────────────────────────────────────────────
@dataclass
class Run:
    logs: str
    mode: str                       # "task" or "class"
    num_blocks: int
    rounds_per_block: int
    config: dict = field(default_factory=dict)   # run_config.json, if any
    notes: list = field(default_factory=list)    # what had to be guessed

    def describe(self):
        src = (RUN_CONFIG if self.config
               else "inferred; no " + RUN_CONFIG)
        out = (f"run: {self.logs}  mode={self.mode}  {self.num_blocks} "
               f"blocks x {self.rounds_per_block} rounds  ({src})")
        return "\n".join([out] + [f"  note: {n}" for n in self.notes])


def load_run(logs, mode=None, num_blocks=None, rounds_per_block=None):
    """Settings for a run directory. Explicit arguments win, then
    run_config.json, then inference from the CSVs."""
    cfg = {}
    path = os.path.join(logs, RUN_CONFIG)
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
    notes = []

    header = []
    metrics0 = sorted(glob.glob(os.path.join(logs, "metrics_client*.csv")))
    if metrics0:
        with open(metrics0[0]) as f:
            header = next(csv.reader(f), [])
    task_cols = [h for h in header if h.startswith("acc_task")]

    if mode is None:
        mode = cfg.get("unit_mode") or ("task" if task_cols else "class")

    if rounds_per_block is None:
        rounds_per_block = cfg.get("rounds_per_block")
        if rounds_per_block is None:
            rounds_per_block = DEFAULT_ROUNDS_PER_BLOCK
            notes.append(f"assuming {DEFAULT_ROUNDS_PER_BLOCK} rounds per "
                         "block; pass --rounds-per-block if that is wrong")

    if num_blocks is None:
        num_blocks = cfg.get("num_blocks")
        if num_blocks is None and mode == "task" and task_cols:
            num_blocks = len(task_cols)
        if num_blocks is None:
            blocks = set()
            for p in glob.glob(os.path.join(logs,
                                            "distribution_client*.csv")):
                blocks |= {int(r["block"]) for r in read_csv(p)}
            num_blocks = max(blocks) + 1 if blocks else 4
            if not blocks:
                notes.append("assuming 4 blocks; pass --blocks if that is "
                             "wrong")

    return Run(logs=logs, mode=mode, num_blocks=int(num_blocks),
               rounds_per_block=int(rounds_per_block), config=cfg,
               notes=notes)


# ── gradient behaviour at block transitions ─────────────────────────────
GRADIENT_SIGNALS = ("grad_cos", "grad_inner", "pred_dL_old")


def transition_means(logs, rounds_per_block):
    """{signal: (mean at transition rounds, mean within blocks)} for the
    gradient signals, across all clients. A transition round is the first
    round of every block after the first."""
    trans, within = defaultdict(list), defaultdict(list)
    for rows in read_clients(logs, "signals").values():
        for r in rows:
            rd = r.get("round")
            if not isinstance(rd, float) or math.isnan(rd):
                continue
            rd = int(rd)
            bucket = (trans if (rd - 1) % rounds_per_block == 0 and rd > 1
                      else within)
            for k in GRADIENT_SIGNALS:
                v = r.get(k, math.nan)
                if isinstance(v, float) and not math.isnan(v):
                    bucket[k].append(v)
    return {k: (mean(trans[k]), mean(within[k])) for k in GRADIENT_SIGNALS}
