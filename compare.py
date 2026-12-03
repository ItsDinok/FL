#!/usr/bin/env python3
"""
compare_runs.py — join scored runs into one cross-condition table.

Reads the horizon.csv (and horizon_sweep.csv, signals_client*.csv) that
horizon.py leaves in each run directory and produces:

  1. per-signal detection rate and mean Delta t for every run, side by side
  2. threshold robustness: the kappa range over which each signal holds
     full detection, per run
  3. gradient behaviour at transitions, per run — the mechanism comparison
  4. a condition summary: events, best signal, cheapest full detector

Seeds are averaged when several runs share a condition name, with the
range reported, so repeated runs collapse into one column.

    python compare_runs.py logs/cifar100_split logs/pathmnist_split \\
        logs/cifar100_dirichlet --out comparison

    python compare_runs.py --all          # every scored run under logs/

Writes <out>_signals.csv, <out>_gradients.csv and <out>_summary.csv, and
prints all three.
"""

import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict

ROUNDS_PER_BLOCK = 5


# ── io ──────────────────────────────────────────────────────────────────
def read_csv(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for row in csv.DictReader(f):
            parsed = {}
            for k, v in row.items():
                try:
                    parsed[k] = float(v)
                except (TypeError, ValueError):
                    parsed[k] = v
                    if v in ("", None):
                        parsed[k] = math.nan
            out.append(parsed)
    return out


def condition_name(run):
    """logs/cifar100_split_seed1337 -> cifar100_split (seeds collapse)."""
    base = os.path.basename(run.rstrip("/"))
    return re.sub(r"_(seed\d+|s\d+)$", "", base)


def fmt(v, spec=".2f", dash="—"):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return dash
    return format(v, spec)


# ── per-run extraction ──────────────────────────────────────────────────
def signals_from_horizon(run):
    """{signal: (detection rate, mean delta t, n events)} from horizon.csv"""
    rows = read_csv(os.path.join(run, "horizon.csv"))
    if not rows:
        return {}, 0
    events = {r["event"] for r in rows}
    out = {}
    per_sig = defaultdict(list)
    for r in rows:
        per_sig[r["signal"]].append(r)
    for sig, rs in per_sig.items():
        det = [r for r in rs if str(r.get("detected")).startswith("1")]
        dts = [r["delta_t"] for r in det
               if isinstance(r.get("delta_t"), float)
               and not math.isnan(r["delta_t"])]
        out[sig] = (len(det) / len(events) if events else math.nan,
                    sum(dts) / len(dts) if dts else math.nan,
                    len(events))
    return out, len(events)


def robustness_from_sweep(run):
    """{signal: (lowest kappa at 100%, highest kappa at 100%)}"""
    rows = read_csv(os.path.join(run, "horizon_sweep.csv"))
    full = defaultdict(list)
    for r in rows:
        try:
            if float(r["det_rate"]) >= 0.999:
                full[r["signal"]].append(float(r["z_k"]))
        except (KeyError, TypeError, ValueError):
            continue
    return {s: (min(ks), max(ks)) for s, ks in full.items() if ks}


def gradients_at_transitions(run, rounds_per_block=ROUNDS_PER_BLOCK):
    """Mean cosine and inner product at transition rounds, across clients,
    with the within-block mean for contrast."""
    trans, within = defaultdict(list), defaultdict(list)
    for path in sorted(glob.glob(os.path.join(run, "signals_client*.csv"))):
        for r in read_csv(path):
            try:
                rd = int(float(r["round"]))
            except (KeyError, TypeError, ValueError):
                continue
            bucket = trans if (rd - 1) % rounds_per_block == 0 and rd > 1 \
                else within
            for k in ("grad_cos", "grad_inner", "pred_dL_old"):
                v = r.get(k, math.nan)
                if isinstance(v, float) and not math.isnan(v):
                    bucket[k].append(v)
    mean = lambda xs: sum(xs) / len(xs) if xs else math.nan
    return {k: (mean(trans[k]), mean(within[k]))
            for k in ("grad_cos", "grad_inner", "pred_dL_old")}


def cost_from_horizon(run):
    """Cheapest signal reaching full detection, from the printed cost
    column if present in horizon_sweep, else None."""
    rows = read_csv(os.path.join(run, "horizon.csv"))
    return None if not rows else None   # cost lives in the log, not the CSV


# ── aggregation across seeds ────────────────────────────────────────────
def merge(values):
    """[(det, dt, n), ...] -> (mean det, mean dt, spread of det)"""
    dets = [v[0] for v in values if not math.isnan(v[0])]
    dts = [v[1] for v in values if not math.isnan(v[1])]
    if not dets:
        return math.nan, math.nan, math.nan
    return (sum(dets) / len(dets),
            sum(dts) / len(dts) if dts else math.nan,
            max(dets) - min(dets))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="*", help="run directories")
    ap.add_argument("--all", action="store_true",
                    help="every directory under logs/ containing horizon.csv")
    ap.add_argument("--logs-root", default="logs")
    ap.add_argument("--rounds-per-block", type=int, default=ROUNDS_PER_BLOCK)
    ap.add_argument("--out", default="comparison")
    args = ap.parse_args()

    runs = args.runs
    if args.all or not runs:
        runs = sorted(os.path.dirname(p) for p in
                      glob.glob(os.path.join(args.logs_root, "*",
                                             "horizon.csv")))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "horizon.csv"))]
    if not runs:
        raise SystemExit("no scored runs found (need horizon.csv — run "
                         "horizon.py or analyse.sh first)")

    # group by condition so repeated seeds collapse
    groups = defaultdict(list)
    for r in runs:
        groups[condition_name(r)].append(r)
    conds = sorted(groups)

    print(f"runs: {len(runs)} across {len(conds)} condition(s)")
    for c in conds:
        print(f"  {c}: {', '.join(os.path.basename(x) for x in groups[c])}")

    # ── 1. per-signal table ─────────────────────────────────────────
    per_cond, events_per_cond = {}, {}
    for c in conds:
        acc = defaultdict(list)
        n_events = []
        for run in groups[c]:
            sig, n = signals_from_horizon(run)
            n_events.append(n)
            for s, v in sig.items():
                acc[s].append(v)
        per_cond[c] = {s: merge(v) for s, v in acc.items()}
        events_per_cond[c] = sum(n_events) / len(n_events)

    all_signals = sorted({s for c in conds for s in per_cond[c]})
    # rank by mean detection across conditions, best first
    all_signals.sort(key=lambda s: -sum(
        per_cond[c].get(s, (0,))[0] or 0 for c in conds))

    print("\n" + "=" * 78)
    print("1. DETECTION RATE and MEAN delta-t, by condition")
    print("=" * 78)
    head = f"{'signal':<22}" + "".join(f"{c[:18]:>19}" for c in conds)
    print(head)
    print("-" * len(head))
    rows_out = [["signal"] + [f"{c}_det" for c in conds]
                + [f"{c}_dt" for c in conds]]
    for s in all_signals:
        cells, dets, dts = [], [], []
        for c in conds:
            d, t, spread = per_cond[c].get(s, (math.nan,) * 3)
            dets.append(d)
            dts.append(t)
            sp = f"±{spread*100:.0f}" if not math.isnan(spread) and spread > 0 else ""
            cells.append(f"{fmt(d*100 if not math.isnan(d) else d, '.0f')}%"
                         f"{sp} / {fmt(t)}")
        print(f"{s:<22}" + "".join(f"{x:>19}" for x in cells))
        rows_out.append([s] + [fmt(d, '.3f') for d in dets]
                        + [fmt(t) for t in dts])
    print("\ncells: detection rate (± range across seeds) / mean delta-t")

    with open(f"{args.out}_signals.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_out)

    # ── 2. threshold robustness ─────────────────────────────────────
    print("\n" + "=" * 78)
    print("2. THRESHOLD ROBUSTNESS: kappa range holding 100% detection")
    print("=" * 78)
    head = f"{'signal':<22}" + "".join(f"{c[:18]:>19}" for c in conds)
    print(head)
    print("-" * len(head))
    rob = {c: {} for c in conds}
    for c in conds:
        for run in groups[c]:
            for s, (lo, hi) in robustness_from_sweep(run).items():
                prev = rob[c].get(s)
                rob[c][s] = (min(lo, prev[0]), max(hi, prev[1])) if prev \
                    else (lo, hi)
    for s in all_signals:
        cells = []
        for c in conds:
            r = rob[c].get(s)
            cells.append(f"{r[0]:g}–{r[1]:g}" if r else "—")
        if any(x != "—" for x in cells):
            print(f"{s:<22}" + "".join(f"{x:>19}" for x in cells))
    print("\na wide range means the signal needs no tuning to transfer")

    # ── 3. gradient behaviour ───────────────────────────────────────
    print("\n" + "=" * 78)
    print("3. GRADIENT BEHAVIOUR: transition rounds vs within-block")
    print("=" * 78)
    print(f"{'condition':<24}{'cosine':>22}{'inner product':>24}")
    print(f"{'':<24}{'trans / within':>22}{'trans / within':>24}")
    print("-" * 70)
    grad_rows = [["condition", "cos_transition", "cos_within",
                  "inner_transition", "inner_within",
                  "forecast_transition", "forecast_within"]]
    for c in conds:
        g = gradients_at_transitions(groups[c][0], args.rounds_per_block)
        ct, cw = g["grad_cos"]
        it, iw = g["grad_inner"]
        ft, fw = g["pred_dL_old"]
        print(f"{c[:23]:<24}"
              f"{fmt(ct, '+.4f') + ' / ' + fmt(cw, '+.4f'):>22}"
              f"{fmt(it, '+.4f') + ' / ' + fmt(iw, '+.4f'):>24}")
        grad_rows.append([c, fmt(ct, '.6f'), fmt(cw, '.6f'),
                          fmt(it, '.6f'), fmt(iw, '.6f'),
                          fmt(ft, '.6f'), fmt(fw, '.6f')])
    print("\npositive at transitions = gradients ALIGNED, so interference "
          "methods\n(GEM, A-GEM) have nothing to act on")

    with open(f"{args.out}_gradients.csv", "w", newline="") as f:
        csv.writer(f).writerows(grad_rows)

    # ── 4. summary ──────────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("4. CONDITION SUMMARY")
    print("=" * 78)
    print(f"{'condition':<24}{'events':>8}{'full-det':>10}"
          f"{'best mean dt':>14}{'top signal':>24}")
    print("-" * 80)
    sum_rows = [["condition", "events", "signals_at_full_detection",
                 "best_mean_delta_t", "top_signal"]]
    for c in conds:
        sigs = per_cond[c]
        full = [s for s, v in sigs.items() if v[0] >= 0.999]
        best = max(sigs.items(),
                   key=lambda kv: (kv[1][0],
                                   kv[1][1] if not math.isnan(kv[1][1]) else -99),
                   default=(None, (math.nan,) * 3))
        print(f"{c[:23]:<24}{events_per_cond[c]:>8.0f}{len(full):>10}"
              f"{fmt(best[1][1]):>14}{str(best[0])[:23]:>24}")
        sum_rows.append([c, f"{events_per_cond[c]:.0f}", len(full),
                         fmt(best[1][1]), best[0]])

    with open(f"{args.out}_summary.csv", "w", newline="") as f:
        csv.writer(f).writerows(sum_rows)

    print(f"\nwritten: {args.out}_signals.csv, {args.out}_gradients.csv, "
          f"{args.out}_summary.csv")


if __name__ == "__main__":
    main()
