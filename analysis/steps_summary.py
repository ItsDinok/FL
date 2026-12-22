"""
steps_summary.py — step-level warning time across runs.

Collects every steps_horizon.csv under logs/ (written by analysis.steps
for runs made with --intra-round-eval), averages runs that differ only by
seed, and prints:

  1. mean warning time in optimiser steps, per signal and condition
     (with the range across seeds where there are several)
  2. per condition, pre-training against post-training signals: how many
     of the signals that fired gave warning before forgetting, and how
     much. Round-level delta-t cannot show this when forgetting happens
     inside a single round

    python3 -m analysis.steps_summary                 # every run under logs/
    python3 -m analysis.steps_summary --out steps_comparison

Writes <out>_signals.csv and <out>_pre_post.csv.
"""

import argparse
import csv
import glob
import math
import os
from collections import defaultdict

from .common import mean, read_csv
from .compare import condition_name, fmt
from .steps import PRE_SIGNALS


def steps_per_round(rows):
    """Recovered from the firings: a post-training signal fires at the
    last step of its round, a pre-training one at the first."""
    for r in rows:
        if r["when"] == "post" and r["fire_round"] > 0:
            return r["fire_step"] / r["fire_round"]
    for r in rows:
        if r["when"] == "pre" and r["fire_round"] > 1:
            return r["fire_step"] / (r["fire_round"] - 1)
    return math.nan


def per_run(path):
    """{signal: (mean delta-t in steps, events detected)}, steps per round"""
    rows = read_csv(path)
    by_sig = defaultdict(list)
    for r in rows:
        by_sig[r["signal"]].append(r["delta_t_steps"])
    return ({s: (mean(v), len(v)) for s, v in by_sig.items()},
            steps_per_round(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--logs-root", default="logs")
    ap.add_argument("--out", default="steps_comparison")
    args = ap.parse_args(argv)

    paths = sorted(glob.glob(os.path.join(args.logs_root, "*",
                                          "steps_horizon.csv")))
    if not paths:
        raise SystemExit(f"no steps_horizon.csv under {args.logs_root}/ — "
                         "score runs made with --intra-round-eval first "
                         "(slurm/analyse.sh does it)")

    # condition -> signal -> [per-run mean], and steps per round per run
    dts = defaultdict(lambda: defaultdict(list))
    spr = defaultdict(list)
    runs = defaultdict(list)
    # condition -> "pre"/"post" -> [signals that fired, of them in time],
    # counted over (run, signal) pairs
    tally = defaultdict(lambda: {"pre": [0, 0], "post": [0, 0]})
    for p in paths:
        run = os.path.dirname(p)
        cond = condition_name(run)
        sigs, s = per_run(p)
        runs[cond].append(os.path.basename(run))
        spr[cond].append(s)
        for sig, (m, _) in sigs.items():
            dts[cond][sig].append(m)
        # what fired at all comes from the round-level scoring
        fired = {r["signal"] for r in read_csv(os.path.join(run,
                                                            "horizon.csv"))
                 if str(r.get("detected")).startswith("1")}
        for sig in fired:
            when = "pre" if sig in PRE_SIGNALS else "post"
            tally[cond][when][0] += 1
            tally[cond][when][1] += sig in sigs
    conds = sorted(dts)

    print("=" * 78)
    print("1. STEP-LEVEL WARNING TIME (optimiser steps), by condition")
    print("=" * 78)
    for c in conds:
        print(f"  {c}: {len(runs[c])} run(s), "
              f"~{fmt(mean(spr[c]), '.0f')} steps per round")
    signals = sorted({s for c in conds for s in dts[c]},
                     key=lambda s: (s not in PRE_SIGNALS,
                                    -mean(mean(dts[c][s]) for c in conds
                                          if dts[c].get(s))))
    w = 18
    print(f"\n{'signal':<18}{'when':>6}" + "".join(f"{c[:w]:>{w + 2}}"
                                            for c in conds))
    print("-" * (24 + (w + 2) * len(conds)))
    rows_out = [["condition", "signal", "when", "runs_detecting",
                 "runs_in_condition", "mean_dt_steps", "min_dt_steps",
                 "max_dt_steps", "mean_dt_rounds"]]
    for sig in signals:
        when = "pre" if sig in PRE_SIGNALS else "post"
        cells = []
        for c in conds:
            v = dts[c].get(sig, [])
            if not v:
                cells.append("—")
                continue
            m = mean(v)
            cell = (f"{m:.0f}" if len(v) == 1
                    else f"{m:.0f} ({min(v):.0f}–{max(v):.0f})")
            if len(v) < len(runs[c]):
                cell += f" [{len(v)}/{len(runs[c])}]"
            cells.append(cell)
            rows_out.append([c, sig, when, len(v), len(runs[c]),
                             f"{m:.1f}", f"{min(v):.1f}", f"{max(v):.1f}",
                             fmt(m / mean(spr[c]), ".3f", "")])
        print(f"{sig:<18}{when:>6}" + "".join(f"{x:>{w + 2}}" for x in cells))
    print("\ncells: mean over seeds (range across seeds); [k/n] = the signal"
          " fired in time in only k of the n runs")
    with open(f"{args.out}_signals.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows_out)

    print("\n" + "=" * 78)
    print("2. PRE- vs POST-TRAINING SIGNALS (mean over signals, in steps)")
    print("=" * 78)
    print(f"{'':<26}{'pre-training':>22}{'post-training':>22}")
    print(f"{'condition':<26}{'in time':>12}{'mean dt':>10}"
          f"{'in time':>12}{'mean dt':>10}{'gap':>9}")
    print("-" * 79)
    pp_out = [["condition", "pre_fired", "pre_in_time", "pre_mean_dt_steps",
               "post_fired", "post_in_time", "post_mean_dt_steps",
               "gap_steps"]]
    for c in conds:
        pre = [mean(v) for s, v in dts[c].items() if s in PRE_SIGNALS and v]
        post = [mean(v) for s, v in dts[c].items()
                if s not in PRE_SIGNALS and v]
        a, b = mean(pre), mean(post)
        (pf, pi), (qf, qi) = tally[c]["pre"], tally[c]["post"]
        gap = a - b if post else math.nan
        print(f"{c[:25]:<26}{f'{pi}/{pf}':>12}{fmt(a, '.0f'):>10}"
              f"{f'{qi}/{qf}':>12}{fmt(b, '.0f'):>10}"
              f"{fmt(gap, '+.0f'):>9}")
        pp_out.append([c, pf, pi, fmt(a, ".1f", ""), qf, qi,
                       fmt(b, ".1f", ""), fmt(gap, ".1f", "")])
    print("\nin time: of the signals that fired (counted per run), how many "
          "fired before\nforgetting, at step level. mean dt: their warning in "
          "steps. gap: pre minus post.\nA post-training signal is computed "
          "after the round's training, so when\nforgetting happens inside "
          "that round it cannot warn in time.")
    with open(f"{args.out}_pre_post.csv", "w", newline="") as f:
        csv.writer(f).writerows(pp_out)
    print(f"\nwritten: {args.out}_signals.csv, {args.out}_pre_post.csv")


if __name__ == "__main__":
    main()
