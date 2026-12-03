"""
steps.py — step-level prediction horizon. (Previously analyse.py.)

Round-level delta-t is quantised to communication rounds, so when
forgetting completes inside a single round the metric sits at its floor
and cannot separate signals. This script recomputes the horizon in
optimiser steps using the intra-round probes the client writes when run
with --intra-round-eval (steps_client*.csv), which makes the pre- versus
post-training distinction quantitative rather than categorical.

Definitions (step-level analogues of the round-level ones):
    t_forget_step(d) = first global step after block d stops training at
                       which its retained accuracy falls tau below its
                       running maximum.
    t_signal_step(s) = the global step at which signal s fired: step 0 of
                       its round for a pre-training signal, the final step
                       of that round for a post-training one.
    delta_t_step     = t_forget_step - t_signal_step

Needs horizon.csv from analysis.horizon for the round each signal fired.
Task mode (split, domain) only.

    python -m analysis.steps --logs logs/cifar100_domain
"""

import argparse
import csv
import os
from collections import defaultdict

from .common import fleet_series, load_run, read_clients

TAU = 0.05

# which family each signal belongs to, and therefore when in the round it
# is actually computed
PRE_SIGNALS = {"new_loss", "new_entropy", "grad_norm_new", "grad_norm_old",
               "grad_cos", "grad_inner", "pred_dL_old"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--logs", required=True, help="one run directory")
    ap.add_argument("--tau", type=float, default=TAU)
    ap.add_argument("--horizon", default=None,
                    help="horizon.csv from analysis.horizon "
                         "(default <logs>/horizon.csv)")
    ap.add_argument("--out", default=None,
                    help="default <logs>/steps_horizon.csv")
    o = ap.add_argument_group("overrides (normally read from run_config.json)")
    o.add_argument("--blocks", "--num-domains", dest="blocks", type=int,
                   default=None)
    o.add_argument("--rounds-per-block", type=int, default=None)
    args = ap.parse_args(argv)
    horizon = args.horizon or os.path.join(args.logs, "horizon.csv")
    out = args.out or os.path.join(args.logs, "steps_horizon.csv")

    run = load_run(args.logs, num_blocks=args.blocks,
                   rounds_per_block=args.rounds_per_block)
    print(run.describe())
    if run.mode != "task":
        raise SystemExit("step-level analysis supports task mode (split, "
                         "domain) only")

    steps = read_clients(args.logs, "steps")
    if not steps:
        raise SystemExit(f"no steps_client*.csv in {args.logs} — was the "
                         "run started with --intra-round-eval?")

    # steps per round, taken from the data itself
    per_round = defaultdict(set)
    for rows in steps.values():
        for r in rows:
            per_round[int(r["round"])].add(int(r["step"]))
    spr = max(max(v) for v in per_round.values())
    print(f"steps per round: {spr}")

    # ── step-level forgetting events ────────────────────────────────
    events = {}
    for d in range(run.num_blocks):
        series = fleet_series(steps, f"acc_task{d}", key="global_step")
        if not series:
            continue
        end_step = (d + 1) * run.rounds_per_block * spr
        run_max, t_forget = -1.0, None
        for s, acc in series.items():
            run_max = max(run_max, acc)
            if s > end_step and acc < run_max - args.tau:
                t_forget = s
                break
        if t_forget is not None:
            events[d] = (end_step, t_forget)

    print(f"\nstep-level forgetting events (tau = {args.tau}):")
    for d, (end, tf) in events.items():
        print(f"  domain {d}: trained to step {end}, "
              f"t_forget at step {tf} "
              f"(round {tf // spr + 1}, {tf - end} steps after)")
    if not events:
        raise SystemExit("no step-level events found")

    # ── convert round-level firings to steps ────────────────────────
    if not os.path.exists(horizon):
        print(f"\nNo {horizon}; step-level events reported above. Run "
              "analysis.horizon first to score signals.")
        return

    fired = defaultdict(dict)       # signal -> event key -> round
    with open(horizon) as f:
        for row in csv.DictReader(f):
            if row["detected"] != "1":
                continue
            try:
                fired[row["signal"]][row["event"]] = int(float(row["t_signal"]))
            except (TypeError, ValueError):
                continue

    rows_out = []
    print(f"\n{'signal':<20}{'when':>6}{'mean dt (steps)':>18}"
          f"{'mean dt (rounds)':>19}")
    print("-" * 63)
    summary = []
    for sig, per_event in fired.items():
        when = "pre" if sig in PRE_SIGNALS else "post"
        deltas = []
        for d, (end, tf) in events.items():
            r = per_event.get(str(d))
            if r is None:
                continue
            # a pre-training signal is computed before any update of its
            # round; a post-training signal after the last one
            fire_step = (r - 1) * spr if when == "pre" else r * spr
            if fire_step <= tf:
                deltas.append(tf - fire_step)
                rows_out.append([sig, when, d, r, fire_step, tf,
                                 tf - fire_step])
        if deltas:
            m = sum(deltas) / len(deltas)
            summary.append((sig, when, m))
            print(f"{sig:<20}{when:>6}{m:>18.0f}{m / spr:>19.2f}")

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["signal", "when", "domain", "fire_round",
                    "fire_step", "t_forget_step", "delta_t_steps"])
        w.writerows(rows_out)
    print(f"\nwritten to {out}")

    pre = [m for _, w, m in summary if w == "pre"]
    post = [m for _, w, m in summary if w == "post"]
    if pre and post:
        print(f"\npre-training signals:  mean {sum(pre)/len(pre):.0f} steps "
              f"of warning")
        print(f"post-training signals: mean {sum(post)/len(post):.0f} steps")
        print("A positive gap here is the warning that round-level delta-t "
              "cannot express.")


if __name__ == "__main__":
    main()
