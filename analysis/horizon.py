"""
horizon.py — prediction-horizon (delta-t) analysis for the intervention-
signal benchmark. Runs offline on the CSVs a run leaves behind, and is the
main result.

Definitions (per supervisor spec):
    t_signal : first round where a signal exceeds its detection threshold
    t_forget : first round where a retained unit's accuracy falls more
               than tau (default 0.05) below its running maximum, after
               that unit stopped being trained
    delta_t  = t_forget - t_signal          (large positive = early warning)

Detection thresholds are robust z-scores (median/MAD) against a per-signal
baseline from the calibration rounds: rounds 3..R of the first block,
where no forgetting is possible. Signals have a direction:
    'up'   : detection when z > z_k                (e.g. new_loss)
    'down' : detection when z < -z_k               (e.g. cka_final)
    'abs'  : detection when |z| > z_k              (e.g. grad_cos)

Two scoring modes, taken from the run's run_config.json:
    task   retained units are blocks (split, domain): acc_task* columns
    class  retained units are classes (dirichlet): per-class acc_* columns
           plus distribution_client*.csv

Outputs, in the run directory unless --out says otherwise:
    horizon.csv         one row per (signal, forgetting event)
    horizon_sweep.csv   detection vs z_k, with --sweep
    horizon_tau.csv     event set and ranking vs tau, with --tau-sweep

    python -m analysis.horizon --logs logs/cifar100_split --sweep --tau-sweep
"""

import argparse
import csv
import math
import os
from collections import defaultdict

from .common import fleet_series, load_run, median, read_clients, read_csv

FORGET_DROP = 0.05     # t_forget: acc falls 5pp below its running max
Z_K = 3.0              # detection threshold in baseline std units

# signal -> detection direction. Any further cka_* columns (a model with
# other probe layers) are scored as 'down' after these.
SIGNAL_DIRECTIONS = {
    "new_loss": "up", "new_entropy": "up",
    "grad_norm_new": "up", "grad_norm_old": "up",
    "grad_cos": "abs", "grad_inner": "abs", "pred_dL_old": "abs",
    "ref_loss": "up", "ref_acc": "down",
    "weight_div_round": "up", "weight_div_task": "up",
    "proto_drift": "up", "centroid_drift": "up",
    "cka_block3": "down", "cka_block7": "down",
    "cka_block11": "down", "cka_final": "down",
}
COST_COLUMNS = {"t_grad_ms": ["new_loss", "new_entropy", "grad_norm_new",
                              "grad_norm_old", "grad_cos", "grad_inner",
                              "pred_dL_old"],
                "t_perf_ms": ["ref_loss", "ref_acc"],
                "t_weight_ms": ["weight_div_round", "weight_div_task"],
                "t_repr_ms": ["proto_drift", "centroid_drift"]}


def signal_directions(signals):
    """SIGNAL_DIRECTIONS plus any cka_* column the run has that it lacks."""
    out = dict(SIGNAL_DIRECTIONS)
    first = next(iter(signals.values()), [])
    for k in (first[0] if first else {}):
        if k.startswith("cka_") and k not in out:
            out[k] = "down"
    return out


def cost_column(sig):
    if sig.startswith("cka_"):
        return "t_repr_ms"
    return next((c for c, sigs in COST_COLUMNS.items() if sig in sigs), None)


def fmt_nan(v, spec):
    return format(v, spec) if v == v else ""


# ── ground-truth forgetting events ──────────────────────────────────────
def find_t_forget(metrics, num_tasks, rounds_per_task, tau=None):
    """Per task: first round its retained accuracy drops tau below its
    running max, restricted to rounds AFTER the task finished training."""
    if tau is None:
        tau = FORGET_DROP
    events = {}
    for t in range(num_tasks):
        series = fleet_series(metrics, f"acc_task{t}")
        task_end = (t + 1) * rounds_per_task
        run_max, t_forget = -1.0, None
        for rd, acc in series.items():
            run_max = max(run_max, acc)
            if rd > task_end and acc < run_max - tau:
                t_forget = rd
                break
        if t_forget is not None:
            events[t] = t_forget
    return events


def task_events(metrics, num_tasks, rpt, tau=None):
    """{task: (window_open, t_forget)}"""
    raw = find_t_forget(metrics, num_tasks, rpt, tau=tau)
    return {t: ((t + 1) * rpt, tf) for t, tf in raw.items()}


def find_class_events(metrics, logs_dir, rounds_per_task, tau=None):
    """Class-migration mode: per-CLASS forgetting events.

    A class's effective 'task end' is the last round of the last block in
    which ANY client allocated it more than 1/K of its Dirichlet
    distribution (read from distribution_client*.csv). t_forget is then
    the first later round where fleet per-class accuracy drops tau below
    its running max. Spontaneous recovery can produce multiple events per
    class; each is scored independently.
    Returns {(class_name, event_idx): (effective_end_round, t_forget)}.
    """
    if tau is None:
        tau = FORGET_DROP
    first = next(iter(metrics.values()))
    class_cols = [k for k in first[0] if k.startswith("acc_")
                  and k != "acc_mean" and not k.startswith("acc_task")]
    if not class_cols:
        raise SystemExit("class mode needs per-class acc_* columns")
    K = len(class_cols)

    # block -> {class: max proportion across clients}
    dist = defaultdict(lambda: defaultdict(float))
    for rows in read_clients(logs_dir, "distribution").values():
        for row in rows:
            b = int(row["block"])
            for k, v in row.items():
                if k.startswith("p_"):
                    dist[b][k[2:]] = max(dist[b][k[2:]], float(v))
    if not dist:
        raise SystemExit("class mode needs distribution_client*.csv; for an "
                         "old run, regenerate them with "
                         "tools/write_distributions.py")
    num_blocks = max(dist) + 1

    events = {}
    for col in class_cols:
        cls = col[len("acc_"):]
        # last block where any client meaningfully trained this class
        active = [b for b in range(num_blocks)
                  if dist[b].get(cls, 0.0) > 1.0 / K]
        if not active:
            continue
        eff_end = (max(active) + 1) * rounds_per_task
        series = fleet_series(metrics, col)
        run_max, idx, in_event = -1.0, 0, False
        for rd, acc in series.items():
            run_max = max(run_max, acc)
            dropped = rd > eff_end and acc < run_max - tau
            if dropped and not in_event:
                events[(cls, idx)] = (eff_end, rd)
                idx += 1
                in_event = True
            elif not dropped:
                in_event = False
                if acc >= run_max - tau / 2:
                    run_max = acc   # reset baseline after recovery
    return events


# ── signal crossings ────────────────────────────────────────────────────
def find_t_signal(series, baseline_rounds, direction, after_round,
                  z_k=None):
    """First round > after_round where the signal crosses its threshold.

    The baseline uses median/MAD rather than mean/std: calibration rounds
    can contain a monotone warm-up transient (e.g. new_loss decaying from
    its untrained value), and mean/std would inflate the threshold enough
    to mask genuine later spikes. z = (v - median) / (1.4826 * MAD)."""
    if z_k is None:
        z_k = Z_K
    base = [v for rd, v in series.items()
            if rd in baseline_rounds and not math.isnan(v)]
    if len(base) < 2:
        return None, []
    med = median(base)
    scale = 1.4826 * median(abs(v - med) for v in base)
    if scale == 0:
        scale = abs(med) * 0.05 + 1e-9

    def crossed(v):
        z = (v - med) / scale
        if direction == "up":
            return z > z_k
        if direction == "down":
            return z < -z_k
        return abs(z) > z_k

    crossings = [rd for rd, v in sorted(series.items())
                 if not math.isnan(v) and rd not in baseline_rounds
                 and crossed(v)]
    t_signal = next((rd for rd in crossings if rd > after_round), None)
    return t_signal, crossings


def score_signals(signals, events, baseline_rounds, rpt, z_k,
                  collect_table):
    """Score every signal against the event set at threshold z_k.
    Returns (per_event_table, summary_rows)."""
    table, summary = [], []
    for sig, direction in signal_directions(signals).items():
        series = fleet_series(signals, sig)
        if not series:
            continue
        deltas, detected = [], 0
        all_crossings = set()
        for key, (window_open, t_forget) in events.items():
            # forgetting can only begin once the task/class stops being
            # trained, so the detection window opens at that round
            t_signal, crossings = find_t_signal(
                series, baseline_rounds, direction,
                after_round=window_open, z_k=z_k)
            all_crossings.update(crossings)
            if t_signal is not None and t_signal <= t_forget:
                deltas.append(t_forget - t_signal)
                detected += 1
                if collect_table:
                    table.append([sig, key, t_signal, t_forget,
                                  t_forget - t_signal, 1])
            elif collect_table:
                table.append([sig, key, t_signal or "", t_forget, "", 0])

        # false alarms: crossings with no event within the next
        # block-length window
        fa = sum(1 for rd in all_crossings
                 if not any(rd <= tf <= rd + rpt
                            for _, tf in events.values()))

        cost_col = cost_column(sig)
        cost_series = fleet_series(signals, cost_col) if cost_col else {}
        mean_cost = (sum(cost_series.values()) / len(cost_series)
                     if cost_series else math.nan)

        if deltas:
            sd = sorted(deltas)
            stats = dict(mean_dt=sum(deltas) / len(sd), median_dt=median(sd),
                         min_dt=sd[0], max_dt=sd[-1])
        else:
            stats = dict(mean_dt=math.nan, median_dt=math.nan,
                         min_dt=math.nan, max_dt=math.nan)

        summary.append({"signal": sig, **stats,
                        "det_rate": detected / len(events),
                        "false_alarms": fa, "cost_ms": mean_cost})
    return table, summary


# ── reporting ───────────────────────────────────────────────────────────
def print_summary(summary):
    print(f"{'signal':<18}{'mean Δt':>9}{'med Δt':>8}{'Δt range':>10}"
          f"{'det rate':>10}{'FA':>5}{'cost (ms)':>11}")
    print("-" * 71)
    for s in sorted(summary,
                    key=lambda x: -(x['mean_dt'] if x['mean_dt'] == x['mean_dt']
                                    else -99)):
        dt = f"{s['mean_dt']:.1f}" if s["mean_dt"] == s["mean_dt"] else "—"
        md = f"{s['median_dt']:.0f}" if s["median_dt"] == s["median_dt"] else "—"
        rng = (f"{s['min_dt']:.0f}–{s['max_dt']:.0f}"
               if s["min_dt"] == s["min_dt"] else "—")
        cost = f"{s['cost_ms']:.0f}" if s["cost_ms"] == s["cost_ms"] else "—"
        print(f"{s['signal']:<18}{dt:>9}{md:>8}{rng:>10}"
              f"{s['det_rate']:>10.0%}{s['false_alarms']:>5}{cost:>11}")
    print("\nNote: cost (ms) is the wall-clock of the signal's GROUP "
          "(grad/perf/weight/repr), shared across signals in that group.")


def tau_sweep(taus, run, metrics, signals, baseline_rounds, path):
    """How sensitive are the event set and the ranking to the definition
    of a forgetting event?"""
    rpt = run.rounds_per_block
    tau_rows = []
    print(f"\n{'tau':>6}{'events':>9}{'full-det signals':>19}"
          f"{'best mean dt':>14}{'top signal':>26}")
    print("-" * 74)
    for tau in taus:
        if run.mode == "task":
            ev = task_events(metrics, run.num_blocks, rpt, tau=tau)
        else:
            ev = find_class_events(metrics, run.logs, rpt, tau=tau)
        if not ev:
            print(f"{tau:>6.2f}{0:>9}{'-':>19}{'-':>14}{'-':>26}")
            continue
        _, summ = score_signals(signals, ev, baseline_rounds, rpt,
                                z_k=Z_K, collect_table=False)
        full = [s for s in summ if s["det_rate"] >= 0.999]
        best = max(summ, key=lambda s: (s["det_rate"],
                                        s["mean_dt"] if s["mean_dt"] == s["mean_dt"] else -99))
        for s in summ:
            tau_rows.append([f"{tau:g}", len(ev), s["signal"],
                             f"{s['det_rate']:.3f}",
                             fmt_nan(s["mean_dt"], ".2f"),
                             s["false_alarms"]])
        bd = (f"{best['mean_dt']:.2f}"
              if best["mean_dt"] == best["mean_dt"] else "-")
        print(f"{tau:>6.2f}{len(ev):>9}{len(full):>19}{bd:>14}"
              f"{best['signal']:>26}")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tau", "n_events", "signal", "det_rate",
                    "mean_dt", "false_alarms"])
        w.writerows(tau_rows)
    print(f"\nTau sweep written to {path}")
    print("A ranking that changes with tau is an artefact of the event "
          "definition, not a property of the signals.")


def z_sweep(zs, signals, events, baseline_rounds, rpt, path):
    """Detection-rate vs earliness frontier per signal."""
    sweep_rows = []
    for z_k in zs:
        _, summ = score_signals(signals, events, baseline_rounds, rpt,
                                z_k=z_k, collect_table=False)
        for s in summ:
            sweep_rows.append([f"{z_k:g}", s["signal"],
                               f"{s['det_rate']:.3f}",
                               fmt_nan(s["mean_dt"], ".2f"),
                               fmt_nan(s["median_dt"], ".1f"),
                               s["false_alarms"]])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["z_k", "signal", "det_rate", "mean_dt",
                    "median_dt", "false_alarms"])
        w.writerows(sweep_rows)
    print(f"\nThreshold sweep written to {path}")

    # compact frontier: det_rate @ each z_k per signal (mean Δt in parens)
    print(f"\n{'signal':<18}" + "".join(f"{('z=%g' % z):>16}" for z in zs))
    print("-" * (18 + 16 * len(zs)))
    by_sig = defaultdict(dict)
    for z, sig, dr, mdt, _, fa in sweep_rows:
        by_sig[sig][z] = (float(dr), mdt, fa)
    for sig in signal_directions(signals):
        if sig not in by_sig:
            continue
        cells = []
        for z in zs:
            dr, mdt, fa = by_sig[sig][f"{z:g}"]
            dt_s = mdt if mdt else "—"
            cells.append(f"{dr:>4.0%} Δ{dt_s:>4} F{fa:<2}")
        print(f"{sig:<18}" + "".join(f"{c:>16}" for c in cells))
    print("\nCells: detection rate, mean Δt, F=false alarms. "
          "Lower z = more sensitive.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--logs", required=True, help="one run directory")
    ap.add_argument("--out", default=None,
                    help="per-event table (default <logs>/horizon.csv); "
                         "sweeps are written next to it")
    ap.add_argument("--sweep", type=float, nargs="*", default=None,
                    help="z-score thresholds to sweep (bare --sweep: "
                         "1.5 2 2.5 3 4 5)")
    ap.add_argument("--tau-sweep", type=float, nargs="*", default=None,
                    help="forgetting thresholds to sweep (bare --tau-sweep: "
                         "0.03 0.05 0.08 0.10)")
    o = ap.add_argument_group("overrides (normally read from run_config.json)")
    o.add_argument("--mode", choices=["task", "class"], default=None)
    o.add_argument("--blocks", "--num-tasks", dest="blocks", type=int,
                   default=None)
    o.add_argument("--rounds-per-block", "--rounds-per-task",
                   dest="rounds_per_block", type=int, default=None)
    args = ap.parse_args(argv)
    if args.sweep is not None and len(args.sweep) == 0:
        args.sweep = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    if args.tau_sweep is not None and len(args.tau_sweep) == 0:
        args.tau_sweep = [0.03, 0.05, 0.08, 0.10]
    out = args.out or os.path.join(args.logs, "horizon.csv")
    stem = os.path.splitext(out)[0]

    run = load_run(args.logs, mode=args.mode, num_blocks=args.blocks,
                   rounds_per_block=args.rounds_per_block)
    print(run.describe() + "\n")

    metrics = read_clients(args.logs, "metrics")
    signals = read_clients(args.logs, "signals")
    if not metrics or not signals:
        raise SystemExit(f"No metrics/signals CSVs found in {args.logs}")

    rpt = run.rounds_per_block
    # calibration window: first block minus round 1 (untrained model) and
    # round 2 (warm-up transient), both of which would contaminate the
    # baseline of decaying signals like new_loss
    baseline_rounds = set(range(3, rpt + 1))

    # ground-truth forgetting events -> {event_key: (window_open, t_forget)}
    if run.mode == "task":
        events = task_events(metrics, run.num_blocks, rpt)
        print("Forgetting events (t_forget per task):")
        for t, (_, tf) in events.items():
            print(f"  task {t}: t_forget = round {tf}")
    else:
        events = find_class_events(metrics, args.logs, rpt)
        print("Forgetting events (per class, effective-end -> t_forget):")
        for (cls, i), (eff, tf) in sorted(events.items()):
            print(f"  {cls} [event {i}]: eff_end r{eff} -> t_forget r{tf}")
    if not events:
        raise SystemExit("No forgetting events found — nothing to score")

    table, summary = score_signals(signals, events, baseline_rounds, rpt,
                                   z_k=Z_K, collect_table=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["signal", "event", "t_signal", "t_forget",
                    "delta_t", "detected"])
        w.writerows(table)
    print(f"\nPer-event table written to {out}\n")
    print_summary(summary)

    if args.tau_sweep:
        tau_sweep(args.tau_sweep, run, metrics, signals, baseline_rounds,
                  stem + "_tau.csv")
    if args.sweep:
        z_sweep(args.sweep, signals, events, baseline_rounds, rpt,
                stem + "_sweep.csv")


if __name__ == "__main__":
    main()
