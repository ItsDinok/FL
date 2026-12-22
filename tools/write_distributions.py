"""
write_distributions.py — regenerate distribution_client*.csv for a
Dirichlet run made before the client started writing them itself.

Class-mode scoring needs these files to work out when each class stopped
being trained. The proportions are a deterministic function of seed,
client, block and alpha, so they can be rebuilt exactly.

    python -m tools.write_distributions --logs logs/pathmnist_dirichlet_path_diri

Settings come from the run's run_config.json when it has one. For older
runs they are inferred: dataset from the directory name, clients from the
number of metrics CSVs, alpha from client 0's log header (else 0.5),
blocks 4 and seed 42. Pass any of them explicitly if in doubt; the values
used are printed.
"""

import argparse
import glob
import json
import os
import re

from analysis.common import RUN_CONFIG, load_run


def infer(logs, args):
    cfg = {}
    path = os.path.join(logs, RUN_CONFIG)
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)

    dataset = (args.dataset or cfg.get("dataset")
               or os.path.basename(logs.rstrip("/")).split("_")[0])
    clients = (args.clients or cfg.get("clients")
               or len(glob.glob(os.path.join(logs, "metrics_client*.csv"))))
    blocks = args.blocks or cfg.get("num_blocks") or 4
    seed = args.seed if args.seed is not None else cfg.get("seed", 42)

    alpha = args.alpha or cfg.get("alpha")
    if alpha is None:
        for log in sorted(glob.glob(os.path.join(logs, "client0_*.log"))):
            with open(log, errors="replace") as f:
                m = re.search(r"alpha=([0-9.]+)", f.read())
            if m:
                alpha = float(m.group(1).rstrip("."))
                break
    if alpha is None:
        alpha = 0.5
    return dataset, int(clients), int(blocks), float(alpha), int(seed)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--dataset")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--clients", type=int)
    ap.add_argument("--blocks", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--force", action="store_true",
                    help="overwrite existing files")
    ap.add_argument("--if-missing", action="store_true",
                    help="do nothing unless this is a class-mode run with "
                         "no distribution files (used by slurm/analyse.sh)")
    args = ap.parse_args(argv)

    if args.if_missing:
        if load_run(args.logs).mode != "class":
            return
        if glob.glob(os.path.join(args.logs, "distribution_client*.csv")):
            return

    from fcl.datasets import get_dataset
    from fcl.scenarios import build_scenario

    dataset, clients, blocks, alpha, seed = infer(args.logs, args)
    print(f"  regenerating distributions: dataset={dataset} alpha={alpha} "
          f"clients={clients} blocks={blocks} seed={seed}")
    sc = build_scenario("dirichlet", get_dataset(dataset),
                        num_blocks=blocks, alpha=alpha, seed=seed)
    os.makedirs(args.logs, exist_ok=True)

    for cid in range(clients):
        path = os.path.join(args.logs, f"distribution_client{cid}.csv")
        if os.path.exists(path) and not args.force:
            print(f"  {os.path.basename(path)}: exists, skipping "
                  f"(use --force to overwrite)")
            continue
        sc.write_distribution(path, cid)
        dom = [sc.unit_name(int(sc.distribution(cid, b).argmax()))
               for b in range(blocks)]
        print(f"  {os.path.basename(path)}: written "
              f"(dominant per block: {', '.join(dom)})")


if __name__ == "__main__":
    main()
