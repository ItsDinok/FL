# Intervention signals for federated continual learning

Which signal gives the earliest and most reliable warning of catastrophic
forgetting in federated continual learning, and at what cost? Each client
trains a model (ViT-B/16 by default, or a ResNet) through a sequence of blocks (new classes, new domains
or shifting class mixes), computes about twenty candidate signals every
round, and logs them next to its retained accuracy. Afterwards the
analysis measures how many rounds of warning each signal gave before
forgetting actually happened (the prediction horizon, delta-t).

## Layout

```
fcl/                the experiment
  config.py         every flag, the model registry (ViTs, ResNets), run_config.json
  datasets.py       dataset registry (CIFAR, PACS, EuroSAT, MedMNIST, ...)
  scenarios.py      split / domain / dirichlet block schedules
  monitor.py        the signal monitor: what gets measured each round
  client.py         Flower client: train, measure, write CSVs
  server.py         Flower server: FedAvg, round counter
analysis/           offline scoring of finished runs (Python 3 only)
  horizon.py        round-level delta-t: the main result
  steps.py          step-level delta-t (runs with --intra-round-eval)
  compare.py        side-by-side tables across runs and seeds
  steps_summary.py  step-level results across runs and seeds
  common.py         shared CSV and run-config helpers
tools/              occasional jobs, not part of a normal run
  fetch_data.py     download and check every dataset
  cost_benchmark.py per-signal compute cost in isolation
  write_distributions.py  rebuild class proportions for old Dirichlet runs
slurm/              cluster job scripts (submit from the repo root)
  run.sh  analyse.sh  fetch.sh
  batches.sh        queue many runs, one dataset at a time (run with bash)
```

Everything runs as a module from the repository root, e.g.
`python -m fcl.server ...` or `python -m analysis.horizon ...`.

## Running on the cluster

```bash
sbatch slurm/fetch.sh                          # every dataset, once (~5 GB)
sbatch slurm/run.sh --dataset cifar100 --scenario split
sbatch slurm/analyse.sh logs/cifar100_split
python -m analysis.compare --all               # once several runs are scored
```

`slurm/run.sh` passes every argument through to the server and clients.
See them all with `python -m fcl.client --help`, or print what a set of
flags will do without running anything:

```bash
python -m fcl.config --dataset pacs --scenario domain --blocks 4
```

Each run is identified by dataset, scenario and an optional `--tag`, and
refuses to start if its log directory already holds a run. Use tags for
seeds and ablations (`--tag seed1337 --seed 1337`); `analysis.compare`
averages runs whose names differ only by a `_seed<N>` suffix.

The container image is built from `Dockerfile`; its header says how to
turn it into the `.sqsh` file the Slurm scripts use. The image path,
mount and e-mail address are repeated at the top of each script in
`slurm/`, so change them together.

## What a run writes

`logs/<dataset>_<scenario>[_<model>][_<tag>]/`, where the model appears
only when it is not the default ViT-B/16.

| File | Written by | Contents |
|---|---|---|
| `run_config.json` | server | every setting, plus effective block count and scoring mode |
| `metrics_client<i>.csv` | client | retained accuracy per unit (block or class), every round |
| `signals_client<i>.csv` | client | every monitor signal and its cost, every round |
| `steps_client<i>.csv` | client | mid-round accuracy, with `--intra-round-eval` |
| `distribution_client<i>.csv` | client | per-block class proportions (dirichlet only) |
| `horizon.csv`, `horizon_sweep.csv`, `horizon_tau.csv` | analysis.horizon | delta-t per signal and event, and its sensitivity to the thresholds |
| `steps_horizon.csv` | analysis.steps | delta-t in optimiser steps |
| `compare_*.csv` | analysis.compare | one-run summary from slurm/analyse.sh |

The analysis reads the run's settings from `run_config.json`. Runs made
before it existed are inferred from their CSVs, assuming 5 rounds per
block; pass `--rounds-per-block` if that is wrong.

## Scenarios

| `--scenario` | What changes between blocks | Scored per |
|---|---|---|
| `split` | a new disjoint group of classes | block (`task` mode) |
| `domain` | the input distribution: native domains (PACS, CIFAR-100-C) or synthetic corruptions | block (`task` mode) |
| `dirichlet` | each client's class mix, resampled with concentration `--alpha` | class (`class` mode) |

## Extending

- **Dataset:** add a `register(DatasetSpec(...))` entry in `fcl/datasets.py`.
- **Scenario:** subclass `Scenario` in `fcl/scenarios.py` and add it to `_SCENARIOS` and to `--scenario`'s choices in `fcl/config.py`.
- **Model:** add an entry to `MODELS` in `fcl/config.py`: the torchvision constructor and weights, and by module path the classifier to replace, the parameters the monitor tracks and the layers it probes. Available now: `vit_b_16`, `vit_b_16_scratch`, `resnet50`, `resnet50_scratch`, `resnet18`.

## Local setup

```bash
pip install -r requirements.txt
python -m fcl.datasets                # list datasets and where they live
```

The analysis modules use only the standard library, so scoring copied
logs on a laptop needs nothing installed.
