#!/bin/bash
# Queue experiments one dataset at a time. Each batch runs the scenarios
# on one dataset with one seed side by side (up to 3 GPUs), and the next
# batch only becomes eligible once every job in the batch before it has
# finished. Everything is submitted now, but later batches wait in the
# queue marked "(Dependency)": they use no resources and don't compete
# with anyone. Seeds run one after another, and each seed's runs are
# scored as soon as its last batch is done.
#
#   bash slurm/batches.sh                  # submit the chain
#   DRY_RUN=1 bash slurm/batches.sh        # show what it would submit, submit nothing
#   MODEL=resnet50 bash slurm/batches.sh   # the same chain with another model
#
# Run it with bash on the login node, from ~/FL (not with sbatch).
# Runs whose log folder already holds a run are skipped, so seed 42 only
# queues what the first chain didn't produce, and rerunning this after a
# partial chain only queues what is missing. The job IDs are saved to
# logs/queued_<date>.txt, and the end of the output says how to cancel them.

set -eo pipefail
cd "$(dirname "$0")/.."                     # repo root

# ── edit these ──────────────────────────────────────────────────────────
MODEL=${MODEL:-vit_b_16}   # or resnet50, resnet18, vit_b_16_scratch, resnet50_scratch
SEEDS=(
    42              # the seed of your first runs; only gaps get filled
    1337
    2024
)
DATASETS=(
    bloodmnist      # quick, so a problem shows up within hours, not days
    cifar100
    pacs
    eurosat
    pathmnist
    dermamnist
    tinyimagenet
    cifar10         # only kept for the earlier runs; delete this line to skip it
)
SCENARIOS=(split domain dirichlet)
EXTRA_ARGS=""       # added to every run, e.g. "--clients 5"
MAIL_TYPE=FAIL      # e-mail only when a run fails; ALL means about 3 e-mails per run
# ────────────────────────────────────────────────────────────────────────

scenarios_for() {
    case "$1" in
        # trains on clean CIFAR-100 in every block (only its test images
        # are corrupted), so it never forgets anything that can be scored
        cifar100c) echo "" ;;
        # its first dirichlet run produced no scored result; add dirichlet
        # back here once you know why
        pacs) echo "split domain" ;;
        *) echo "${SCENARIOS[@]}" ;;
    esac
}

args_for() {                                # dataset, scenario
    local a=""
    # step-level warning time: separates signals that tie at 0 rounds.
    # Only split and domain (task mode) can use it.
    case "$2" in split|domain) a="--intra-round-eval" ;; esac
    # DermaMNIST has 7 classes, so 4 blocks means one class per block, and
    # its rarest class leaves each client too few images for a batch
    [ "$1" = dermamnist ] && [ "$2" = split ] && a="$a --blocks 3"
    echo "$a"
}

tag_for() {                                 # seed 42 keeps the untagged names
    [ "$1" = 42 ] && echo "" || echo "seed$1"
}

# a port range of your own, so runs never clash with other people's jobs
# on a shared node
PORT=$((20000 + $(id -u) % 20000))

IDS_FILE="logs/queued_$(date +%Y%m%d_%H%M%S).txt"
DRY_N=0
submit() {                                  # sets JOBID
    if [ -n "$DRY_RUN" ]; then
        DRY_N=$((DRY_N + 1))
        JOBID="dry$DRY_N"
        echo "      sbatch $*"
    else
        JOBID=$(sbatch --parsable "$@" | cut -d';' -f1)
        echo "$JOBID" >> "$IDS_FILE"
    fi
}

[ -n "$DRY_RUN" ] && echo "DRY RUN: nothing will be submitted"
echo "model: $MODEL"
mkdir -p logs
PREV=""                                     # previous batch's job IDs, a:b:c
TOTAL=0
for seed in "${SEEDS[@]}"; do
    tag=$(tag_for "$seed")
    SEED_RUNS=()
    for ds in "${DATASETS[@]}"; do
        BATCH=()
        for sc in $(scenarios_for "$ds"); do
            # the log folder name, from the same code run.sh uses
            name=$(python3 -m fcl.config --launch-info --dataset "$ds" \
                --scenario "$sc" --model "$MODEL" ${tag:+--tag "$tag"} \
                | cut -d' ' -f2)
            name=${name#logs/}
            if ls "logs/$name"/metrics_client*.csv > /dev/null 2>&1; then
                continue                    # already run
            fi
            [ ${#BATCH[@]} -eq 0 ] && \
                echo "batch: $ds, seed $seed${PREV:+ (waits for $PREV)}"
            DEP=()
            [ -n "$PREV" ] && DEP=(--dependency="afterany:$PREV")
            submit "${DEP[@]}" --job-name="fl_$name" \
                --mail-type="$MAIL_TYPE" \
                slurm/run.sh --dataset "$ds" --scenario "$sc" \
                --model "$MODEL" --seed "$seed" ${tag:+--tag "$tag"} \
                --port "$PORT" \
                $(args_for "$ds" "$sc") $EXTRA_ARGS
            echo "  $JOBID  $name (port $PORT)"
            BATCH+=("$JOBID")
            SEED_RUNS+=("logs/$name")
            PORT=$((PORT + 1))
        done
        # a fully skipped batch leaves the chain waiting on the one before it
        [ ${#BATCH[@]} -gt 0 ] && PREV=$(IFS=:; echo "${BATCH[*]}")
    done
    if [ ${#SEED_RUNS[@]} -gt 0 ]; then
        # this seed's batches finish in order, so its last one finishing
        # means all of them have; score just this seed's runs
        submit --dependency="afterany:$PREV" slurm/analyse.sh "${SEED_RUNS[@]}"
        echo "  $JOBID  scoring for seed $seed (${#SEED_RUNS[@]} runs)"
        TOTAL=$((TOTAL + ${#SEED_RUNS[@]}))
    else
        echo "seed $seed: nothing to queue, every run already exists"
    fi
done

echo
if [ "$TOTAL" -eq 0 ]; then
    echo "Nothing queued."
elif [ -n "$DRY_RUN" ]; then
    echo "Dry run: $TOTAL runs would be queued. Run without DRY_RUN=1 to submit."
else
    echo "Queued $TOTAL runs. Job IDs saved to $IDS_FILE"
    echo "  watch:       squeue -u $(id -un)    (waiting batches show '(Dependency)')"
    echo "  cancel all:  scancel \$(cat $IDS_FILE)"
    echo "After each seed is scored:  python3 -m analysis.compare --all"
fi
