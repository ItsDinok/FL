#!/bin/bash
#SBATCH --job-name=fl_analyse
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/analyse_%j.log
#SBATCH --error=logs/analyse_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --container-image=/home/users/mdevine/FL/itsdinok+fl-experiment+latest.sqsh
#SBATCH --container-mounts=/home/users/mdevine/FL:/workspace:rw
#SBATCH --container-workdir=/workspace
#
# Scores completed runs. For each run directory: a completeness check,
# the round-level horizon with both sweeps, the step-level horizon if the
# run used --intra-round-eval, and a one-run summary that includes
# gradient behaviour at block transitions. Each run's settings are read
# from its run_config.json.
#
#   sbatch slurm/analyse.sh                                # every run in logs/
#   sbatch slurm/analyse.sh logs/pathmnist_split_path_cil  # just these
#
# Then compare conditions with:
#   python -m analysis.compare --all
#
# Nothing here needs a GPU; drop --gres and switch partition if your
# cluster has a CPU queue. The analysis modules need only Python 3, so
# they also run on a laptop against copied logs.

set -u
TARGETS="$*"
echo "Analysing: ${TARGETS:-all runs in logs/}"

srun bash -s <<EOF
cd /workspace
export HOME=/workspace
export XDG_CACHE_HOME=/workspace/.cache
export PYTHONUNBUFFERED=1

TARGETS="$TARGETS"
if [ -z "\$TARGETS" ]; then
    TARGETS=\$(find logs -maxdepth 1 -mindepth 1 -type d \
              -exec test -e '{}/metrics_client0.csv' ';' -print | sort)
fi

for RUN in \$TARGETS; do
    RUN=\${RUN%/}
    echo
    echo "============================================================"
    echo "  \$RUN"
    echo "============================================================"

    if [ ! -f "\$RUN/metrics_client0.csv" ]; then
        echo "  no metrics_client0.csv — skipping"
        continue
    fi

    # a client that died leaves a short CSV and skews the fleet averages,
    # so say so before scoring anything
    echo "--- completeness ---"
    wc -l "\$RUN"/metrics_client*.csv | head -n -1
    ERRS=\$(grep -l "Traceback" "\$RUN"/client*.log 2>/dev/null | wc -l)
    [ "\$ERRS" -gt 0 ] && echo "  WARNING: \$ERRS client log(s) contain tracebacks"

    # Dirichlet runs made before the client wrote its own distribution
    # files; a no-op for everything else
    python -m tools.write_distributions --logs "\$RUN" --if-missing \
        || echo "  could not regenerate distribution files"

    echo
    echo "--- round-level horizon ---"
    if ! python -m analysis.horizon --logs "\$RUN" --sweep --tau-sweep; then
        echo "  analysis.horizon failed"
        continue
    fi

    if [ -f "\$RUN/steps_client0.csv" ]; then
        echo
        echo "--- step-level horizon ---"
        python -m analysis.steps --logs "\$RUN" || echo "  analysis.steps failed"
    fi

    echo
    echo "--- summary ---"
    python -m analysis.compare "\$RUN" --out "\$RUN/compare" \
        || echo "  analysis.compare failed"
done

echo
echo "============================================================"
echo "Written per run: horizon.csv, horizon_sweep.csv, horizon_tau.csv,"
echo "compare_*.csv, and steps_horizon.csv where applicable."
EOF

echo "Done."
