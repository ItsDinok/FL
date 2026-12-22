#!/bin/bash
#SBATCH --job-name=fl_fetch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/fetch_%j.log
#SBATCH --error=logs/fetch_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --container-image=/home/users/mdevine/FL/itsdinok+fl-experiment+latest.sqsh
#SBATCH --container-mounts=/home/users/mdevine/FL:/workspace:rw
#SBATCH --container-workdir=/workspace
#
# Downloads every dataset the experiments use into data/, then checks that
# each one loads. Safe to rerun: anything already there is skipped.
#
#   sbatch slurm/fetch.sh                      # all nine (about 5 GB)
#   sbatch slurm/fetch.sh --only pacs eurosat  # just these
#   sbatch slurm/fetch.sh --probe              # which hosts this node reaches
#
# The end of logs/fetch_<jobid>.log lists every dataset as ready or
# MISSING, with how to get any that are missing. The job is marked FAILED
# if anything is missing, so `sacct` shows it at a glance.
#
# Nothing here needs a GPU; drop --gres and switch partition if your
# cluster has a CPU queue.

ARGS="$*"

srun bash -s <<EOF
cd /workspace
export HOME=/workspace
export XDG_CACHE_HOME=/workspace/.cache
export TORCH_HOME=\${TORCH_HOME:-/workspace/.cache}
export PYTHONUNBUFFERED=1

# Packages the image may lack: medmnist (the MedMNIST sets), pyarrow
# (PACS) and gdown (the PACS fallback). They install into /workspace/.local,
# which every job sees because HOME is /workspace, so the experiment runs
# can use medmnist too. The version caps stop pip replacing the numpy that
# torch and flwr were built against: flwr 1.11 needs numpy below 2, and
# pyarrow 21 onwards needs numpy 2.
echo "--- checking extra packages ---"
python -m pip install --user --quiet --disable-pip-version-check \
    "numpy<2" "pyarrow<21" medmnist gdown \
    || echo "WARNING: pip install failed; datasets that need these packages will show as MISSING"

echo
python -m tools.fetch_data $ARGS
EOF
STATUS=$?

echo
echo "Disk used by data/: $(du -sh data 2>/dev/null | cut -f1)"
exit $STATUS
