#!/bin/bash
#SBATCH --job-name=fl_fetch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/fetch_%j.log
#SBATCH --error=logs/fetch_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --container-image=/home/users/mdevine/FL/itsdinok+fl-experiment+latest.sqsh
#SBATCH --container-mounts=/home/users/mdevine/FL:/workspace:rw
#SBATCH --container-workdir=/workspace
#
# Downloads every dataset this node can reach into data/, and prints how
# to fetch the rest. Compute nodes often reach fewer hosts than the login
# node, so if something is reported unreachable, run the same thing there:
#   python -m tools.fetch_data --only <name>
#
#   sbatch slurm/fetch.sh                      # everything
#   sbatch slurm/fetch.sh --only pathmnist     # just these
#   sbatch slurm/fetch.sh --probe              # reachability report only
#
# Nothing here needs a GPU; drop --gres and switch partition if your
# cluster has a CPU queue.

ARGS="$*"

srun bash -s <<EOF
cd /workspace
export HOME=/workspace
export XDG_CACHE_HOME=/workspace/.cache
export TORCH_HOME=\${TORCH_HOME:-/workspace/.cache}
python -m tools.fetch_data $ARGS
EOF

echo "Done."
