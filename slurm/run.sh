#!/bin/bash
#SBATCH --job-name=fl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --mail-type=ALL
#SBATCH --mail-user=25242748@students.lincoln.ac.uk
#SBATCH --time=22:00:00
#SBATCH --output=logs/slurm_%j.log
#SBATCH --error=logs/slurm_%j.err
#SBATCH --nodelist=hpc-novel-gpu[01-06]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --container-image=/home/users/mdevine/FL/itsdinok+fl-experiment+latest.sqsh
#SBATCH --container-mounts=/home/users/mdevine/FL:/workspace:rw
#SBATCH --container-workdir=/workspace
#
# One experiment per submission. Submit from the repository root; every
# argument goes straight to fcl.server and fcl.client, so nothing needs
# editing between ablations:
#
#   sbatch slurm/run.sh --dataset cifar100 --scenario split
#   sbatch slurm/run.sh --dataset pacs     --scenario domain --port 8081
#   sbatch slurm/run.sh --dataset cifar100 --scenario dirichlet --alpha 0.05 \
#                       --tag a005 --port 8082
#   sbatch slurm/run.sh --dataset cifar100 --scenario split --model resnet50
#
# Jobs that may share a node need different --port values. The container
# image and mount lines above are the same in every script in slurm/;
# change them together.

ARGS="$*"
echo "Experiment: $ARGS"

srun bash -s <<EOF
set -e
cd /workspace
export HOME=/workspace
export XDG_CACHE_HOME=/workspace/.cache
export TORCH_HOME=\${TORCH_HOME:-/workspace/.cache}
export GRPC_VERBOSITY=ERROR
export PYTHONUNBUFFERED=1

python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

# client count and log directory come from the same config the processes
# will use, so they cannot drift apart. This also rejects a mistyped flag
# before anything starts.
INFO=\$(python -m fcl.config --launch-info $ARGS)
read NC LOGDIR DATASET <<< "\$INFO"
echo "clients=\$NC logs=\$LOGDIR"
if ls "\$LOGDIR"/metrics_client*.csv > /dev/null 2>&1; then
    echo "\$LOGDIR already holds a run; pass a different --tag"
    exit 1
fi
mkdir -p "\$LOGDIR"

# fetch or verify the data and the model's pretrained weights once, so
# clients cannot race to download them
python -m fcl.datasets --download "\$DATASET"
python -m fcl.config --fetch-weights $ARGS

python -m fcl.server $ARGS > "\$LOGDIR/server_\${SLURM_JOB_ID}.log" 2>&1 &
sleep 30

NGPU=\$(nvidia-smi -L 2>/dev/null | wc -l); [ "\$NGPU" -lt 1 ] && NGPU=1
for i in \$(seq 0 \$((NC - 1))); do
    CUDA_VISIBLE_DEVICES=\$((i % NGPU)) \
        python -m fcl.client --cid \$i $ARGS \
        > "\$LOGDIR/client\${i}_\${SLURM_JOB_ID}.log" 2>&1 &
done
wait
echo "Finished. Score with: sbatch slurm/analyse.sh \$LOGDIR"
EOF
