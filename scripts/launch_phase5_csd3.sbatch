#!/usr/bin/env bash
# Phase-5 shard-0 sweep on Cambridge CSD3 (Wilkes3 ampere partition).
# One array task per game; each task runs both seeds sequentially through
# the standard harness (LOGROOT + SKIP_B2 overrides, no other divergence).
#
# Submit from the repo root AFTER scripts/csd3_setup.sh has been run:
#
#   sbatch --account=<YOUR-PROJECT>-GPU scripts/launch_phase5_csd3.sbatch
#
# Fill in --account (find yours with `mybalance`). 2 runs x ~4h on an
# A100 fits well inside the 12h limit. Artifacts land in
# $LOGROOT (default: ~/rds/hpc-work/arc3-wm-logdir); rsync them off and
# score locally with scripts/build_benchmark_table.py.
#
#SBATCH --job-name=p5-shard0
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --time=12:00:00
#SBATCH --array=0-2
#SBATCH --output=p5-shard0-%a.out

set -euo pipefail

GAMES=(ar25 bp35 cn04)   # keep in sync with scripts/launch_phase5_shard0.sh
GAME="${GAMES[$SLURM_ARRAY_TASK_ID]}"

module purge || true
module load rhel8/default-amp 2>/dev/null || true
source venv-csd3/bin/activate

export LOGROOT="${LOGROOT:-$HOME/rds/hpc-work/arc3-wm-logdir}"
export SKIP_B2=1
export WANDB_MODE="${WANDB_MODE:-offline}"   # compute nodes may lack internet
export WALLCLOCK_CEILING_SEC=$((11 * 3600))  # stay under the 12h SLURM limit

echo "array task ${SLURM_ARRAY_TASK_ID}: game=${GAME} logroot=${LOGROOT}"
nvidia-smi || true
python -c "import jax; print('jax devices:', jax.devices())"

bash scripts/launch_phase5_sweep_fromscratch.sh "${GAME}"
