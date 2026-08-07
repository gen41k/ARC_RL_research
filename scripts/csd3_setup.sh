#!/usr/bin/env bash
# One-time setup for the Phase-5 sweep on Cambridge CSD3 (Wilkes3, A100 GPUs).
# Run ON A LOGIN NODE from the repo root after cloning:
#
#   git clone https://github.com/gen41k/arc3-wm.git && cd arc3-wm
#   export ARC_API_KEY=<your key from https://three.arcprize.org>
#   bash scripts/csd3_setup.sh
#
# What it does: pinned dreamerv3 checkout, Python 3.11 venv with the CUDA
# JAX stack the checkpoints/config expect, editable arc3_wm install, and
# OFFLINE game-file caching for the shard-0 games (login nodes have
# internet; compute nodes may not - cache here, not in the job).
#
# Adjust the `module load` lines to whatever `module avail python` shows
# on your account; any Python 3.11.x works (JAX 0.4.33 needs <=3.12).

set -euo pipefail

DV3_COMMIT="b65cf81a6fb13625af8722127459283f899a35d9"   # matches probe_gh200_setup.sh
SHARD_GAMES=(ar25 bp35 cn04)

echo "== [1/5] pinned dreamerv3 into third_party/ =="
if [ ! -d third_party/dreamerv3/.git ]; then
  mkdir -p third_party
  git clone https://github.com/danijar/dreamerv3.git third_party/dreamerv3
fi
git -C third_party/dreamerv3 checkout --quiet "${DV3_COMMIT}"
echo "   dreamerv3 at $(git -C third_party/dreamerv3 rev-parse --short HEAD)"

echo "== [2/5] Python 3.11 venv =="
module purge || true
module load rhel8/default-amp 2>/dev/null || true
module load python/3.11.0-icl 2>/dev/null || module load python/3.11 2>/dev/null || true
python3.11 -m venv venv-csd3
source venv-csd3/bin/activate
pip install -q -U pip

echo "== [3/5] JAX CUDA stack (install order matters - see requirements-probe.txt) =="
pip install "jax[cuda12]==0.4.33"
pip install "numpy<2" "chex==0.1.87" "optax==0.2.3" einops jaxtyping
pip install "elements>=3.19.1" "ninjax>=3.5.1" "portal>=3.5.0" "scope>=0.4.4" "granular>=0.20.3"
pip install gymnasium
pip install --ignore-requires-python "arcengine==0.9.3" "arc-agi==0.9.8"

echo "== [4/5] arc3_wm editable install + .env =="
pip install -e . --no-deps
if [ ! -f .env ]; then
  : "${ARC_API_KEY:?export ARC_API_KEY before running (needed once, for caching)}"
  printf 'ARC_API_KEY=%s\nOPERATION_MODE=offline\n' "${ARC_API_KEY}" > .env
fi

echo "== [5/5] cache shard game files (login node has internet) =="
python scripts/cache_env_files.py "${SHARD_GAMES[@]}"

echo ""
echo "Setup done. Sanity check GPU JAX from a compute node, then submit:"
echo "  sbatch --account=<YOUR-PROJECT>-GPU scripts/launch_phase5_csd3.sbatch"
