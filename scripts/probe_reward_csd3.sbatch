#!/bin/bash
# Reward-decodability probe on CSD3 CPU (the HANDOFF decision gate).
#
# Question: if handed real positives (human level-up transitions), is
# "a level-clear fired here" linearly readable from the frozen world
# model's RSSM latent? Decodable => representation adequate, failure is
# reward scarcity => shaping/exploration, not TWISTER. Not decodable =>
# genuine representation gap => TWISTER's lever is on-target.
#
# Pipeline per (game, arm), all CPU (pattern: scripts/probe_arms.sbatch):
#   1. probe_collect_holdout.py --source human   (JAX-free; replays -> npz)
#   2. probe_dump_latents.py    --platform cpu   (frozen-WM observe pass)
#   3. probe_fit_probes.py                       (numpy linear probes:
#      level_id / transition / reward_imminence vs permuted-label control)
#
# Prereqs (login node): scripts/csd3_setup.sh, then scripts/csd3_probe_prep.sh.
# Submit from the repo root:  sbatch scripts/probe_reward_csd3.sbatch
#
#SBATCH --job-name=probe-reward
#SBATCH --account=BANERJEE-SL3-CPU
#SBATCH --partition=cclake
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.log

set -uo pipefail   # no -e: per-game soft-fail via run(), like probe_arms.sbatch

cd "${SLURM_SUBMIT_DIR:-$HOME/arc3-wm}"
source venv-csd3/bin/activate
export JAX_PLATFORMS=cpu
export OPERATION_MODE=offline
CD="--platform cpu --compute-dtype float32"
H=results/dynamics_probe/holdout
GAMES="vc33 cd82 sb26 tn36 ls20 lf52"
run(){ echo "+++ $*"; "$@" || echo "!!! FAILED: $*"; }

echo "=== stage 1: human holdouts (JAX-free) ==="
for g in ${GAMES}; do
  [ -f "${H}/${g}_human.npz" ] && { echo "   ${g} holdout present"; continue; }
  run python scripts/probe_collect_holdout.py --game "$g" --source human --outdir "$H"
done

for arm in warm_s0 cold_s0; do
  echo "=== stage 2+3: latents + fits (${arm}) ==="
  for g in ${GAMES}; do
    ck="ckpt_${g}_${arm}"
    [ -d "$ck" ] || { echo "   no ${ck}, skipping"; continue; }
    run python scripts/probe_dump_latents.py --game "$g" --source human \
      --ckpt "$ck" --holdout "${H}/${g}_human.npz" $CD \
      --outdir "results/dynamics_probe/latents_reward_${arm}"
  done
  run python scripts/probe_fit_probes.py \
    --latents-dir "results/dynamics_probe/latents_reward_${arm}" \
    --outdir "results/dynamics_probe/scored_reward_${arm}"
done

echo "=== DECISION GATE SUMMARY (transition + reward_imminence, vs control) ==="
python - <<'PY'
import json, os
for arm in ("warm_s0", "cold_s0"):
    p = f"results/dynamics_probe/scored_reward_{arm}/probe_fits.json"
    if not os.path.exists(p):
        print(arm, "no fits"); continue
    d = json.load(open(p))
    print(f"--- {arm} ---")
    for key, entry in sorted(d.items()):
        for name, fit in entry.get("probes", {}).items():
            if name.split("/")[0] in ("transition", "reward_imminence"):
                print(f"  {key:14s} {name:24s} bacc={fit.get('balanced_acc')} "
                      f"control={fit.get('perm_balanced_acc_mean')} "
                      f"above_control={fit.get('above_control')}")
PY

tar czf reward-probe-results.tar.gz results/dynamics_probe/scored_reward_* \
  && echo "bundle: $(pwd)/reward-probe-results.tar.gz  (scp this home)"
echo "=== DONE ==="
