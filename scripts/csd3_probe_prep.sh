#!/usr/bin/env bash
# Data staging for the reward-decodability probe on CSD3 (login node).
# Fetches everything the compute job needs, because CSD3 compute nodes
# may not have outbound internet. Run from the repo root AFTER
# scripts/csd3_setup.sh:
#
#   bash scripts/csd3_probe_prep.sh
#
# Stages: (1) the 340-replay human corpus -> data/replays/<game>/,
# (2) frozen Phase-4 checkpoints (warm s0 + cold s0 per game) from the
# public B2 bucket. Idempotent - already-fetched items are skipped.

set -euo pipefail

B2="https://f003.backblazeb2.com/file/arc-agi-3-replays-hasaan"
GAMES=(vc33 cd82 sb26 tn36 ls20 lf52)

echo "== [1/2] human replay corpus =="
if [ ! -d data/replays ]; then
  curl -fsSL -o replays-340.tar.gz "${B2}/replays-340.tar.gz"
  mkdir -p data
  tar xzf replays-340.tar.gz
  # normalize whichever top-level dir the tar used
  if [ -d replays ] && [ ! -d data/replays ]; then mv replays data/replays; fi
  rm -f replays-340.tar.gz
fi
ls data/replays | head -5
echo "   games with replays: $(ls data/replays | wc -l)"

echo "== [2/2] frozen Phase-4 checkpoints (warm s0 + cold s0) =="
declare -A RUNDIR=(
  [warm_s0]="phase4-proper/p4-GAME-s0-warm-98de390"
  [cold_s0]="phase4-fromscratch/p4-fromscratch-GAME-s0-a06c02f"
)
for arm in warm_s0 cold_s0; do
  for g in "${GAMES[@]}"; do
    ck="ckpt_${g}_${arm}"
    if [ -d "${ck}" ]; then echo "   ${ck} present"; continue; fi
    url="${B2}/${RUNDIR[$arm]/GAME/$g}/ckpt-final.tar.gz"
    echo "   fetch ${ck}"
    curl -fsSL -o "${ck}.tar.gz" "${url}" \
      && mkdir -p "${ck}" && tar xzf "${ck}.tar.gz" -C "${ck}" && rm -f "${ck}.tar.gz" \
      || echo "   !! fetch failed for ${ck} (continuing; job soft-fails that arm)"
  done
done

echo ""
echo "Staging done. Submit the probe job:"
echo "  sbatch scripts/probe_reward_csd3.sbatch"
