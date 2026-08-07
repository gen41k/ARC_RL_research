#!/usr/bin/env bash
# Phase 5 from-scratch (cold-arm) sweep harness - the 18 public games the
# Phase-4 study never trained on, x 2 seeds x 500k env-steps, stock DV3,
# NO warm-start. Byte-faithful copy of
# scripts/launch_phase4_expansion_fromscratch.sh; the differences are:
#   - GAMES defaults to the 18 unstudied public games (PUBLIC_GAMES minus
#     the Phase-4 six and the tu93 pilot); pass game ids as arguments to
#     run a shard of the sweep on one box (see Usage).
#   - SHA7 is git-HEAD-derived (like launch_phase4_fromscratch.sh), NOT
#     pinned: Phase 5 is a new experiment generation with no existing
#     artifact names to match. Comparability to the Phase-4 cold arm comes
#     from the identical config stack (size12m arc3, 500k steps, seeds 0/1),
#     which is asserted by the shared launcher, not by the name suffix.
#   - Run names/prefixes use p5-/phase5- so Phase-4 aggregation scripts
#     (analysis/build_p4_combined.py, scripts/build_benchmark_table.py)
#     are untouched; registering the phase5-fromscratch/ prefix there is
#     the analysis half of README follow-on task 3.
#   - environment_files/<game>/ presence is preflighted for every game in
#     the shard BEFORE the first run, because unlike the Phase-4 set the
#     sweep games are not cached by cache_env_files.py's default set.
#
# Run from the repo root on a training box. Substrate smoke must pass first.
#
# Usage:
#   bash scripts/launch_phase5_sweep_fromscratch.sh \
#       2>&1 | tee /workspace/logdir/p5-sweep-fromscratch-harness.log   # all 18
#   bash scripts/launch_phase5_sweep_fromscratch.sh ar25 bp35 cn04 \
#       2>&1 | tee /workspace/logdir/p5-shard0-harness.log             # one shard
#
# Sharding: runs are fully independent (no NCCL), so split GAMES across
# boxes however wallclock demands; ~10h/M-steps on a 5070 puts a 3-game
# shard (6 runs) around 30h. WALLCLOCK_CEILING_SEC guards each shard.
#
# RHAE caveat: human baselines cover 129/183 levels (>=2 first-time
# completers); some sweep games have thin coverage, so per-game RHAE
# lines may be partial. compute_rhae soft-fails per game either way.
#
# Soft-fail policy: RHAE=0 / no levels cleared is a valid scientific outcome and
# does NOT stop the harness. Hard-fail (non-zero exit, NaN, OOM, CUDA error,
# Arcade crash) DOES stop the harness - see CLAUDE.md Risks-4.

set -eo pipefail

SHA7="$(git rev-parse --short=7 HEAD 2>/dev/null || echo nogit)"
BUCKET="arc-agi-3-replays-hasaan"
BASELINES="data/human_baselines.json"
# PUBLIC_GAMES minus the Phase-4 six (vc33 sb26 cd82 tn36 ls20 lf52) and
# the tu93 pilot; sorted. tests/test_phase5_sweep_script.py asserts this
# partition against arc3_wm.PUBLIC_GAMES, so a drifted list fails CI, not
# a GPU box.
GAMES=(ar25 bp35 cn04 dc22 ft09 g50t ka59 lp85 m0r0 r11l re86 s5i5 sc25 sk48 sp80 su15 tr87 wa30)
if (( $# > 0 )); then
  GAMES=("$@")
fi
SEEDS=(0 1)
STEPS=500000
WALLCLOCK_CEILING_SEC="${WALLCLOCK_CEILING_SEC:-$((48 * 3600))}"   # per-shard; override per box
# LOGROOT: run/log directory root. /workspace/logdir on Vast; override on
# HPC (e.g. LOGROOT=$RDS/arc3-wm-logdir on CSD3, no /workspace there).
LOGROOT="${LOGROOT:-/workspace/logdir}"
# SKIP_B2=1: no b2 CLI required and no uploads; artifacts stay in LOGROOT.
# For clusters without B2 credentials - rsync the logdir off afterwards.
SKIP_B2="${SKIP_B2:-0}"
# EXTRA_FLAGS: appended verbatim to every launch_pergame.py call. Escape
# hatch for host-specific config overrides, e.g. Blackwell GPUs with the
# pinned jax 0.4.33 cannot compile bf16 (LLVM "Unsupported conversion
# from bf16 to f16"): EXTRA_FLAGS="--jax.compute_dtype float32". Record
# any use in the run notes - it is a config deviation from the A100 arm.
EXTRA_FLAGS="${EXTRA_FLAGS:-}"

export WANDB_PROJECT="arc3-wm-sprint"
export WANDB_ENTITY="hasofocus-university-of-the-west-of-england"
export WANDB_NOTES="Phase 5 sweep from-scratch (cold, no warm-start), stock DV3, sha=${SHA7}"

start_all=$(date +%s)
SUMMARIES=()

run_one() {
  local game="$1" seed="$2"
  local run_name="p5-fromscratch-${game}-s${seed}-${SHA7}"
  local logdir="${LOGROOT}/${run_name}"
  local b2_prefix="phase5-fromscratch/${run_name}"
  local stdout_log="${logdir}.log"

  # Resume: skip if ckpt-final.tar.gz already exists from a previous attempt.
  if [[ -f "${logdir}/ckpt-final.tar.gz" ]]; then
    echo "[$(date -Iseconds)] SKIP: ${run_name} already complete (ckpt-final.tar.gz present)"
    return 0
  fi

  export WANDB_NAME="${run_name}"
  export WANDB_RUN_GROUP="p5-${game}-cold"
  export WANDB_TAGS="phase-5,arm:cold,game:${game},seed:${seed},from-scratch,sweep"

  echo "==========================================="
  echo "[$(date -Iseconds)] Starting ${run_name}"
  echo "  logdir    = ${logdir}"
  echo "  b2_prefix = ${b2_prefix}"
  echo "==========================================="

  local start_run end_run wallclock wallclock_min exit_code
  start_run=$(date +%s)

  if (( start_run - start_all > WALLCLOCK_CEILING_SEC )); then
    echo "FATAL: cumulative wallclock exceeded ${WALLCLOCK_CEILING_SEC}s before ${run_name}. Halting."
    exit 2
  fi

  set +e
  python scripts/launch_pergame.py \
    --logdir "${logdir}" \
    --configs size12m arc3 \
    --task "arc3_${game}" \
    --seed "${seed}" \
    --script train_eval \
    --run.steps "${STEPS}" \
    --run.log_every 30 \
    --run.save_every 600 \
    ${EXTRA_FLAGS} \
    2>&1 | tee "${stdout_log}"
  exit_code="${PIPESTATUS[0]}"
  set -e

  end_run=$(date +%s)
  wallclock=$((end_run - start_run))
  wallclock_min=$((wallclock / 60))

  if [[ "${exit_code}" -ne 0 ]]; then
    echo "FATAL: ${run_name} exited ${exit_code}. Stopping harness."
    exit "${exit_code}"
  fi
  # Surgical fail detection: startup `replay_ratio nan` and `fps/train 0`
  # are benign DV3 artifacts before training updates fire. Flag only:
  #   (a) train losses going NaN in any logged window
  #   (b) explicit error tokens (Traceback, OOM, CUDA error, Arcade crash)
  if grep -qE "train/loss/[A-Za-z]+ nan" "${stdout_log}"; then
    echo "FATAL: ${run_name} train loss went NaN. Stopping harness."
    grep -nE "train/loss/[A-Za-z]+ nan" "${stdout_log}" | head -10
    exit 1
  fi
  if grep -qiE "(Traceback|OOM|out of memory|CUDA error|Arcade crash)" "${stdout_log}"; then
    echo "FATAL: ${run_name} stdout shows Traceback/OOM/CUDA-error/Arcade-crash. Stopping harness."
    grep -niE "(Traceback|OOM|out of memory|CUDA error|Arcade crash)" "${stdout_log}" | head -10
    exit 1
  fi

  # DV3 writes ckpt as a directory + 22-byte 'latest' pointer file; tar both.
  local ckpt_dir
  ckpt_dir=$(ls -1 "${logdir}/ckpt/" | grep -v '^latest$' | head -1 || true)
  if [[ -z "${ckpt_dir}" ]]; then
    echo "FATAL: no checkpoint directory in ${logdir}/ckpt/. Stopping harness."
    exit 1
  fi
  tar czf "${logdir}/ckpt-final.tar.gz" -C "${logdir}/ckpt" "${ckpt_dir}" latest

  if [[ "${SKIP_B2}" != "1" ]]; then
    b2 file upload "${BUCKET}" "${logdir}/ckpt-final.tar.gz"      "${b2_prefix}/ckpt-final.tar.gz"
    b2 file upload "${BUCKET}" "${stdout_log}"                    "${b2_prefix}/launch.log"
    b2 file upload "${BUCKET}" "${logdir}/metrics.jsonl"          "${b2_prefix}/metrics.jsonl"
    b2 file upload "${BUCKET}" "${logdir}/eval_episodes.jsonl"    "${b2_prefix}/eval_episodes.jsonl"
  else
    echo "SKIP_B2=1: artifacts kept locally under ${logdir}"
  fi

  local rhae_line
  rhae_line=$(python scripts/compute_rhae.py \
    --episodes-file "${logdir}/eval_episodes.jsonl" \
    --game-id "${game}" \
    --baselines "${BASELINES}" \
    --step "${STEPS}" 2>&1 | tail -1) || rhae_line="(compute_rhae failed)"

  local cum_wallclock cum_min summary
  cum_wallclock=$(( $(date +%s) - start_all ))
  cum_min=$((cum_wallclock / 60))
  summary="${run_name}: ${rhae_line} | wallclock=${wallclock_min}min cum=${cum_min}min"
  echo "[$(date -Iseconds)] ONE-LINER: ${summary}"
  SUMMARIES+=("${summary}")
}

PREFLIGHT_TOOLS=(python tar git)
[[ "${SKIP_B2}" != "1" ]] && PREFLIGHT_TOOLS+=(b2)
for tool in "${PREFLIGHT_TOOLS[@]}"; do
  command -v "${tool}" >/dev/null 2>&1 || { echo "FATAL: ${tool} not on PATH"; exit 1; }
done
mkdir -p "${LOGROOT}"
[[ -f "${BASELINES}" ]] || { echo "FATAL: ${BASELINES} missing"; exit 1; }
[[ -f scripts/launch_pergame.py ]] || { echo "FATAL: scripts/launch_pergame.py missing - wrong cwd?"; exit 1; }

# Preflight the whole shard before burning GPU time: every game id must be
# a public game, and every game's env files must already be cached.
python - "${GAMES[@]}" <<'PY'
import sys
from arc3_wm.registration import PUBLIC_GAMES
unknown = [g for g in sys.argv[1:] if g not in PUBLIC_GAMES]
if unknown:
    sys.exit(f"FATAL: unknown game id(s) {unknown}; see arc3_wm.PUBLIC_GAMES")
PY
for game in "${GAMES[@]}"; do
  [[ -d "environment_files/${game}" ]] || {
    echo "FATAL: environment_files/${game}/ not cached. Run: python scripts/cache_env_files.py ${GAMES[*]}"
    exit 1
  }
done

for game in "${GAMES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    run_one "${game}" "${seed}"
  done
done

echo ""
echo "============= PHASE 5 SWEEP FROM-SCRATCH COMPLETE ================"
echo "Cumulative wallclock: $(( ($(date +%s) - start_all) / 60 )) min"
echo ""
for s in "${SUMMARIES[@]}"; do
  echo "  ${s}"
done
echo "============= END ==============================================="
