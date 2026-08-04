#!/usr/bin/env bash
# Phase-5 shard 0: the first 3-game slice of the 18-game cold-arm sweep
# (README follow-on task 3), pinned so the run is named and reproducible
# rather than assembled ad hoc on a GPU box.
#
# Games: ar25 bp35 cn04 - positions 0..2 of the sorted GAMES default in
# launch_phase5_sweep_fromscratch.sh. tests/test_phase5_shard0.py asserts
# this slice against that list, so shard drift fails on a laptop.
#
# This is a thin delegator: all sweep logic (seeds, budget, preflight,
# fail detection, B2 upload, RHAE one-liners) lives in the harness. Do
# not add flags here; change the harness instead.
#
# Usage (from the repo root, on a training box):
#   bash scripts/launch_phase5_shard0.sh \
#       2>&1 | tee /workspace/logdir/p5-shard0-harness.log
#
# Cost at harness defaults: 3 games x 2 seeds x 500k steps = 6 runs,
# ~30h on a 5070-class GPU (~10h/M-steps). Resume-safe: completed runs
# (ckpt-final.tar.gz present) are skipped by the harness.

set -eo pipefail

SHARD0_GAMES=(ar25 bp35 cn04)

exec bash "$(dirname "$0")/launch_phase5_sweep_fromscratch.sh" "${SHARD0_GAMES[@]}"
