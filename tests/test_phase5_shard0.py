"""Spec for scripts/launch_phase5_shard0.sh's pinned game slice.

The shard script hard-codes 3 game ids so a GPU-box invocation needs no
arguments and the shard composition is recorded in git. This test pins
that trio to the canonical source: the first 3 games of the sorted
18-game GAMES default in launch_phase5_sweep_fromscratch.sh (itself
spec-tested against PUBLIC_GAMES in test_phase5_sweep_script.py). A
typo, reorder, or harness-list change fails here on a laptop instead of
training the wrong games for 30 GPU-hours.
"""
from __future__ import annotations

import re
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
_SHARD = _SCRIPTS / "launch_phase5_shard0.sh"
_HARNESS = _SCRIPTS / "launch_phase5_sweep_fromscratch.sh"

SHARD_SIZE = 3


def _parsed_array(path: Path, name: str) -> list[str]:
    match = re.search(
        rf"^{name}=\(([a-z0-9 ]+)\)$", path.read_text(), flags=re.MULTILINE
    )
    assert match, f"{name}=(...) array not found in {path.name}"
    return match.group(1).split()


def test_script_exists_and_is_strict_bash():
    text = _SHARD.read_text()
    assert text.startswith("#!/usr/bin/env bash")
    assert "set -eo pipefail" in text


def test_shard0_is_first_slice_of_harness_default():
    shard = _parsed_array(_SHARD, "SHARD0_GAMES")
    sweep = _parsed_array(_HARNESS, "GAMES")
    assert shard == sweep[:SHARD_SIZE], (
        f"shard 0 must be the first {SHARD_SIZE} games of the harness "
        f"GAMES default; got {shard}, expected {sweep[:SHARD_SIZE]}"
    )


def test_shard0_delegates_to_harness():
    """All sweep logic stays in the harness; the shard only selects games."""
    text = _SHARD.read_text()
    assert "launch_phase5_sweep_fromscratch.sh" in text
    assert re.search(r'^exec bash .*"\$\{SHARD0_GAMES\[@\]\}"$', text, re.MULTILINE), (
        "shard script must exec the harness with the pinned game array"
    )
