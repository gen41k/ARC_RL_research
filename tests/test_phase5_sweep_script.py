"""Spec for scripts/launch_phase5_sweep_fromscratch.sh's game list.

The harness is bash, so its GAMES default cannot import PUBLIC_GAMES;
it hard-codes the 18 unstudied public games. This test re-derives that
set from the canonical sources and asserts the partition:

    phase5 sweep games  =  PUBLIC_GAMES  -  cache_env_files.DEFAULT_GAMES

(DEFAULT_GAMES is the Phase-4 six plus the tu93 pilot - exactly the
games the study already trained.) A game added to PUBLIC_GAMES, or a
typo in the bash array, fails here on a laptop instead of surfacing as
a wasted launch on a GPU box.

Parsing note: the GAMES default is a single-line bash array literal;
the shard override (GAMES=("$@")) does not match the parsed pattern
because its elements are not bare game ids.
"""
from __future__ import annotations

import re
from pathlib import Path

from arc3_wm.registration import PUBLIC_GAMES
from scripts.cache_env_files import DEFAULT_GAMES

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "launch_phase5_sweep_fromscratch.sh"
)


def _parsed_default_games() -> list[str]:
    text = _SCRIPT.read_text()
    match = re.search(r"^GAMES=\(([a-z0-9 ]+)\)$", text, flags=re.MULTILINE)
    assert match, "GAMES=(...) default array not found in the harness"
    return match.group(1).split()


def test_script_exists_and_is_strict_bash():
    text = _SCRIPT.read_text()
    assert text.startswith("#!/usr/bin/env bash")
    assert "set -eo pipefail" in text


def test_sweep_games_partition_public_games():
    sweep = _parsed_default_games()
    assert set(sweep) & set(DEFAULT_GAMES) == set(), (
        "sweep list overlaps already-studied games"
    )
    assert set(sweep) | set(DEFAULT_GAMES) == set(PUBLIC_GAMES), (
        "sweep + studied games must partition the 25 public games"
    )
    assert len(sweep) == len(set(sweep)), "duplicate game id in sweep list"


def test_sweep_games_sorted_for_stable_shard_boundaries():
    sweep = _parsed_default_games()
    assert sweep == sorted(sweep), (
        "keep the sweep list sorted: shard assignments in run logs are "
        "reconstructed from positions in this list"
    )


def test_run_names_use_phase5_prefixes():
    """p5-/phase5- naming keeps Phase-4 aggregation globs untouched."""
    text = _SCRIPT.read_text()
    assert 'run_name="p5-fromscratch-' in text
    assert 'b2_prefix="phase5-fromscratch/' in text
