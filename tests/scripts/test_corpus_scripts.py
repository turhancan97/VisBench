"""The corpus matrix is defined in two files, and they must agree.

`scripts/build_corpus.sh` holds one `probe_<name>` function per probe and lists
them in `ALL_PROBES`; `slurm/corpus.sbatch` holds its own `PROBES` array, which
it multiplies by the backbone list to size the array job. Neither file can see
the other, and the failure when they disagree is the one the sbatch's own guard
was written to prevent and cannot catch: a probe missing from `PROBES` is simply
never scheduled, the matrix stays *self-consistently* the wrong size, and every
comparability group in the resulting corpus still holds every backbone.

That is not hypothetical. `corner` shipped in 8b, was added to `ALL_PROBES` and
not to `PROBES`, and sat unschedulable through v0.9.0.

These are string-scraping tests because the definitions are shell arrays. That
is worth it here: the alternative is a third place defining the matrix.
"""

import re
from pathlib import Path

import pytest

from visbench import list_probes

ROOT = Path(__file__).resolve().parents[2]
BUILD_CORPUS = ROOT / "scripts" / "build_corpus.sh"
SBATCH = ROOT / "slurm" / "corpus.sbatch"


def _bash_array(text: str, name: str) -> list[str]:
    """Read `NAME=(\n  a\n  b\n)` out of a shell script, comments stripped."""
    match = re.search(rf"^{name}=\(\n(.*?)^\)$", text, re.MULTILINE | re.DOTALL)
    assert match is not None, f"no {name}=( ... ) array found"
    entries = []
    for line in match.group(1).splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            entries.append(line)
    return entries


@pytest.fixture(scope="module")
def all_probes() -> list[str]:
    return _bash_array(BUILD_CORPUS.read_text(), "ALL_PROBES")


@pytest.fixture(scope="module")
def sbatch_probes() -> list[str]:
    return _bash_array(SBATCH.read_text(), "PROBES")


def test_the_two_probe_lists_are_identical(all_probes, sbatch_probes):
    """Same probes, same order.

    Order matters as well as membership: the sbatch derives its probe from
    `index / len(backbones)`, so a reordering would silently relabel which task
    ran which probe when a partial array is resubmitted against logged indices.
    """
    assert sbatch_probes == all_probes


def test_the_corpus_covers_every_registered_probe(all_probes):
    """A probe that ships without a corpus row is absent from every board.

    `list_probes()` is the registry the CLI and the leaderboard both read, so
    this is the check that a new probe cannot be added without deciding what it
    would be measured on.
    """
    assert sorted(all_probes) == sorted(list_probes())


def test_every_listed_probe_has_a_builder(all_probes):
    """`build_corpus.sh` warns and continues on an unknown probe, rather than
    failing — the right behaviour in a loop, and one that turns a typo in
    `ALL_PROBES` into a probe silently missing from the corpus."""
    text = BUILD_CORPUS.read_text()
    for probe in all_probes:
        assert f"probe_{probe}()" in text, f"ALL_PROBES names {probe}, no probe_{probe}()"


# -- merge_corpus.sh ---------------------------------------------------------
#
# The corpus is widened one board at a time, so `results/corpus/parts/` holds
# only the most recent board. `merge_corpus.sh` originally rebuilt the corpus
# with `cat parts/*.jsonl > corpus`, which was right exactly once -- at 6e-2,
# when one array produced the whole matrix -- and became silently destructive
# as soon as the corpus outgrew a single run. Measured on 2026-08-28: 12
# orientation parts against a 180-record, 15-board corpus, so a rebuild would
# have dropped 168 records and 14 boards without an error. The generated tables
# would simply have rendered fewer boards, and every board still present would
# still have held every backbone -- the same shape of invisible gap the sbatch
# array guard exists for.
#
# These run the real script, because the failure was in what it *did* and a
# string-scraping test would have passed against the destructive version.

MERGE_CORPUS = ROOT / "scripts" / "merge_corpus.sh"
CORPUS = ROOT / "results" / "corpus" / "visbench.jsonl"


@pytest.fixture
def corpus_lines() -> list[str]:
    """Real records, so the script's own validation pass has something to parse."""
    lines = CORPUS.read_text().splitlines()
    assert len(lines) >= 4, "the committed corpus is unexpectedly small"
    return lines


def _run_merge(parts: Path, corpus: Path, **env_extra: str):
    import os
    import subprocess

    env = {**os.environ, "PARTS": str(parts), "CORPUS": str(corpus), **env_extra}
    return subprocess.run(
        ["bash", str(MERGE_CORPUS)], capture_output=True, text=True, env=env, check=False
    )


def test_merging_a_single_board_does_not_delete_the_others(tmp_path, corpus_lines):
    """The regression: parts/ holds one board, the corpus holds many."""
    parts = tmp_path / "parts"
    parts.mkdir()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(corpus_lines[:4]) + "\n")
    (parts / "probe__backbone.jsonl").write_text("\n".join(corpus_lines[4:6]) + "\n")

    result = _run_merge(parts, corpus)
    assert result.returncode == 0, result.stderr

    merged = corpus.read_text().splitlines()
    for line in corpus_lines[:4]:
        assert line in merged, "merging a single board deleted records already in the corpus"
    for line in corpus_lines[4:6]:
        assert line in merged, "the new part was not merged in"


def test_merging_twice_adds_nothing(tmp_path, corpus_lines):
    """Idempotent by exact line, which is what makes a re-merge safe to run."""
    parts = tmp_path / "parts"
    parts.mkdir()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(corpus_lines[:4]) + "\n")
    (parts / "probe__backbone.jsonl").write_text("\n".join(corpus_lines[4:6]) + "\n")

    assert _run_merge(parts, corpus).returncode == 0
    once = corpus.read_text()
    assert _run_merge(parts, corpus).returncode == 0
    assert corpus.read_text() == once


def test_rebuild_is_still_available_and_explicit(tmp_path, corpus_lines):
    """The 6e-2 behaviour is kept for the case it was written for, behind a flag.

    It has to stay reachable -- a full-matrix array with a corpus to replace is
    a real workflow -- but it must be asked for, since it is the destructive one.
    """
    parts = tmp_path / "parts"
    parts.mkdir()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(corpus_lines[:4]) + "\n")
    (parts / "probe__backbone.jsonl").write_text("\n".join(corpus_lines[4:6]) + "\n")

    assert _run_merge(parts, corpus, REBUILD="1").returncode == 0
    merged = corpus.read_text().splitlines()
    assert merged == corpus_lines[4:6], "REBUILD should replace the corpus with the parts"


# -- VISBENCH_PROBES --------------------------------------------------------
#
# The matrix is re-run one slice at a time, and the v8 `training` re-run needed
# eight of the seventeen probes against all twelve backbones. Without a probe
# override that is `VISBENCH_PARTIAL=1` plus a hand-computed list of 96 array
# indices -- which switches off the count guard for exactly the run big enough
# to want it. These run the real script, because what is being checked is the
# arithmetic it does, not the text it contains.


@pytest.fixture(scope="module")
def stub_checkout(tmp_path_factory) -> Path:
    """A directory the sbatch accepts as a checkout: `pyproject.toml` + `.venv/`.

    Pointing `VISBENCH_REPO` at the real repository passes locally and fails on
    CI, which installs the package into the runner's own environment and has no
    `.venv/` at all -- so the script's "Not a VisBench checkout" guard fires
    before it reaches the arithmetic under test. That is the same shape as the
    optional-extra trap `CONTRIBUTING.md` documents: a test that silently
    depends on something present only on a developer's machine.

    A stub is enough because every case here is refused at the index or count
    guard, which run before the script sources the venv or reads any repo file.
    """
    root = tmp_path_factory.mktemp("checkout")
    (root / "pyproject.toml").write_text("")
    (root / ".venv").mkdir()
    return root


def _run_sbatch(stub_checkout: Path, **env_extra: str):
    import os
    import subprocess

    env = {
        **os.environ,
        "VISBENCH_REPO": str(stub_checkout),
        # Not a real submission; every case below is refused before the script
        # reaches `source .venv/bin/activate`.
        "SLURM_ARRAY_TASK_ID": "0",
        **env_extra,
    }
    return subprocess.run(
        ["bash", str(SBATCH)], capture_output=True, text=True, env=env, check=False
    )


def test_an_unknown_probe_in_the_override_is_refused_by_name(stub_checkout):
    """`build_corpus.sh` warns and continues on an unknown probe, which is right
    for a loop and wrong here: a typo would cost a queued GPU task and leave an
    empty part file indistinguishable from a probe nobody asked for."""
    result = _run_sbatch(stub_checkout, VISBENCH_PROBES="depth sufrace_normal")
    assert result.returncode == 1
    assert "sufrace_normal" in result.stderr
    assert "surface_normal" in result.stderr, "the refusal should list the known probes"


def test_the_override_narrows_the_matrix_the_guard_sizes_on(stub_checkout):
    """The point of the override: index 4 is inside the full 17-probe matrix and
    outside a two-probe one, so the guard must refuse it."""
    # SLURM_ARRAY_TASK_MAX is set deliberately inconsistent as well, so that if
    # the override is ever ignored the *count* guard refuses the submission
    # instead of the script falling through to `source .venv/bin/activate` and
    # running a real probe inside the test suite.
    result = _run_sbatch(
        stub_checkout,
        VISBENCH_PROBES="depth surface_normal",
        SLURM_ARRAY_TASK_ID="4",
        SLURM_ARRAY_TASK_MAX="0",
        SLURM_ARRAY_TASK_COUNT="1",
    )
    assert result.returncode == 1
    assert "4-task matrix" in result.stderr
    assert "2 probes x 2 backbones" in result.stderr


def test_the_count_guard_still_fires_under_an_override(stub_checkout):
    """VISBENCH_PARTIAL remains the only way to submit a deliberate gap, so
    narrowing the probe list must not become a way around the guard."""
    result = _run_sbatch(
        stub_checkout,
        VISBENCH_PROBES="depth surface_normal",
        SLURM_ARRAY_TASK_MAX="16",
        SLURM_ARRAY_TASK_COUNT="17",
    )
    assert result.returncode == 1
    assert "the matrix is 4 tasks" in result.stderr


def test_the_default_matrix_is_unchanged_by_the_override_existing(sbatch_probes, stub_checkout):
    """With VISBENCH_PROBES unset the matrix is the full list, so the override
    cannot silently shrink an ordinary submission."""
    # One past the end of the full matrix, which is refused by the index guard
    # before anything is sourced or run.
    result = _run_sbatch(stub_checkout, SLURM_ARRAY_TASK_ID=str(len(sbatch_probes) * 2))
    assert result.returncode == 1
    assert f"{len(sbatch_probes) * 2}-task matrix" in result.stderr


# -- SEEDS ------------------------------------------------------------------
#
# `SEEDS=5 RESULTS=results/controls/seeds/<probe>.jsonl scripts/build_corpus.sh`
# re-runs each (probe, backbone) at several seeds (20b). It lives in this script
# rather than a per-probe sweep script so a sweep re-fits the *published* flags,
# and that convenience puts a destructive command one environment variable away:
# `seed` is not in `comparability_key`, so sweep rows merged into the corpus are
# rankable rows inside the published board's own group.
#
# These run the real script under `DRY_RUN`, because what is being checked is
# which commands it emits and which it refuses to emit at all.


def _run_build(*probes: str, **env_extra: str):
    import os
    import subprocess

    env = {**os.environ, "DRY_RUN": "1", "BACKBONES": "dinov2_vits14", **env_extra}
    return subprocess.run(
        ["bash", str(BUILD_CORPUS), *(probes or ("classification",))],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_the_corpus_path_passes_no_seed_flag():
    """SEEDS=1 is the corpus, and must be what the script always emitted.

    A loop that passed `--seed 0` explicitly would produce records that agree
    with the published ones rather than commands identical to the ones that
    produced them, and the difference is invisible until something changes the
    default.
    """
    result = _run_build()
    assert result.returncode == 0, result.stderr
    assert "--seed" not in result.stdout
    assert "visbench run classification --backbone dinov2_vits14" in result.stdout


def test_a_sweep_passes_each_seed_exactly_once():
    result = _run_build(SEEDS="3", RESULTS="results/controls/seeds/classification.jsonl")
    assert result.returncode == 0, result.stderr
    for seed in (0, 1, 2):
        assert result.stdout.count(f"--seed {seed} ") == 1, result.stdout
    assert "--seed 3" not in result.stdout


def test_a_seed_sweep_is_refused_against_the_corpus():
    """The one that matters: the corpus is append-only, so there is no undo."""
    result = _run_build(SEEDS="5")
    assert result.returncode == 1
    assert "comparability_key" in result.stderr
    assert "visbench run" not in result.stdout, "a refused sweep must run nothing"


def test_a_seed_sweep_is_refused_while_publishing():
    """Five seeds share one repo id, so the surviving head is whichever finished last."""
    result = _run_build(
        SEEDS="5",
        RESULTS="results/controls/seeds/classification.jsonl",
        PUSH_TO="someone",
    )
    assert result.returncode == 1
    assert "PUSH_TO" in result.stderr
    assert "visbench run" not in result.stdout


def test_a_zero_seed_sweep_is_refused():
    """`SEEDS=0` would silently run nothing and report a completed sweep."""
    result = _run_build(SEEDS="0", RESULTS="results/controls/seeds/classification.jsonl")
    assert result.returncode == 1
    assert "visbench run" not in result.stdout


def test_the_standardised_rates_are_the_ones_the_sweep_chose():
    """build_corpus.sh's STANDARDIZED_LR is a copy of 25b-1's CHOSEN_RATES (#172).

    A shell script cannot import the table, so it is copied -- and pinned here,
    because a drifted rate would re-run a board at a rate no sweep chose.
    """
    import re
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from analyse_lr_sweep import CHOSEN_RATES, STOPPED

    text = (ROOT / "scripts" / "build_corpus.sh").read_text(encoding="utf-8")
    block = re.search(r"declare -A STANDARDIZED_LR=\((.*?)\n\)", text, re.DOTALL)
    assert block is not None
    table = {k: float(v) for k, v in re.findall(r"\[(\w+)\]=([0-9.e-]+)", block.group(1))}
    assert table == CHOSEN_RATES
    assert not set(table) & set(STOPPED)


def test_save_dir_saves_each_trained_head_to_its_own_file(tmp_path):
    """25c: heads are saved and checked before an upload into a public repo."""
    out = _run_build(
        "depth",
        "retrieval",
        SAVE_DIR=str(tmp_path / "heads"),
        RESULTS=str(tmp_path / "r.jsonl"),
    )
    assert out.returncode == 0, out.stderr
    commands = [line for line in out.stdout.splitlines() if line.startswith("visbench run")]
    depth = next(c for c in commands if c.startswith("visbench run depth"))
    assert f"--save-probe {tmp_path / 'heads'}/visbench-depth-dinov2_vits14.pt" in depth
    retrieval = next(c for c in commands if c.startswith("visbench run retrieval"))
    assert "--save-probe" not in retrieval, "a zero-shot probe has no head to save"


def test_save_dir_is_refused_with_a_seed_sweep(tmp_path):
    out = _run_build(
        "depth",
        SAVE_DIR=str(tmp_path / "heads"),
        SEEDS="5",
        RESULTS=str(tmp_path / "seeds" / "depth.jsonl"),
    )
    assert out.returncode != 0
    assert "SAVE_DIR" in out.stderr
