"""The paper's figure: each backbone's rank on each of the twenty boards.

    python3 paper/make_figure.py        # writes paper/figure.png

Reads the committed corpus directly, through the same loader
``scripts/analyse_board_correlates.py`` uses, so the figure always shows the
current boards. It used to read ``video/data.json``, but that file is frozen
with the published film, whose narration quotes the corpus as it stood then.
Needs only matplotlib, not visbench or torch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_board_correlates import CORPUS, load_boards, load_levels  # noqa: E402

OUT = Path(__file__).resolve().parent / "figure.png"
# Readable names only. The ranks come from the corpus above; space/data.json is
# generated from the same corpus and pinned equal to it by a fast test.
SPACE_DATA = ROOT / "space" / "data.json"

LEVELS = ("high_level", "mid_level", "low_level")
LEVEL_NAME = {"high_level": "HIGH-LEVEL", "mid_level": "MID-LEVEL", "low_level": "LOW-LEVEL"}

# The GMUM palette: blue carries "better", ink and greys carry text, and one
# auxiliary colour per level (line colour, darker text colour).
INK, QUIET, HEADER = "#0F1C26", "#465763", "#5C6C78"
BLUE, DEEP_BLUE, TINT = "#3A7EAB", "#2B6389", "#E4EFF6"
LEVEL_LINE = {"high_level": "#8A6BDD", "mid_level": "#55A398", "low_level": "#EAB34D"}
LEVEL_TEXT = {"high_level": "#5E45AE", "mid_level": "#2F7369", "low_level": "#85590A"}
FONT = "Montserrat"


def board_ranks() -> tuple[dict[str, dict[str, int]], dict[str, str], dict[str, float]]:
    """``(ranks, levels, mean_rank)``: rank 1 is best, every board oriented alike."""
    boards, levels = load_boards(CORPUS), load_levels(CORPUS)
    ranks = {}
    for task, board in boards.items():
        order = sorted(board, key=board.get, reverse=True)
        ranks[task] = {name: order.index(name) + 1 for name in board}
    names = next(iter(ranks.values()))
    mean_rank = {b: sum(r[b] for r in ranks.values()) / len(ranks) for b in names}
    return ranks, levels, mean_rank


def labels() -> tuple[dict[str, str], dict[str, str]]:
    """Readable backbone and board names, as the leaderboard Space shows them."""
    data = json.loads(SPACE_DATA.read_text())
    backbone = {name: info["label"] for name, info in data["backbone_info"].items()}
    board = {b["task"]: b["label"] for b in data["boards"]}
    return backbone, board


def main() -> None:
    ranks, levels, mean_rank = board_ranks()
    backbone_label, board_label = labels()
    rows = sorted(mean_rank, key=mean_rank.get)
    by_name = sorted(levels, key=board_label.get)
    columns = [p for level in LEVELS for p in by_name if levels[p] == level]
    n = len(rows)

    for path in font_manager.findSystemFonts():
        if FONT in Path(path).name:
            font_manager.fontManager.addfont(path)
    if FONT in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = FONT
    cmap = LinearSegmentedColormap.from_list("rank", [BLUE, TINT, "#FFFFFF"])

    # Columns sit at x = 0, 1, ... with a small gap between levels; the mean-rank
    # column sits apart at the right.
    gap = 0.35
    x_of = {}
    x = 0.0
    for level in LEVELS:
        for p in columns:
            if levels[p] == level:
                x_of[p] = x
                x += 1
        x += gap
    x_mean = x + 0.25

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=220)
    pad = 0.06
    for i, b in enumerate(rows):
        for p in columns:
            rank = ranks[p][b]
            shade = (rank - 1) / (n - 1)
            ax.add_patch(
                FancyBboxPatch(
                    (x_of[p] - 0.5 + pad, i - 0.5 + pad),
                    1 - 2 * pad,
                    1 - 2 * pad,
                    boxstyle="round,pad=0,rounding_size=0.14",
                    linewidth=0,
                    facecolor=cmap(shade),
                )
            )
            ax.text(
                x_of[p],
                i,
                str(rank),
                ha="center",
                va="center",
                fontsize=9.5,
                color="white" if shade < 0.2 else INK,
                weight="bold" if rank == 1 else "normal",
            )
        ax.text(
            x_mean,
            i,
            f"{mean_rank[b]:.1f}",
            ha="center",
            va="center",
            fontsize=10,
            color=DEEP_BLUE if i == 0 else INK,
            weight="bold" if i == 0 else "normal",
        )

    # Level labels: bold, coloured, with a rule of the same colour under them.
    for level in LEVELS:
        xs = [x_of[p] for p in columns if levels[p] == level]
        lo, hi = min(xs) - 0.5 + pad, max(xs) + 0.5 - pad
        ax.plot(
            [lo, hi],
            [-0.78, -0.78],
            color=LEVEL_LINE[level],
            linewidth=2.6,
            solid_capstyle="round",
            clip_on=False,
        )
        ax.text(
            (lo + hi) / 2,
            -1.0,
            LEVEL_NAME[level],
            ha="center",
            va="bottom",
            fontsize=10,
            color=LEVEL_TEXT[level],
            weight="bold",
        )
    ax.text(
        x_mean,
        -1.0,
        "MEAN\nRANK",
        ha="center",
        va="bottom",
        fontsize=8,
        color=HEADER,
        weight="bold",
        linespacing=1.1,
    )

    ax.set_xticks([x_of[p] for p in columns])
    ax.set_xticklabels(
        [board_label[p] for p in columns],
        rotation=50,
        ha="right",
        rotation_mode="anchor",
        fontsize=9.5,
        color=INK,
    )
    ax.set_yticks(range(n))
    ax.set_yticklabels([backbone_label[b] for b in rows], fontsize=10, color=INK)
    ax.tick_params(length=0, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-0.55, x_mean + 0.55)
    ax.set_ylim(n - 0.5, -0.5)

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
