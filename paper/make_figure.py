"""The paper's figure: each backbone's rank on each of the twenty boards.

    python3 paper/make_figure.py        # writes paper/figure.png

Reads the committed corpus directly, through the same loader
``scripts/analyse_board_correlates.py`` uses, so the figure always shows the
current boards. It used to read ``video/data.json``, but that file is frozen
with the published film, whose narration quotes the corpus as it stood then.
Needs only matplotlib, not visbench or torch.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from analyse_board_correlates import CORPUS, load_boards, load_levels  # noqa: E402

OUT = Path(__file__).resolve().parent / "figure.png"

LEVELS = ("high_level", "mid_level", "low_level")
LEVEL_NAME = {"high_level": "high-level", "mid_level": "mid-level", "low_level": "low-level"}
LEVEL_COLOUR = {"high_level": "#8A6BDD", "mid_level": "#55A398", "low_level": "#EAB34D"}
BLUE, PALE = "#507AFF", "#EEF1F8"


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


def main() -> None:
    ranks, levels, mean_rank = board_ranks()
    rows = sorted(mean_rank, key=mean_rank.get)
    columns = [p for level in LEVELS for p in levels if levels[p] == level]
    n = len(rows)
    grid = [[ranks[p][b] for p in columns] for b in rows]

    cmap = LinearSegmentedColormap.from_list("rank", [BLUE, PALE])
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=200)
    ax.imshow(grid, cmap=cmap, vmin=1, vmax=n, aspect="auto")
    for i, row in enumerate(grid):
        for j, rank in enumerate(row):
            ax.text(
                j, i, str(rank), ha="center", va="center", fontsize=9,
                color="white" if rank <= n / 2 else "#1E2028",
            )

    ax.set_xticks(range(len(columns)))
    ax.set_xticklabels(columns, rotation=45, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(
        [f"{b}  ({mean_rank[b]:.1f})" for b in rows], fontsize=9
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    # One coloured band over each level's columns.
    start = 0
    for level in LEVELS:
        width = sum(levels[p] == level for p in columns)
        ax.plot(
            [start - 0.45, start + width - 0.55], [-0.85, -0.85],
            color=LEVEL_COLOUR[level], linewidth=4, solid_capstyle="butt", clip_on=False,
        )
        ax.text(
            start + (width - 1) / 2, -1.2, LEVEL_NAME[level], ha="center",
            va="bottom", fontsize=10, color=LEVEL_COLOUR[level], weight="bold",
        )
        if start:
            ax.axvline(start - 0.5, color="white", linewidth=2)
        start += width
    ax.set_ylim(n - 0.5, -0.5)

    fig.tight_layout()
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
