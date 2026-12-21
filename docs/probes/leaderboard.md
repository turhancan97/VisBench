# The leaderboard

Every probe against every backbone, in one place:
[`LEADERBOARD.md`](https://github.com/turhancan97/VisBench/blob/main/LEADERBOARD.md).

To explore it interactively, with each board sortable and the seed re-fit verdict
shown between neighbouring rows, open the
[VisBench leaderboard Space](https://huggingface.co/spaces/turhancan97/visbench-leaderboard)
on Hugging Face. It is generated from the same corpus by
[`scripts/export_space.py`](https://github.com/turhancan97/VisBench/blob/main/scripts/export_space.py).

It is **generated** from
[`results/corpus/visbench.jsonl`](https://github.com/turhancan97/VisBench/blob/main/results/corpus/visbench.jsonl)
by
[`scripts/render_tables.py`](https://github.com/turhancan97/VisBench/blob/main/scripts/render_tables.py),
and a test in the fast suite fails if it drifts from the records — so a number
there and the run behind it cannot disagree. The same generator fills the board
on each probe page from the same corpus.

## Read this before quoting any of it

The full rules are in {doc}`how to read a board </guides/reading-a-board>`.
The three that most often go wrong:

**"Which backbone is best" is not a well-formed question against this corpus.**
`mae_vitb16` is first on two of the twenty boards and last on five. A summary
that picks a winner is discarding the result.

**A count over a corpus is a fact about that corpus, not about a backbone.**
MAE's counts have moved three times without its features changing — twice because
a column was added, once because a *board* was — and once more when the corpus
removed a preprocessing error from nine of its columns (23a). Re-read a count off
`LEADERBOARD.md` rather than out of prose, including the prose above.

**A ceiling travels beside a score and must never be ranked on.** `ceiling_*`
says what the feature grid made *available*, not what the backbone recovered,
and because it falls with the grid, ranking on it would rank feature resolution
directly.

## What may sit in one table at all

`comparability_key` decides, and it is stricter than "same probe": the task, the
level, the `protocol` string, the dataset and its fingerprint, the split, the
requested pooling, the feature mode and the resolved layers all have to match.

That strictness is the point of the *Bench* half of the name. Two consequences
worth knowing:

- **A second dataset under an existing probe name does not merge into its
  board — it makes that board unrenderable.** `board_for` refuses a task with
  more than one comparability group, which is why scene and fine-grained
  classification are distinct probe *names* rather than flags.
- **`results/controls/` is rankable and still excluded.** Those records pass
  `comparability_key` against the boards they were run to explain, and answer a
  different question: the corpus says what a backbone scores, a control says
  what changes when one thing about one backbone moves. Nothing there feeds a
  generated table.
