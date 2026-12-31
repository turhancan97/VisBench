# Glossary

Terms as used in these docs. Each entry links to the guide that explains it in full.

- **Probe**: a test of what frozen backbone features already contain. Usually a small head fitted on them; the three zero-shot probes fit nothing. See [Dense probes](dense-probes.md).
- **Board**: one generated results table per task, built from the corpus records. See [Reading a board](reading-a-board.md).
- **Cell**: one backbone's score on one board. See [Reading a board](reading-a-board.md).
- **Corpus**: the committed records every board is generated from. See [Reading a board](reading-a-board.md).
- **Headline metric**: the main score a board ranks by. See [Reading a board](reading-a-board.md).
- **Comparability key**: the identifier that says which cells may fairly be compared with each other. See [Reading a board](reading-a-board.md).
- **Protocol**: the fixed fitting and evaluation procedure a board's scores were produced under. See [Reading a board](reading-a-board.md).
- **Ceiling**: what the feature grid made available, not what the backbone recovered; it travels beside a score and must never be ranked on. See [Reading a board](reading-a-board.md).
- **Floor**: the score of the cheapest shortcut, e.g. no features at all (`relative_pose` reports it in `floor_*`); a probe is only informative well above it. See [Dense probes](dense-probes.md) ("Measure the floor, not only the ceiling").
- **Seed sweep**: re-fitting over the five committed seeds to check whether a placement or correlation survives. See [Reading a board](reading-a-board.md).
- **Ordered or tied**: whether two cells are separated by a paired test over the five seed re-fits, or effectively equal. See [Reading a board](reading-a-board.md).
- **Frozen vs fine-tuned**: whether the backbone's weights were kept fixed while the probe was fitted, or trained as well; every published VisBench number is frozen. See [Reading a board](reading-a-board.md).
- **Pooling modes**: how patch features are combined before probing — `default`, `cls` (the class token, which does not combine the patches), or `mean`; `default` is the class token on a ViT and the mean of the patches on a CNN. See [Backbones](backbones.md).
