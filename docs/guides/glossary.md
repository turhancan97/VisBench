# Glossary

Terms as used in these docs. Each entry links to the guide that explains it in full.

- **Probe**: a small model fitted on frozen backbone features to test what the representation already contains. See [Dense probes](dense-probes.md).
- **Board**: one generated results table for a task, built from the corpus records; there are twenty boards. See [Reading a board](reading-a-board.md).
- **Cell**: one backbone's score on one board. See [Reading a board](reading-a-board.md).
- **Corpus**: the committed records every board is generated from. See [Reading a board](reading-a-board.md).
- **Headline metric**: the main score a board ranks by. See [Reading a board](reading-a-board.md).
- **Comparability key**: the identifier that says which cells may fairly be compared with each other. See [Reading a board](reading-a-board.md).
- **Protocol**: the fixed fitting and evaluation procedure a board's scores were produced under. See [Reading a board](reading-a-board.md).
- **Ceiling**: what the feature grid made available, not what the backbone recovered; it travels beside a score and must never be ranked on. See [Reading a board](reading-a-board.md).
- **Floor**: the reference level a score is read against, below which a result carries no signal. See [Reading a board](reading-a-board.md).
- **Seed sweep**: re-fitting over the five committed seeds to check whether a placement or correlation survives. See [Reading a board](reading-a-board.md).
- **Ordered or tied**: whether two cells are separated by more than the noise, or effectively equal. See [Reading a board](reading-a-board.md).
- **Frozen vs fine-tuned**: whether the backbone's weights were kept fixed while the probe was fitted, or trained as well. See [Dense probes](dense-probes.md).
- **Pooling modes**: how patch features are combined before probing — `default`, `cls` (the class token), or `mean`. See [Dense probes](dense-probes.md).
