# Contributing

Use Python 3.10+ and install `python -m pip install -e '.[dev,video]'`. Run `ruff check edgedive tests`, `python -m unittest discover -v` and `python -m build` before proposing a change. Keep optional backends lazy so the core works with NumPy alone.

Include a small deterministic regression test and a reproduction command. For performance changes provide both the baseline and candidate traces on the same device. Remove private screen contents, commands, prompts, credentials and machine identifiers from submissions. Keep third-party weights out of Git.
