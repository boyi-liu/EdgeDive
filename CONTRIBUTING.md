# Contributing

Use Python 3.10+ and install `python -m pip install -e '.[dev,video]'`. Run `ruff check edgedive tests`, `python -m unittest discover -v` and `python -m build` before proposing a change. Keep optional backends lazy so the core works with NumPy alone.

Include a small deterministic regression test and a reproduction command. For performance changes provide both the baseline and candidate traces on the same device. Remove private screen contents, commands, prompts, credentials and machine identifiers from submissions. Keep third-party weights out of Git.

## Release checklist

1. Record the package version and user-visible changes. Run `ruff check edgedive tests`, `ruff format --check edgedive tests` and `python -m unittest discover -v` with the relevant optional backends installed.
2. Run `python -m build`. Install the wheel in a clean environment and test the command line from outside the checkout.
3. For inference changes, compare against the dense path on matching inputs. Preserve full logs privately. Publish only sanitized summaries, device context and reproducible commands.
4. Check the staged diff, create an annotated version tag and push the checked commit and tag together. Verify that the remote tag resolves to the tested commit and GitHub Actions passes before publishing the release.
