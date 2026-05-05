# Contributing

This repository is the official code release for The Constant Eye. Contributions should keep the code usable without private filesystem paths, unreleased checkpoints, or local experiment artifacts.

## Pull Requests

1. Fork the repository and create a branch for your change.
2. Keep changes focused and avoid committing generated outputs, caches, checkpoints, or dataset files.
3. Run the relevant smoke checks before opening a pull request.
4. Document any new required data, checkpoint, or environment variable in `README.md` or `docs/install.md`.

## Development Rules

- Do not add user-specific absolute paths or cluster-specific mount points.
- Do not commit files under `outputs/`, `data/`, `models/`, metric caches, or checkpoint directories.
- Prefer command-line arguments, Hydra overrides, or environment variables for user-specific paths.
- Keep public-facing documentation in English.

## Sign-Off

Please sign off commits when contributing:

```bash
git commit -s -m "Describe the change"
```

The sign-off follows the Developer Certificate of Origin 1.1.
