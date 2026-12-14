# Contributing

Issues and pull requests are welcome.

- Keep it CPU-only and dependency-light: heavy imports stay lazy inside
  the subcommand that needs them, so `--help` works with no extras installed.
- New checks should ship with a pure-logic core that unit tests can cover
  without downloading models (see `tests/test_core.py`).
- If you add a threshold, document how you measured it. Numbers without
  provenance get rejected.
- Run tests with `python -m pytest tests/` (or plain `python -c` imports
  for the logic tests — they need no models).

Please only test face features on faces you generated or have rights to
process.
