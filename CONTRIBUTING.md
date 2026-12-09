# Contributing

Issues and pull requests are welcome, in particular reproduction reports.

* **Reproduction reports**: open an issue with the template "Reproduction report": the level you ran
  (`docs/reproducibility.md`), your hardware, `pip freeze`, and the output of `scripts/paper_tables.py --check`.
* **Bugs**: include the command, its full output, and your environment.
* **Pull requests**: one topic per pull request; add or update tests; run `pytest -q` and `ruff check .`. Changes that
  could alter results must also pass `python scripts/reproduce.py eval` (see `docs/maintenance.md`).

The published version (`v1.0.0`), its released files and `reference/` are not changed.
