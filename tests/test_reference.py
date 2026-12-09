"""Regression test: every number of the paper is regenerated from reference/ and matches; the figures are drawn."""

import subprocess
import sys

import pytest


def test_paper_numbers(tmp_path):
    r = subprocess.run([sys.executable, "scripts/paper_tables.py", "--out", str(tmp_path), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "0 differ" in r.stdout


def test_cli_help():
    r = subprocess.run([sys.executable, "-m", "reform.cli", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "learn-policy" in r.stdout


def test_paper_figures(tmp_path):
    pytest.importorskip("matplotlib")
    r = subprocess.run([sys.executable, "scripts/paper_figures.py", "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    names = {"fig_three_facts", "fig_development", "fig_curves_input_size", "fig_curves_ablations", "fig_curves_plugin_size", "fig_training_time"}
    assert {p.stem for p in tmp_path.glob("*.pdf")} == names
