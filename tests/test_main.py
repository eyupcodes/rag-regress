"""``python -m rag_regress`` runs the same CLI as the ``rag-regress`` script."""

import runpy

import pytest

from rag_regress import __version__


def test_python_dash_m_runs_cli(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["rag-regress", "--version"])

    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("rag_regress", run_name="__main__")

    assert excinfo.value.code == 0
    assert f"rag-regress {__version__}" in capsys.readouterr().out
