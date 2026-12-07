import rag_regress


def test_version_is_exposed() -> None:
    assert rag_regress.__version__.startswith("0.1.0")


def test_package_ships_py_typed_marker() -> None:
    """PEP 561: downstream type checkers only use our annotations with this marker."""
    from importlib import resources

    assert resources.files("rag_regress").joinpath("py.typed").is_file()


def test_version_matches_pyproject() -> None:
    """``__version__`` must be bumped together with ``pyproject.toml``."""
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"][
        "version"
    ]
    assert rag_regress.__version__ == declared


def test_cli_version_flag_prints_version_and_exits() -> None:
    from typer.testing import CliRunner

    from rag_regress.cli import app

    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.stdout.strip() == f"rag-regress {rag_regress.__version__}"
