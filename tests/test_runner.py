import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from rag_regress.cli import app
from rag_regress.golden import GoldenItem
from rag_regress.runner import (
    PipelineLoadError,
    RunResult,
    file_sha256,
    load_pipeline,
    run_pipeline,
)

ITEMS = [
    GoldenItem(id="q1", query="alpha", relevant_ids=("a",), tags=("t",)),
    GoldenItem(id="q2", query="beta", relevant_ids=("b",), reference_answer="Beta"),
]


def ticking_clock(step: float = 0.01):
    counter = itertools.count()
    return lambda: next(counter) * step


@pytest.mark.parametrize(
    "output",
    [
        ["a", "b"],
        ("a", "b"),
        {"retrieved_ids": ["a", "b"], "answer": "Beta"},
        SimpleNamespace(retrieved_ids=["a", "b"], answer="Beta"),
    ],
)
def test_accepts_list_mapping_and_object_outputs(output: object) -> None:
    result = run_pipeline(ITEMS, lambda q: output, ks=[1, 2], clock=ticking_clock())

    assert result.errors == 0
    assert result.questions[0].metrics["hit@1"] == 1.0
    assert result.questions[1].metrics["hit@2"] == 1.0
    assert result.aggregates["hit@2"] == 1.0
    assert result.questions[0].tags == ("t",)
    assert result.questions[0].latency_ms == pytest.approx(10.0)


def test_answer_metrics_only_average_items_with_references() -> None:
    result = run_pipeline(
        ITEMS, lambda q: {"retrieved_ids": [q[0]], "answer": "beta"}, ks=[1]
    )

    assert result.aggregates["exact_match"] == 1.0
    assert "exact_match" not in result.questions[0].metrics


def test_errors_are_recorded_and_scored_as_empty_retrieval() -> None:
    def flaky(query: str) -> list[str]:
        if query == "beta":
            raise RuntimeError("index offline")
        return ["a"]

    result = run_pipeline(ITEMS, flaky, ks=[1])

    assert result.errors == 1
    failed = result.questions[1]
    assert failed.error == "RuntimeError: index offline"
    assert failed.retrieved_ids == []
    assert failed.metrics["hit@1"] == 0.0
    assert result.aggregates["hit@1"] == 0.5


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (42, "unsupported pipeline output: int"),
        ("a,b", "unsupported pipeline output: str"),
        ({"retrieved_ids": "a"}, "list of strings"),
        ([1, 2], "list of strings"),
        ({"retrieved_ids": ["a"], "answer": 3}, "answer must be a string"),
    ],
)
def test_unusable_outputs_become_errors(output: object, message: str) -> None:
    result = run_pipeline(ITEMS[:1], lambda q: output, ks=[1])

    assert message in (result.questions[0].error or "")


def test_run_round_trips_through_json(tmp_path: Path) -> None:
    result = run_pipeline(ITEMS, lambda q: ["a"], ks=[1], golden_sha256="abc")
    path = tmp_path / "run.json"
    result.save(path)

    assert RunResult.load(path) == result


def test_empty_golden_set_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        run_pipeline([], lambda q: [])


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("no_colon", "expected 'package.module:function'"),
        ("missing_module_xyz:f", "cannot import"),
        ("json:not_there", "has no not_there"),
        ("json:__doc__", "is not callable"),
    ],
)
def test_load_pipeline_errors(reference: str, message: str) -> None:
    with pytest.raises(PipelineLoadError, match=message):
        load_pipeline(reference)


def test_load_pipeline_follows_dotted_attributes() -> None:
    assert load_pipeline("json:JSONDecoder.decode") is not None


def test_cli_run_writes_a_run_file(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "my_rag.py").write_text(
        "def search(query):\n    return {'retrieved_ids': ['a'], 'answer': 'Beta'}\n",
        encoding="utf-8",
    )
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        "\n".join(json.dumps(i.model_dump()) for i in ITEMS), encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    out = tmp_path / "runs" / "run.json"
    result = CliRunner().invoke(
        app,
        ["run", "--golden", str(golden), "--pipeline", "my_rag:search"]
        + ["--out", str(out), "--k", "1", "--k", "5"],
    )

    assert result.exit_code == 0, result.output
    assert "2 questions, 0 errors" in result.output
    run = RunResult.load(out)
    assert run.ks == [1, 5]
    assert run.golden_sha256 and len(run.golden_sha256) == 64


@pytest.mark.parametrize("bad_k", ["0", "-1"])
def test_cli_run_rejects_non_positive_k(tmp_path: Path, bad_k: str) -> None:
    out = tmp_path / "run.json"
    result = CliRunner().invoke(
        app,
        ["run", "--golden", "g.jsonl", "--pipeline", "m:f", "--out", str(out)]
        + ["--k", bad_k],
    )

    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
    assert not out.exists()


@pytest.mark.parametrize(
    ("pipeline", "golden_text"),
    [
        ("my_rag:search", "not json\n"),
        ("nope:search", '{"id":"q","query":"x","relevant_ids":["a"]}'),
    ],
)
def test_cli_run_reports_setup_errors(
    tmp_path: Path, monkeypatch, pipeline: str, golden_text: str
) -> None:
    (tmp_path / "my_rag.py").write_text("def search(q):\n    return []\n")
    golden = tmp_path / "golden.jsonl"
    golden.write_text(golden_text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app, ["run", "--golden", str(golden), "--pipeline", pipeline, "--out", "o.json"]
    )

    assert result.exit_code == 2
    assert "error:" in result.output


def test_golden_fingerprint_ignores_line_endings(tmp_path: Path) -> None:
    unix, windows = tmp_path / "u.jsonl", tmp_path / "w.jsonl"
    unix.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    windows.write_bytes(b'{"a": 1}\r\n{"b": 2}\r\n')

    assert file_sha256(unix) == file_sha256(windows)
    windows.write_bytes(b'{"a": 1}\r\n{"b": 3}\r\n')
    assert file_sha256(unix) != file_sha256(windows)


def test_cli_run_reports_unreadable_golden_set_with_exit_code_2(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app,
        ["run", "--golden", str(tmp_path), "--pipeline", "my_rag:search"]
        + ["--out", str(tmp_path / "run.json")],
    )

    assert result.exit_code == 2
    assert "error:" in result.output
    assert "cannot read" in result.output


def test_cli_run_checks_out_before_calling_the_pipeline(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "my_rag.py").write_text(
        "def search(query):\n    raise SystemExit('pipeline was called')\n",
        encoding="utf-8",
    )
    golden = tmp_path / "golden.jsonl"
    golden.write_text(json.dumps(ITEMS[0].model_dump()), encoding="utf-8")
    blocker = tmp_path / "file.txt"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    for out in (tmp_path, blocker / "run.json"):
        result = CliRunner().invoke(
            app,
            ["run", "--golden", str(golden), "--pipeline", "my_rag:search"]
            + ["--out", str(out)],
        )
        assert result.exit_code == 2, result.output
        assert "cannot write" in result.output
        assert "Traceback" not in result.output
    assert blocker.read_text(encoding="utf-8") == "x"


def test_cli_run_reports_a_write_failure_after_the_pipeline_ran(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "my_rag.py").write_text(
        "def search(query):\n    return ['a']\n", encoding="utf-8"
    )
    golden = tmp_path / "golden.jsonl"
    golden.write_text(json.dumps(ITEMS[0].model_dump()), encoding="utf-8")
    out = tmp_path / "run.json"
    monkeypatch.chdir(tmp_path)

    def fail_save(self: RunResult, path: Path) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(RunResult, "save", fail_save)

    result = CliRunner().invoke(
        app,
        ["run", "--golden", str(golden), "--pipeline", "my_rag:search"]
        + ["--out", str(out)],
    )

    assert result.exit_code == 2, result.output
    assert f"error: cannot write {out}: No space left on device" in result.output
    assert "Traceback" not in result.output
    assert not out.exists()


def test_load_pipeline_reports_a_module_that_fails_on_import(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "broken_rag.py").write_text("raise RuntimeError('no index')\n")
    (tmp_path / "syntax_rag.py").write_text("def search(\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    with pytest.raises(PipelineLoadError, match="RuntimeError: no index"):
        load_pipeline("broken_rag:search")
    with pytest.raises(PipelineLoadError, match="SyntaxError"):
        load_pipeline("syntax_rag:search")


def test_cli_run_exits_2_when_the_pipeline_module_fails_on_import(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "broken_cli_rag.py").write_text("raise RuntimeError('no index')\n")
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"id": "q1", "query": "x", "relevant_ids": ["a"]}\n')
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app,
        [
            "run",
            "--golden",
            str(golden),
            "--pipeline",
            "broken_cli_rag:search",
            "--out",
            str(tmp_path / "run.json"),
        ],
    )

    assert result.exit_code == 2
    assert "error:" in result.output
    assert "RuntimeError: no index" in result.output
    assert "Traceback" not in result.output


def test_async_pipeline_is_awaited_and_scored():
    async def pipeline(query):
        return {"retrieved_ids": ["a"] if query == "alpha" else ["x"], "answer": "Beta"}

    result = run_pipeline(ITEMS, pipeline)
    assert result.errors == 0
    assert result.questions[0].metrics["hit@1"] == 1.0
    assert result.questions[1].metrics["hit@1"] == 0.0
    assert result.questions[1].answer == "Beta"


def test_async_pipeline_error_is_recorded_per_question():
    async def pipeline(query):
        raise RuntimeError("index offline")

    result = run_pipeline(ITEMS, pipeline)
    assert result.errors == 2
    assert result.questions[0].error == "RuntimeError: index offline"


def test_async_pipeline_works_inside_a_running_event_loop():
    import asyncio

    async def pipeline(query):
        await asyncio.sleep(0)
        return ["a"]

    async def main():
        return run_pipeline(ITEMS[:1], pipeline)

    result = asyncio.run(main())
    assert result.errors == 0
    assert result.questions[0].metrics["hit@1"] == 1.0
