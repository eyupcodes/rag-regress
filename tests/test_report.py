import json
import re
from pathlib import Path

from typer.testing import CliRunner

from rag_regress.cli import app
from rag_regress.compare import Comparison, LatencyDelta, MetricDelta, SliceDelta
from rag_regress.report import MARKER, render_json, render_markdown


def delta(name: str, base: float, cand: float, regressed: bool) -> MetricDelta:
    return MetricDelta(
        name=name,
        baseline=base,
        candidate=cand,
        delta=cand - base,
        tolerance=0.02,
        regressed=regressed,
    )


def comparison(**overrides) -> Comparison:
    fields = dict(
        passed=True,
        hit_metric="hit@5",
        metrics=[delta("hit@5", 0.9, 0.9, False), delta("mrr@5", 0.7, 0.75, False)],
        newly_failing=[],
        newly_passing=[],
        newly_erroring=[],
        only_in_baseline=[],
        only_in_candidate=[],
        warnings=[],
    )
    fields.update(overrides)
    return Comparison(**fields)


def test_pass_report_snapshot() -> None:
    assert render_markdown(comparison()) == (
        f"{MARKER}\n"
        "✅ **rag-regress: pass**. No gated metric dropped beyond its tolerance.\n"
        "\n"
        "| Metric | Baseline | Candidate | Δ | Tolerance | |\n"
        "|---|---:|---:|---:|---:|:-:|\n"
        "| `hit@5` | 0.900 | 0.900 | +0.000 | 0.020 |  |\n"
        "| `mrr@5` | 0.700 | 0.750 | +0.050 | 0.020 | ⬆️ |\n"
    )


def test_regression_report_puts_the_problem_first() -> None:
    result = comparison(
        passed=False,
        metrics=[delta("hit@5", 0.9, 0.9, False), delta("recall@5", 0.8, 0.6, True)],
        newly_failing=["q2", "q7"],
        newly_erroring=["q3"],
        warnings=["the golden set changed between the runs"],
    )

    text = render_markdown(result, title="docs-bot")

    lines = text.splitlines()
    assert lines[1] == "❌ **docs-bot: regression** in `recall@5`."
    assert lines[3] == "> ⚠️ the golden set changed between the runs"
    first_row = next(line for line in lines if line.startswith("| `"))
    assert first_row.startswith("| `recall@5` | 0.800 | 0.600 | -0.200")
    assert first_row.endswith("| ❌ |")
    assert "**Newly failing (hit@5)** (2): `q2`, `q7`" in text
    assert "**Newly erroring** (1): `q3`" in text
    assert text.endswith("`q3`\n")


def test_long_question_lists_collapse() -> None:
    ids = [f"q{i}" for i in range(11)]

    text = render_markdown(comparison(newly_passing=ids, only_in_candidate=["q99"]))

    assert "<summary><b>Newly passing (hit@5)</b> (11)</summary>" in text
    assert "**Only in candidate** (1): `q99`" in text


def test_json_lists_regression_names() -> None:
    result = comparison(passed=False, metrics=[delta("hit@5", 1, 0.5, True)])

    data = json.loads(render_json(result))

    assert data["passed"] is False
    assert data["regressions"] == ["hit@5"]
    assert data["metrics"][0]["delta"] == -0.5


def test_cli_writes_both_reports(tmp_path: Path) -> None:
    from tests.test_compare import ALL_RIGHT, make_run

    base, cand = tmp_path / "b.json", tmp_path / "c.json"
    make_run(ALL_RIGHT).save(base)
    make_run({**ALL_RIGHT, "q2": ["x"]}).save(cand)
    md, js = tmp_path / "out" / "report.md", tmp_path / "out" / "report.json"

    result = CliRunner().invoke(
        app,
        ["compare", "--baseline", str(base), "--candidate", str(cand)]
        + ["--report-md", str(md), "--report-json", str(js)],
    )

    assert result.exit_code == 1
    assert md.read_text(encoding="utf-8").startswith(MARKER)
    assert json.loads(js.read_text(encoding="utf-8"))["passed"] is False


def test_markdown_and_json_include_tag_slices() -> None:
    slices = [
        SliceDelta(tag="billing", questions=2, baseline=1.0, candidate=0.5, delta=-0.5),
        SliceDelta(tag="faq", questions=3, baseline=0.6, candidate=0.6, delta=0.0),
    ]
    result = comparison(slices=slices)

    text = render_markdown(result)

    assert "**By tag** (hit@5, informational, not gated)" in text
    assert "| `billing` | 2 | 1.000 | 0.500 | -0.500 |" in text
    assert text.index("`billing`") < text.index("`faq`")
    assert json.loads(render_json(result))["slices"][0]["tag"] == "billing"


def test_markdown_without_slices_has_no_tag_section() -> None:
    assert "By tag" not in render_markdown(comparison())


def test_cli_compare_rejects_unwritable_report_path(tmp_path: Path) -> None:
    from tests.test_compare import ALL_RIGHT, make_run

    base, cand = tmp_path / "b.json", tmp_path / "c.json"
    make_run(ALL_RIGHT).save(base)
    make_run(ALL_RIGHT).save(cand)

    result = CliRunner().invoke(
        app,
        ["compare", "--baseline", str(base), "--candidate", str(cand)]
        + ["--report-md", str(tmp_path)],
    )

    assert result.exit_code == 2, result.output
    assert "cannot write" in result.output
    assert "Traceback" not in result.output


def test_markdown_and_json_include_latency() -> None:
    latency = LatencyDelta(
        baseline_p50_ms=10.0,
        candidate_p50_ms=12.0,
        baseline_p95_ms=20.0,
        candidate_p95_ms=40.0,
        max_increase=0.5,
        regressed=True,
    )
    result = comparison(passed=False, latency=latency)

    md = render_markdown(result)
    assert "**Latency** (p95 limit +50%)" in md
    assert "| p95 | 20.0 ms | 40.0 ms | ❌ |" in md
    assert "regression** in p95 latency" in md
    assert json.loads(render_json(result))["latency"]["regressed"] is True


def test_markdown_latency_is_informational_without_a_limit() -> None:
    latency = LatencyDelta(
        baseline_p50_ms=1.0,
        candidate_p50_ms=1.0,
        baseline_p95_ms=2.0,
        candidate_p95_ms=2.0,
    )
    assert "**Latency** (informational, not gated)" in render_markdown(
        comparison(latency=latency)
    )


def _compare_inputs(tmp_path: Path) -> tuple[Path, Path]:
    from tests.test_compare import ALL_RIGHT, make_run

    base, cand = tmp_path / "b.json", tmp_path / "c.json"
    make_run(ALL_RIGHT).save(base)
    make_run(ALL_RIGHT).save(cand)
    return base, cand


def test_cli_compare_refuses_report_that_is_the_candidate(tmp_path: Path) -> None:
    base, cand = _compare_inputs(tmp_path)
    before = cand.read_text(encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["compare", "--baseline", str(base), "--candidate", str(cand)]
        + ["--report-json", str(cand)],
    )

    assert result.exit_code == 2, result.output
    assert "--report-json must not be the same file as --candidate" in result.output
    assert cand.read_text(encoding="utf-8") == before


def test_cli_compare_refuses_report_that_is_the_baseline_by_other_spelling(
    tmp_path: Path,
) -> None:
    base, cand = _compare_inputs(tmp_path)
    (tmp_path / "sub").mkdir()
    respelled = tmp_path / "sub" / ".." / base.name
    before = base.read_text(encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["compare", "--baseline", str(base), "--candidate", str(cand)]
        + ["--report-md", str(respelled)],
    )

    assert result.exit_code == 2, result.output
    assert "must not be the same file as --baseline" in result.output
    assert base.read_text(encoding="utf-8") == before


def test_cli_compare_refuses_two_reports_at_one_path(tmp_path: Path) -> None:
    base, cand = _compare_inputs(tmp_path)
    report = tmp_path / "report.out"

    result = CliRunner().invoke(
        app,
        ["compare", "--baseline", str(base), "--candidate", str(cand)]
        + ["--report-md", str(report), "--report-json", str(report)],
    )

    assert result.exit_code == 2, result.output
    assert "must not be the same file as --report-md" in result.output
    assert not report.exists()


def test_cli_run_refuses_out_that_is_the_golden_set(tmp_path: Path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text('{"id": "q1"}\n', encoding="utf-8")

    result = CliRunner().invoke(
        app,
        ["run", "--golden", str(golden), "--pipeline", "m:f", "--out", str(golden)],
    )

    assert result.exit_code == 2, result.output
    assert "--out must not be the same file as --golden" in result.output
    assert golden.read_text(encoding="utf-8") == '{"id": "q1"}\n'


def test_tag_with_a_pipe_does_not_add_a_table_column() -> None:
    slices = [
        SliceDelta(tag="a|b", questions=2, baseline=1.0, candidate=0.5, delta=-0.5)
    ]

    markdown = render_markdown(comparison(slices=slices))

    row = next(line for line in markdown.splitlines() if "a\\|b" in line)
    assert row.startswith("| `a\\|b` | 2 |")
    assert len(re.split(r"(?<!\\)\|", row)) - 2 == 5


def test_code_spans_survive_backticks_and_line_breaks() -> None:
    markdown = render_markdown(
        comparison(
            passed=False,
            newly_failing=["a`b", "`edge`", "two\nlines", "x``y"],
        )
    )

    assert "``a`b``" in markdown
    assert "`` `edge` ``" in markdown
    assert "`two lines`" in markdown
    assert "```x``y```" in markdown


def test_markdown_marks_regressed_slices_when_gated() -> None:
    slices = [
        SliceDelta(
            tag="billing",
            questions=2,
            baseline=1.0,
            candidate=0.5,
            delta=-0.5,
            regressed=True,
        ),
        SliceDelta(tag="faq", questions=3, baseline=0.6, candidate=0.6, delta=0.0),
    ]
    result = comparison(slices=slices, max_slice_drop=0.2, passed=False)

    text = render_markdown(result)

    assert "regression** in tag `billing`." in text
    assert "**By tag** (hit@5, fails on a drop above 0.2)" in text
    assert "| Tag | Questions | Baseline | Candidate | Δ | |" in text
    assert "| `billing` | 2 | 1.000 | 0.500 | -0.500 | ❌ |" in text
    assert "| `faq` | 3 | 0.600 | 0.600 | +0.000 |  |" in text
    assert json.loads(render_json(result))["max_slice_drop"] == 0.2
