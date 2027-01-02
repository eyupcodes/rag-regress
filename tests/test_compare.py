import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_regress.cli import app
from rag_regress.compare import compare_runs, format_summary
from rag_regress.golden import GoldenItem
from rag_regress.runner import RunResult, run_pipeline

GOLDEN = [
    GoldenItem(id=f"q{i}", query=f"q{i}", relevant_ids=(f"d{i}",)) for i in range(1, 5)
]


def make_run(answers: dict[str, list[str] | Exception], sha: str = "s") -> RunResult:
    def pipeline(query: str) -> list[str]:
        out = answers[query]
        if isinstance(out, Exception):
            raise out
        return out

    return run_pipeline(GOLDEN, pipeline, ks=[1, 3], golden_sha256=sha)


ALL_RIGHT = {f"q{i}": [f"d{i}"] for i in range(1, 5)}


def test_identical_runs_pass() -> None:
    result = compare_runs(make_run(ALL_RIGHT), make_run(ALL_RIGHT))

    assert result.passed
    assert result.regressions == []
    assert result.hit_metric == "hit@3"
    assert format_summary(result) == "PASS: no metric regressed"


def test_one_question_breaking_fails_and_is_named() -> None:
    worse = {**ALL_RIGHT, "q2": ["zzz"]}

    result = compare_runs(make_run(ALL_RIGHT), make_run(worse))

    assert not result.passed
    assert result.newly_failing == ["q2"]
    names = {m.name for m in result.regressions}
    assert {"hit@1", "hit@3", "recall@3"} <= names
    summary = format_summary(result)
    assert summary.startswith("FAIL")
    assert "hit@3: 1.000 -> 0.750 (-0.250, tolerance 0.020)" in summary
    assert "newly failing (hit@3): q2" in summary


def test_tolerance_absorbs_small_drops() -> None:
    worse = {**ALL_RIGHT, "q2": ["zzz"]}

    assert compare_runs(make_run(ALL_RIGHT), make_run(worse), tolerance=0.25).passed
    result = compare_runs(
        make_run(ALL_RIGHT), make_run(worse), tolerance=0.25, tolerances={"hit@3": 0}
    )
    assert [m.name for m in result.regressions] == ["hit@3"]


def test_gate_restricts_metrics_and_rejects_unknown_ones() -> None:
    base = make_run(ALL_RIGHT)
    worse = make_run({**ALL_RIGHT, "q2": ["x", "x2", "d2"]})  # found, but at rank 3

    assert compare_runs(base, worse, gate=["hit@3", "recall@3"]).passed
    assert not compare_runs(base, worse, gate=["mrr@3"]).passed
    with pytest.raises(ValueError, match="not in both runs: token_f1"):
        compare_runs(base, worse, gate=["token_f1"])


def test_improvements_errors_and_question_set_changes_are_reported() -> None:
    base = make_run({**ALL_RIGHT, "q1": ["nope"]})
    cand = make_run({**ALL_RIGHT, "q3": RuntimeError("down")}, sha="other")
    cand.questions = [q for q in cand.questions if q.id != "q4"]
    cand.questions.append(cand.questions[0].model_copy(update={"id": "q9"}))

    result = compare_runs(base, cand, tolerance=1)

    assert result.newly_passing == ["q1"]
    assert result.newly_failing == ["q3"]
    assert result.newly_erroring == ["q3"]
    assert result.only_in_baseline == ["q4"]
    assert result.only_in_candidate == ["q9"]
    assert "golden set changed" in result.warnings[0]
    text = format_summary(result)
    for fragment in ("newly erroring: q3", "only in baseline: q4", "warning:"):
        assert fragment in text


def test_float_noise_does_not_count_as_a_regression() -> None:
    base, cand = make_run(ALL_RIGHT), make_run(ALL_RIGHT)
    cand.aggregates = {k: v - 1e-15 for k, v in cand.aggregates.items()}

    assert compare_runs(base, cand, tolerance=0).passed


def test_invalid_arguments() -> None:
    run = make_run(ALL_RIGHT)
    with pytest.raises(ValueError, match="negative"):
        compare_runs(run, run, tolerance=-0.1)
    other = run.model_copy(update={"ks": [5]})
    with pytest.raises(ValueError, match="share no @k"):
        compare_runs(run, other)


def test_tolerance_for_unknown_metric_is_rejected() -> None:
    run = make_run(ALL_RIGHT)
    with pytest.raises(ValueError, match="unknown metrics: recal@3"):
        compare_runs(run, run, tolerances={"recal@3": 0.1})


def save(run: RunResult, path: Path) -> Path:
    run.save(path)
    return path


def invoke(*args: str):
    return CliRunner().invoke(app, ["compare", *args])


def test_update_baseline_when_candidate_is_the_baseline(tmp_path: Path) -> None:
    base = save(make_run(ALL_RIGHT), tmp_path / "base.json")
    original = base.read_text(encoding="utf-8")

    result = invoke(
        "--baseline", str(base), "--candidate", str(base), "--update-baseline"
    )

    assert result.exit_code == 0, result.output
    assert "already up to date" in result.output
    assert base.read_text(encoding="utf-8") == original


def test_cli_exit_codes_and_update_baseline(tmp_path: Path) -> None:
    base = save(make_run(ALL_RIGHT), tmp_path / "base.json")
    good = save(make_run(ALL_RIGHT), tmp_path / "good.json")
    bad = save(make_run({**ALL_RIGHT, "q2": ["x"]}), tmp_path / "bad.json")
    original = base.read_text(encoding="utf-8")

    failed = invoke(
        "--baseline", str(base), "--candidate", str(bad), "--update-baseline"
    )
    assert failed.exit_code == 1
    assert "baseline not updated" in failed.output
    assert base.read_text(encoding="utf-8") == original

    passed = invoke(
        "--baseline", str(base), "--candidate", str(good), "--update-baseline"
    )
    assert passed.exit_code == 0, passed.output
    assert "updated" in passed.output
    assert base.read_text(encoding="utf-8") == good.read_text(encoding="utf-8")

    tolerated = invoke(
        "--baseline", str(base), "--candidate", str(bad), "--tolerance", "0.3"
    )
    assert tolerated.exit_code == 0
    gated = invoke(
        "--baseline",
        str(base),
        "--candidate",
        str(bad),
        "--tolerance",
        "0.3",
        "--tolerance-for",
        "hit@3=0",
        "--metric",
        "hit@3",
    )
    assert gated.exit_code == 1


def test_cli_max_latency_increase_gates_exit_code(tmp_path: Path) -> None:
    base = save(_with_latency(make_run(ALL_RIGHT), 10.0, 20.0), tmp_path / "b.json")
    slow = save(_with_latency(make_run(ALL_RIGHT), 10.0, 90.0), tmp_path / "s.json")

    assert invoke("--baseline", str(base), "--candidate", str(slow)).exit_code == 0
    gated = invoke(
        "--baseline", str(base), "--candidate", str(slow), "--max-latency-increase", "1"
    )
    assert gated.exit_code == 1
    assert "latency p95" in gated.output
    bad = invoke(
        "--baseline",
        str(base),
        "--candidate",
        str(base),
        "--max-latency-increase",
        "-1",
    )
    assert bad.exit_code == 2


@pytest.mark.parametrize(
    "extra",
    [
        ["--tolerance-for", "hit@3"],
        ["--tolerance-for", "hit@3=abc"],
        ["--metric", "nope@1"],
        ["--tolerance", "-1"],
    ],
)
def test_cli_usage_errors_exit_2(tmp_path: Path, extra: list[str]) -> None:
    base = save(make_run(ALL_RIGHT), tmp_path / "base.json")

    result = invoke("--baseline", str(base), "--candidate", str(base), *extra)

    assert result.exit_code == 2


def test_cli_missing_or_invalid_run_file_exits_2(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")

    assert (
        invoke("--baseline", str(tmp_path / "x"), "--candidate", str(bad)).exit_code
        == 2
    )
    assert invoke("--baseline", str(bad), "--candidate", str(bad)).exit_code == 2


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    "path",
    [
        ("aggregates", "hit@1"),
        ("aggregate_samples", "hit@1", 0),
        ("questions", 0, "metrics", "hit@1"),
        ("questions", 0, "latency_ms"),
        ("latency_ms_p95",),
    ],
)
@pytest.mark.parametrize("role", ["--baseline", "--candidate"])
def test_cli_rejects_non_finite_numbers_in_a_run_file(
    tmp_path: Path, role: str, path: tuple[str | int, ...], value: float
) -> None:
    # NaN compares false with everything, so it would let a regression pass.
    good = save(make_run(ALL_RIGHT), tmp_path / "good.json")
    data = json.loads(good.read_text(encoding="utf-8"))
    data.setdefault("aggregate_samples", {}).setdefault("hit@1", [1.0])
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data), encoding="utf-8")
    other = "--candidate" if role == "--baseline" else "--baseline"

    result = invoke(role, str(broken), other, str(good))

    assert result.exit_code == 2
    assert f"{broken}: not a valid run file" in result.output
    assert "finite" in result.output


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("not json", "Invalid JSON"),
        ("[]", "Input should be an object"),
        ("{}", "created_at: Field required"),
    ],
)
def test_cli_invalid_run_file_error_names_the_file(
    tmp_path: Path, content: str, reason: str
) -> None:
    good = save(make_run(ALL_RIGHT), tmp_path / "good.json")
    bad = tmp_path / "bad.json"
    bad.write_text(content, encoding="utf-8")

    result = invoke("--baseline", str(good), "--candidate", str(bad))

    assert result.exit_code == 2
    assert f"{bad}: not a valid run file" in result.output
    assert reason in result.output
    assert "errors.pydantic.dev" not in result.output
    assert "validation error for" not in result.output


def test_cli_run_file_question_without_hit_metric_is_invalid(tmp_path: Path) -> None:
    # compare reads hit@K for every question; a missing one used to raise a
    # KeyError traceback with exit 1, which CI reads as a regression.
    good = save(make_run(ALL_RIGHT), tmp_path / "good.json")
    data = json.loads(good.read_text(encoding="utf-8"))
    del data["questions"][1]["metrics"]["hit@3"]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data), encoding="utf-8")

    result = invoke("--baseline", str(good), "--candidate", str(broken))

    assert result.exit_code == 2
    assert f"{broken}: not a valid run file" in result.output
    assert "q2" in result.output
    assert "hit@3" in result.output
    assert "Traceback" not in result.output


def test_cli_run_file_with_duplicate_question_id_is_invalid(tmp_path: Path) -> None:
    # compare indexes questions by id, so a repeated id would let the last
    # entry silently replace the others and hide a failing question.
    good = save(make_run(ALL_RIGHT), tmp_path / "good.json")
    data = json.loads(good.read_text(encoding="utf-8"))
    data["questions"].append(data["questions"][1])
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data), encoding="utf-8")

    result = invoke("--baseline", str(good), "--candidate", str(broken))

    assert result.exit_code == 2
    assert f"{broken}: not a valid run file" in result.output
    assert "duplicate question id 'q2'" in result.output
    assert "Traceback" not in result.output


def test_cli_rejects_misspelled_tolerance_for(tmp_path: Path) -> None:
    base = save(make_run(ALL_RIGHT), tmp_path / "base.json")
    result = invoke(
        "--baseline",
        str(base),
        "--candidate",
        str(base),
        "--tolerance-for",
        "recal@3=0.1",
    )
    assert result.exit_code == 2
    assert "recal@3" in result.output


@pytest.mark.parametrize(
    "kwargs",
    [{"tolerance": float("nan")}, {"tolerances": {"hit@3": float("nan")}}],
)
def test_nan_tolerance_is_rejected(kwargs: dict) -> None:
    worse = {**ALL_RIGHT, "q2": ["zzz"]}

    with pytest.raises(ValueError, match="NaN"):
        compare_runs(make_run(ALL_RIGHT), make_run(worse), **kwargs)


def test_cli_rejects_nan_tolerance(tmp_path: Path) -> None:
    base = save(make_run(ALL_RIGHT), tmp_path / "base.json")
    result = invoke(
        "--baseline", str(base), "--candidate", str(base), "--tolerance", "nan"
    )
    assert result.exit_code == 2
    assert "NaN" in result.output


def tagged_run(answers: dict[str, list[str]], tags: dict[str, tuple[str, ...]]):
    items = [
        GoldenItem(
            id=f"q{i}",
            query=f"q{i}",
            relevant_ids=(f"d{i}",),
            tags=tags.get(f"q{i}", ()),
        )
        for i in range(1, 5)
    ]
    return run_pipeline(items, lambda query: answers[query], ks=[1, 3])


TAGS = {
    "q1": ("billing",),
    "q2": ("billing", "faq"),
    "q3": ("faq",),
}


def test_slices_show_a_drop_confined_to_one_tag_without_gating() -> None:
    broken = {**ALL_RIGHT, "q1": ["d9"]}
    result = compare_runs(
        tagged_run(ALL_RIGHT, TAGS),
        tagged_run(broken, TAGS),
        gate=["hit@3"],
        tolerance=1.0,
    )
    by_tag = {s.tag: s for s in result.slices}
    assert set(by_tag) == {"billing", "faq"}
    assert by_tag["billing"].questions == 2
    assert by_tag["billing"].baseline == 1.0
    assert by_tag["billing"].candidate == 0.5
    assert by_tag["billing"].delta == -0.5
    assert by_tag["faq"].delta == 0.0
    assert [s.tag for s in result.slices] == ["billing", "faq"]  # worst first
    assert result.passed  # slices are informational
    text = format_summary(result)
    assert "by tag (hit@3, not gated):" in text
    assert "billing: 1.000 -> 0.500 (-0.500, 2 questions)" in text


def test_slices_ignore_questions_missing_from_one_run() -> None:
    base = tagged_run(ALL_RIGHT, TAGS)
    cand = base.model_copy(update={"questions": base.questions[1:]})
    result = compare_runs(base, cand)
    assert {s.tag: s.questions for s in result.slices} == {"billing": 1, "faq": 2}


def test_runs_without_tags_have_no_slices() -> None:
    result = compare_runs(make_run(ALL_RIGHT), make_run(ALL_RIGHT))
    assert result.slices == []
    assert "by tag" not in format_summary(result)


def test_a_repeated_tag_counts_the_question_once() -> None:
    tags = {"q1": ("billing", "billing"), "q2": ("billing",)}
    broken = {**ALL_RIGHT, "q1": ["d9"]}

    result = compare_runs(tagged_run(ALL_RIGHT, tags), tagged_run(broken, tags))

    (billing,) = result.slices
    assert billing.questions == 2
    assert billing.candidate == 0.5


def _with_latency(run: RunResult, p50: float, p95: float) -> RunResult:
    return run.model_copy(update={"latency_ms_p50": p50, "latency_ms_p95": p95})


def test_latency_is_reported_but_not_gated_by_default() -> None:
    base = _with_latency(make_run(ALL_RIGHT), 10.0, 20.0)
    slow = _with_latency(make_run(ALL_RIGHT), 100.0, 400.0)

    result = compare_runs(base, slow)

    assert result.passed
    assert result.latency is not None
    assert result.latency.candidate_p95_ms == 400.0
    assert result.latency.max_increase is None
    assert "latency" not in format_summary(result)


def test_max_latency_increase_fails_a_slower_candidate() -> None:
    base = _with_latency(make_run(ALL_RIGHT), 10.0, 20.0)
    slow = _with_latency(make_run(ALL_RIGHT), 12.0, 31.0)

    result = compare_runs(base, slow, max_latency_increase=0.5)

    assert not result.passed
    assert result.latency is not None and result.latency.regressed
    summary = format_summary(result)
    assert "FAIL" in summary
    assert "latency p95: 20.0ms -> 31.0ms (+55%) REGRESSED (limit +50%)" in summary


def test_max_latency_increase_allows_growth_within_the_limit() -> None:
    base = _with_latency(make_run(ALL_RIGHT), 10.0, 20.0)
    candidate = _with_latency(make_run(ALL_RIGHT), 10.0, 30.0)

    result = compare_runs(base, candidate, max_latency_increase=0.5)

    assert result.passed
    assert "latency p95: 20.0ms -> 30.0ms (+50%); p50" in format_summary(result)


def test_max_latency_increase_is_skipped_for_a_zero_baseline() -> None:
    base = _with_latency(make_run(ALL_RIGHT), 0.0, 0.0)
    candidate = _with_latency(make_run(ALL_RIGHT), 5.0, 9.0)

    result = compare_runs(base, candidate, max_latency_increase=0.1)

    assert result.passed
    assert any("--max-latency-increase was not applied" in w for w in result.warnings)


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_max_latency_increase_rejects_invalid_values(bad: float) -> None:
    run = make_run(ALL_RIGHT)
    with pytest.raises(ValueError, match="max latency increase"):
        compare_runs(run, run, max_latency_increase=bad)


def test_a_newly_erroring_question_fails_even_within_tolerance() -> None:
    base = make_run(ALL_RIGHT)
    cand = make_run({**ALL_RIGHT, "q1": RuntimeError("boom")})

    result = compare_runs(base, cand, tolerance=1)

    assert not any(m.regressed for m in result.metrics)
    assert result.newly_erroring == ["q1"]
    assert result.passed is False
    assert format_summary(result).startswith("FAIL")


def test_new_errors_can_be_allowed() -> None:
    base = make_run(ALL_RIGHT)
    cand = make_run({**ALL_RIGHT, "q1": RuntimeError("boom")})

    result = compare_runs(base, cand, tolerance=1, fail_on_new_errors=False)

    assert result.newly_erroring == ["q1"]
    assert result.passed is True


def test_an_error_present_in_the_baseline_does_not_fail_the_gate() -> None:
    broken = {**ALL_RIGHT, "q1": RuntimeError("boom")}

    result = compare_runs(make_run(broken), make_run(broken), tolerance=1)

    assert result.newly_erroring == []
    assert result.passed is True


def test_cli_new_errors_gate_and_opt_out(tmp_path: Path) -> None:
    base = save(make_run(ALL_RIGHT), tmp_path / "b.json")
    cand = save(
        make_run({**ALL_RIGHT, "q1": RuntimeError("boom")}), tmp_path / "c.json"
    )
    args = ("--baseline", str(base), "--candidate", str(cand), "--tolerance", "1")

    failed = invoke(*args)
    assert failed.exit_code == 1
    assert "newly erroring: q1" in failed.output
    assert invoke(*args, "--allow-new-errors").exit_code == 0


@pytest.mark.parametrize("kind", ["not_utf8", "directory", "missing"])
def test_cli_unreadable_run_file_error_names_the_file(
    tmp_path: Path, kind: str
) -> None:
    good = save(make_run(ALL_RIGHT), tmp_path / "good.json")
    bad = tmp_path / "bad.json"
    if kind == "not_utf8":
        bad.write_bytes(b"\xff\xfe\x00")
    elif kind == "directory":
        bad.mkdir()

    result = invoke("--baseline", str(good), "--candidate", str(bad))

    assert result.exit_code == 2
    assert f"error: {bad}: " in result.output
    assert "Traceback" not in result.output


def _billing_drop() -> tuple[RunResult, RunResult]:
    broken = {**ALL_RIGHT, "q1": ["d9"]}
    return tagged_run(ALL_RIGHT, TAGS), tagged_run(broken, TAGS)


def test_max_slice_drop_fails_when_one_tag_drops_too_far() -> None:
    base, cand = _billing_drop()

    result = compare_runs(
        base, cand, gate=["hit@3"], tolerance=1.0, max_slice_drop=0.25
    )

    assert not result.passed
    assert [s.tag for s in result.slice_regressions] == ["billing"]
    assert result.regressions == []  # the averages stayed inside the tolerance
    text = format_summary(result)
    assert text.startswith("FAIL")
    assert "by tag (hit@3, fails on a drop above 0.25):" in text
    assert "billing: 1.000 -> 0.500 (-0.500, 2 questions) REGRESSED" in text
    assert "faq: 1.000 -> 1.000 (+0.000, 2 questions)\n" in text + "\n"


def test_max_slice_drop_allows_a_drop_equal_to_the_limit() -> None:
    base, cand = _billing_drop()

    result = compare_runs(base, cand, gate=["hit@3"], tolerance=1.0, max_slice_drop=0.5)

    assert result.passed
    assert result.slice_regressions == []


def test_slices_do_not_gate_without_max_slice_drop() -> None:
    base, cand = _billing_drop()

    result = compare_runs(base, cand, gate=["hit@3"], tolerance=1.0)

    assert result.passed
    assert result.max_slice_drop is None
    assert all(not s.regressed for s in result.slices)


@pytest.mark.parametrize("bad", [-0.1, float("nan")])
def test_max_slice_drop_rejects_invalid_values(bad: float) -> None:
    run = make_run(ALL_RIGHT)
    with pytest.raises(ValueError, match="max slice drop"):
        compare_runs(run, run, max_slice_drop=bad)


def test_cli_max_slice_drop_gates_exit_code(tmp_path: Path) -> None:
    base_run, cand_run = _billing_drop()
    base = save(base_run, tmp_path / "b.json")
    cand = save(cand_run, tmp_path / "c.json")
    common = ("--baseline", str(base), "--candidate", str(cand), "--tolerance", "1")

    assert invoke(*common).exit_code == 0
    gated = invoke(*common, "--max-slice-drop", "0.2")
    assert gated.exit_code == 1
    assert "billing" in gated.output and "REGRESSED" in gated.output
    assert invoke(*common, "--max-slice-drop", "-1").exit_code == 2


def test_metrics_present_in_only_one_run_are_reported_as_not_gated() -> None:
    base = make_run(ALL_RIGHT)
    base.aggregates["judge_relevance"] = 0.9
    base.aggregates["judge_faithfulness"] = 0.8
    cand = make_run(ALL_RIGHT)
    cand.aggregates["token_f1"] = 1.0

    result = compare_runs(base, cand)

    assert result.passed
    assert result.warnings == [
        "metrics only in the baseline (not gated): judge_faithfulness, judge_relevance",
        "metrics only in the candidate (not gated): token_f1",
    ]
    assert "warning: metrics only in the baseline" in format_summary(result)


def test_no_warning_when_both_runs_have_the_same_metrics_or_a_gate_is_given() -> None:
    base, cand = make_run(ALL_RIGHT), make_run(ALL_RIGHT)
    assert compare_runs(base, cand).warnings == []

    base.aggregates["judge_relevance"] = 0.9
    assert compare_runs(base, cand, gate=["hit@3"]).warnings == []
