"""Compare a candidate run with a baseline and decide pass or fail.

A metric regresses when the candidate mean is lower than the baseline mean by
more than its tolerance (absolute, default 0.02). Every metric present in
both runs is gated unless the caller names a subset.

A metric that only one run has (the judge failed in the candidate, a different
set of cut-offs) cannot be compared; it is reported as a warning, not gated.

Averages can hide a question that went from right to wrong while another went
the other way, so the comparison also lists per-question changes, judged by
``hit@K`` at the largest cut-off both runs share.

Runs made with ``--repeats`` carry one mean per repeat. The allowed drop then
widens to ``NOISE_Z`` combined standard errors of the two means when that is
larger than the tolerance, so run-to-run noise in a nondeterministic pipeline
is not reported as a regression, while a drop well beyond it still is.
Questions whose hit rate is strictly between 0 and 1 in the candidate are
listed as flaky.

Tag slices are informational unless the caller sets ``max_slice_drop``: then a
tag whose hit rate drops by more than that fails the comparison, so a topic
that matters cannot regress behind a steady average.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Mapping

from pydantic import BaseModel

from .metrics import metric_sort_key
from .runner import QuestionResult, RunResult

DEFAULT_TOLERANCE = 0.02
NOISE_Z = 2.0


class MetricDelta(BaseModel):
    name: str
    baseline: float
    candidate: float
    delta: float
    tolerance: float
    noise: float = 0.0
    regressed: bool


class SliceDelta(BaseModel):
    """Hit rate of the questions sharing one tag, in both runs (informational)."""

    tag: str
    questions: int
    baseline: float
    candidate: float
    delta: float
    regressed: bool = False


class LatencyDelta(BaseModel):
    """p50/p95 latency of both runs; gated only when a limit is given."""

    baseline_p50_ms: float
    candidate_p50_ms: float
    baseline_p95_ms: float
    candidate_p95_ms: float
    max_increase: float | None = None
    regressed: bool = False


class Comparison(BaseModel):
    passed: bool
    hit_metric: str
    metrics: list[MetricDelta]
    newly_failing: list[str]
    newly_passing: list[str]
    newly_erroring: list[str]
    flaky: list[str] = []
    slices: list[SliceDelta] = []
    max_slice_drop: float | None = None
    latency: LatencyDelta | None = None
    only_in_baseline: list[str]
    only_in_candidate: list[str]
    warnings: list[str]

    @property
    def regressions(self) -> list[MetricDelta]:
        return [m for m in self.metrics if m.regressed]

    @property
    def slice_regressions(self) -> list[SliceDelta]:
        return [s for s in self.slices if s.regressed]


def _standard_error(samples: list[float] | None) -> float:
    """Standard error of the mean of per-repeat aggregates (0 for one run)."""
    if not samples or len(samples) < 2:
        return 0.0
    return statistics.stdev(samples) / math.sqrt(len(samples))


def _tag_slices(
    base_q: Mapping[str, QuestionResult],
    cand_q: Mapping[str, QuestionResult],
    hit: str,
    max_drop: float | None = None,
) -> list[SliceDelta]:
    """Mean ``hit`` per tag over the questions both runs answered, worst drop first.

    A question with several tags counts once in each of its tags. A slice is
    marked ``regressed`` only when ``max_drop`` is given and its drop exceeds it.
    """
    by_tag: dict[str, list[str]] = {}
    for qid, after in cand_q.items():
        if qid in base_q:
            for tag in dict.fromkeys(after.tags):
                by_tag.setdefault(tag, []).append(qid)
    slices = []
    for tag, ids in by_tag.items():
        mean_before = statistics.fmean(base_q[i].metrics[hit] for i in ids)
        mean_after = statistics.fmean(cand_q[i].metrics[hit] for i in ids)
        slices.append(
            SliceDelta(
                tag=tag,
                questions=len(ids),
                baseline=mean_before,
                candidate=mean_after,
                delta=mean_after - mean_before,
                regressed=max_drop is not None
                and round(mean_before - mean_after, 12) > max_drop,
            )
        )
    return sorted(slices, key=lambda s: (s.delta, s.tag))


def compare_runs(
    baseline: RunResult,
    candidate: RunResult,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    tolerances: Mapping[str, float] | None = None,
    gate: Iterable[str] | None = None,
    max_latency_increase: float | None = None,
    max_slice_drop: float | None = None,
    fail_on_new_errors: bool = True,
) -> Comparison:
    """Compare two runs.

    A question that raises in ``candidate`` but not in ``baseline`` fails the gate
    unless ``fail_on_new_errors`` is false: a single crash is easily absorbed by
    the tolerance on an average.
    """
    if max_latency_increase is not None and not max_latency_increase >= 0:
        raise ValueError("max latency increase must be a number >= 0")
    if max_slice_drop is not None and not max_slice_drop >= 0:
        raise ValueError("max slice drop must be a number >= 0")
    given = [tolerance, *(tolerances or {}).values()]
    if any(math.isnan(t) for t in given):
        # NaN compares false with everything, which would switch the gate off.
        raise ValueError("tolerances must be numbers, not NaN")
    if any(t < 0 for t in given):
        raise ValueError("tolerances must not be negative")
    tolerances = dict(tolerances or {})

    shared = sorted(
        set(baseline.aggregates) & set(candidate.aggregates), key=metric_sort_key
    )
    unknown = [n for n in tolerances if n not in shared]
    if unknown:
        raise ValueError(f"tolerance set for unknown metrics: {', '.join(unknown)}")
    names = shared if gate is None else list(dict.fromkeys(gate))
    missing = [n for n in names if n not in shared]
    if missing:
        raise ValueError(f"metrics not in both runs: {', '.join(missing)}")

    deltas = []
    for name in names:
        base, cand = baseline.aggregates[name], candidate.aggregates[name]
        noise = NOISE_Z * math.hypot(
            _standard_error(baseline.aggregate_samples.get(name)),
            _standard_error(candidate.aggregate_samples.get(name)),
        )
        allowed = max(tolerances.get(name, tolerance), noise)
        delta = cand - base
        deltas.append(
            MetricDelta(
                name=name,
                baseline=base,
                candidate=cand,
                delta=delta,
                tolerance=allowed,
                noise=noise,
                # Rounding keeps float noise (0.30000000000000004) from gating.
                regressed=round(-delta, 12) > allowed,
            )
        )

    shared_k = sorted(set(baseline.ks) & set(candidate.ks))
    if not shared_k:
        raise ValueError("the runs share no @k cut-off")
    hit = f"hit@{shared_k[-1]}"

    base_q = {q.id: q for q in baseline.questions}
    cand_q = {q.id: q for q in candidate.questions}
    newly_failing, newly_passing, newly_erroring = [], [], []
    for qid in (q for q in base_q if q in cand_q):
        before, after = base_q[qid], cand_q[qid]
        if before.metrics[hit] == 1.0 and after.metrics[hit] == 0.0:
            newly_failing.append(qid)
        elif before.metrics[hit] == 0.0 and after.metrics[hit] == 1.0:
            newly_passing.append(qid)
        if after.error and not before.error:
            newly_erroring.append(qid)

    warnings = []
    if gate is None:
        # A metric only one run has is not gated; say so, or a candidate that
        # lost its judge scores would pass as if nothing were missing.
        for label, only in (
            ("baseline", set(baseline.aggregates) - set(candidate.aggregates)),
            ("candidate", set(candidate.aggregates) - set(baseline.aggregates)),
        ):
            if only:
                names_text = ", ".join(sorted(only, key=metric_sort_key))
                warnings.append(
                    f"metrics only in the {label} (not gated): {names_text}"
                )
    if (
        baseline.golden_sha256
        and candidate.golden_sha256
        and baseline.golden_sha256 != candidate.golden_sha256
    ):
        warnings.append(
            "the golden set changed between the runs; averages may not be comparable"
        )

    slices = _tag_slices(base_q, cand_q, hit, max_slice_drop)

    latency = LatencyDelta(
        baseline_p50_ms=baseline.latency_ms_p50,
        candidate_p50_ms=candidate.latency_ms_p50,
        baseline_p95_ms=baseline.latency_ms_p95,
        candidate_p95_ms=candidate.latency_ms_p95,
        max_increase=max_latency_increase,
    )
    if max_latency_increase is not None:
        if baseline.latency_ms_p95 <= 0:
            warnings.append(
                "baseline p95 latency is 0, so --max-latency-increase was not applied"
            )
        else:
            latency.regressed = candidate.latency_ms_p95 > baseline.latency_ms_p95 * (
                1 + max_latency_increase
            )

    return Comparison(
        passed=not any(d.regressed for d in deltas)
        and not latency.regressed
        and not any(s.regressed for s in slices)
        and not (fail_on_new_errors and newly_erroring),
        hit_metric=hit,
        metrics=deltas,
        newly_failing=newly_failing,
        newly_passing=newly_passing,
        newly_erroring=newly_erroring,
        flaky=[q.id for q in candidate.questions if 0.0 < q.metrics[hit] < 1.0],
        slices=slices,
        max_slice_drop=max_slice_drop,
        latency=latency,
        only_in_baseline=sorted(set(base_q) - set(cand_q)),
        only_in_candidate=sorted(set(cand_q) - set(base_q)),
        warnings=warnings,
    )


def format_summary(result: Comparison) -> str:
    """Plain-text verdict for the terminal."""
    lines = [
        "PASS: no metric regressed" if result.passed else "FAIL: quality regressed"
    ]
    for m in result.regressions:
        lines.append(
            f"  {m.name}: {m.baseline:.3f} -> {m.candidate:.3f} "
            f"({m.delta:+.3f}, tolerance {m.tolerance:.3f})"
        )
    lat = result.latency
    if lat is not None and lat.max_increase is not None:
        change = (
            f" ({lat.candidate_p95_ms / lat.baseline_p95_ms - 1:+.0%})"
            if lat.baseline_p95_ms > 0
            else ""
        )
        gate = f" REGRESSED (limit +{lat.max_increase:.0%})" if lat.regressed else ""
        lines.append(
            f"  latency p95: {lat.baseline_p95_ms:.1f}ms -> "
            f"{lat.candidate_p95_ms:.1f}ms{change}{gate}; "
            f"p50: {lat.baseline_p50_ms:.1f}ms -> {lat.candidate_p50_ms:.1f}ms"
        )
    for label, ids in (
        (f"newly failing ({result.hit_metric})", result.newly_failing),
        (f"newly passing ({result.hit_metric})", result.newly_passing),
        ("newly erroring", result.newly_erroring),
        (f"flaky ({result.hit_metric} varies between repeats)", result.flaky),
        ("only in baseline", result.only_in_baseline),
        ("only in candidate", result.only_in_candidate),
    ):
        if ids:
            lines.append(f"  {label}: {', '.join(ids)}")
    if result.slices:
        gate = (
            "not gated"
            if result.max_slice_drop is None
            else f"fails on a drop above {result.max_slice_drop:g}"
        )
        lines.append(f"  by tag ({result.hit_metric}, {gate}):")
        lines.extend(
            f"    {s.tag}: {s.baseline:.3f} -> {s.candidate:.3f} "
            f"({s.delta:+.3f}, {s.questions} questions)"
            f"{' REGRESSED' if s.regressed else ''}"
            for s in result.slices
        )
    lines.extend(f"  warning: {w}" for w in result.warnings)
    return "\n".join(lines)
