"""Command line.

``rag-regress run`` measures a pipeline on a golden set; ``rag-regress compare``
gates a candidate run against a baseline. Exit codes: 0 pass, 1 regression,
2 usage or input error.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from . import __version__
from .compare import DEFAULT_TOLERANCE, compare_runs, format_summary
from .golden import GoldenSetError, load_golden_set
from .judge import JudgeError, judge_from_env
from .metrics import DEFAULT_KS
from .report import render_json, render_markdown
from .runner import (
    PipelineLoadError,
    RunResult,
    file_sha256,
    load_pipeline,
    run_pipeline,
)

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _check_writable(path: Path) -> None:
    """Exit 2 before any work if ``path`` cannot be written.

    Missing parent directories are fine (they get created); nothing is created
    or truncated here, so a failed run leaves an existing file alone.
    """
    reason = None
    if path.is_dir():
        reason = "is a directory"
    else:
        anchor = path.absolute().parent
        while not anchor.exists() and anchor != anchor.parent:
            anchor = anchor.parent
        target = path.absolute() if path.exists() else anchor
        if not anchor.is_dir():
            reason = f"{anchor} is not a directory"
        elif not os.access(target, os.W_OK):
            reason = "permission denied"
    if reason:
        typer.echo(f"error: cannot write {path}: {reason}", err=True)
        raise typer.Exit(2)


def _same_file(first: Path, second: Path) -> bool:
    if first.exists() and second.exists():
        return os.path.samefile(first, second)
    return first.absolute().resolve() == second.absolute().resolve()


def _check_distinct(outputs: dict[str, Path], inputs: dict[str, Path]) -> None:
    """Exit 2 if an output is the same file as an input or as another output.

    Writing it would destroy the input (or one report would replace the other).
    """
    others = list(inputs.items())
    for name, path in outputs.items():
        for other_name, other in others:
            if _same_file(path, other):
                typer.echo(
                    f"error: {name} must not be the same file as {other_name}: {path}",
                    err=True,
                )
                raise typer.Exit(2)
        others.append((name, path))


def _write(path: Path, write: Callable[[], object]) -> None:
    """Run ``write`` and turn an OSError into the documented exit code 2."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write()
    except OSError as exc:
        typer.echo(f"error: cannot write {path}: {exc.strerror or exc}", err=True)
        raise typer.Exit(2) from None


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"rag-regress {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            help="Show the version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
) -> None:
    """Catch quality regressions in RAG pipelines."""


@app.command()
def run(
    golden: Annotated[Path, typer.Option(help="Golden set (JSONL).")],
    pipeline: Annotated[
        str, typer.Option(help="Callable to test, as 'package.module:function'.")
    ],
    out: Annotated[Path, typer.Option(help="Where to write the run (JSON).")],
    k: Annotated[
        list[int] | None,
        typer.Option(min=1, help="Cut-off for @k metrics; repeatable."),
    ] = None,
    repeats: Annotated[
        int,
        typer.Option(
            min=1, help="Run every question N times (nondeterministic pipelines)."
        ),
    ] = 1,
    judge_model: Annotated[
        str | None,
        typer.Option(help="Add LLM-judge scores with this model (needs an API key)."),
    ] = None,
    judge_base_url: Annotated[
        str | None, typer.Option(help="OpenAI-compatible endpoint for the judge.")
    ] = None,
    judge_cache: Annotated[
        Path, typer.Option(help="Cache of judge replies, so reruns score the same.")
    ] = Path(".rag-regress-cache/judge.json"),
) -> None:
    """Run PIPELINE on every golden question and write a run file."""
    # Resolve 'module:function' against the project being tested.
    sys.path.insert(0, str(Path.cwd()))
    _check_distinct({"--out": out}, {"--golden": golden})
    _check_writable(out)
    try:
        items = load_golden_set(golden)
        fn = load_pipeline(pipeline)
        judge = (
            judge_from_env(judge_model, base_url=judge_base_url, cache_path=judge_cache)
            if judge_model
            else None
        )
    except (GoldenSetError, PipelineLoadError, JudgeError, ImportError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None

    result = run_pipeline(
        items,
        fn,
        ks=k or DEFAULT_KS,
        repeats=repeats,
        golden_sha256=file_sha256(golden),
        judge=judge,
    )
    _write(out, lambda: result.save(out))

    headline = [
        m for m in ("hit@5", "recall@5", "mrr@10", "token_f1") if m in result.aggregates
    ]
    summary = ", ".join(f"{m}={result.aggregates[m]:.3f}" for m in headline)
    typer.echo(f"{len(result.questions)} questions, {result.errors} errors. {summary}")
    typer.echo(f"wrote {out}")


def _parse_overrides(values: list[str]) -> dict[str, float]:
    overrides = {}
    for value in values:
        name, sep, number = value.partition("=")
        try:
            overrides[name] = float(number)
        except ValueError:
            sep = ""
        if not sep or not name:
            raise typer.BadParameter(f"{value!r}: expected METRIC=VALUE")
    return overrides


@app.command()
def compare(
    baseline: Annotated[Path, typer.Option(help="Baseline run (JSON).")],
    candidate: Annotated[Path, typer.Option(help="Candidate run (JSON).")],
    tolerance: Annotated[
        float, typer.Option(help="Allowed drop for every metric (absolute).")
    ] = DEFAULT_TOLERANCE,
    tolerance_for: Annotated[
        list[str] | None,
        typer.Option(help="Per-metric override, e.g. recall@5=0.05; repeatable."),
    ] = None,
    metric: Annotated[
        list[str] | None,
        typer.Option(help="Gate only these metrics; repeatable. Default: all."),
    ] = None,
    max_latency_increase: Annotated[
        float | None,
        typer.Option(
            help="Also fail if p95 latency grows by more than this ratio, e.g. 0.5."
        ),
    ] = None,
    max_slice_drop: Annotated[
        float | None,
        typer.Option(
            help="Also fail if the hit rate of any tag drops by more than this "
            "(absolute), e.g. 0.2."
        ),
    ] = None,
    allow_new_errors: Annotated[
        bool,
        typer.Option(
            help="Do not fail when a question raises in the candidate but not "
            "in the baseline."
        ),
    ] = False,
    update_baseline: Annotated[
        bool,
        typer.Option(
            help="If nothing regressed, copy the candidate over the baseline."
        ),
    ] = False,
    report_md: Annotated[
        Path | None, typer.Option(help="Also write a Markdown report (PR comment).")
    ] = None,
    report_json: Annotated[
        Path | None, typer.Option(help="Also write the comparison as JSON.")
    ] = None,
) -> None:
    """Fail (exit 1) if CANDIDATE is worse than BASELINE beyond tolerance."""
    _check_distinct(
        {
            name: path
            for name, path in (
                ("--report-md", report_md),
                ("--report-json", report_json),
            )
            if path is not None
        },
        {"--baseline": baseline, "--candidate": candidate},
    )
    for path in (report_md, report_json):
        if path is not None:
            _check_writable(path)
    try:
        base, cand = RunResult.load(baseline), RunResult.load(candidate)
        result = compare_runs(
            base,
            cand,
            tolerance=tolerance,
            tolerances=_parse_overrides(tolerance_for or []),
            gate=metric,
            max_latency_increase=max_latency_increase,
            max_slice_drop=max_slice_drop,
            fail_on_new_errors=not allow_new_errors,
        )
    except (OSError, ValidationError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(2) from None

    typer.echo(format_summary(result))
    for path, render in ((report_md, render_markdown), (report_json, render_json)):
        if path is not None:
            _write(path, partial(path.write_text, render(result), encoding="utf-8"))
    if not result.passed:
        if update_baseline:
            typer.echo("baseline not updated: the candidate regressed")
        raise typer.Exit(1)
    if update_baseline:
        if _same_file(baseline, candidate):
            # copyfile would raise SameFileError; there is nothing to copy.
            typer.echo(f"{baseline} already up to date: it is the candidate")
        else:
            _write(baseline, lambda: shutil.copyfile(candidate, baseline))
            typer.echo(f"updated {baseline}")
