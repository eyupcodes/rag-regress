"""The composite action's PR comment step must never decide the job result."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

# The step runs under bash on Linux and macOS runners and needs a POSIX fake ``gh``.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the step script is tested with POSIX shell tools"
)

ACTION = Path(__file__).resolve().parent.parent / "action.yml"


def _step_script(step_name: str) -> str:
    """The ``run`` block of a step, dedented, read without a YAML parser."""
    lines = ACTION.read_text(encoding="utf-8").splitlines()
    start = next(i for i, ln in enumerate(lines) if step_name in ln)
    run = next(i for i in range(start, len(lines)) if lines[i].strip() == "run: |")
    block: list[str] = []
    for line in lines[run + 1 :]:
        if line.strip() and not line.startswith("        "):
            break
        block.append(line)
    return textwrap.dedent("\n".join(block))


def _run(tmp_path: Path, gh_body: str) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(f"#!/bin/sh\n{gh_body}\n", encoding="utf-8")
    gh.chmod(0o755)
    report = tmp_path / "report.md"
    report.write_text("report", encoding="utf-8")
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "REPO": "o/r",
        "PR": "1",
        "REPORT": str(report),
    }
    return subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-eo",
            "pipefail",
            "-c",
            _step_script("Comment on the pull request"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_comment_step_posts_when_gh_works(tmp_path: Path) -> None:
    result = _run(tmp_path, 'echo "$@" >> "$0.log"')
    assert result.returncode == 0
    assert "::warning" not in result.stdout
    log = (tmp_path / "bin" / "gh.log").read_text(encoding="utf-8")
    assert "--method POST" in log


def test_comment_step_does_not_fail_when_gh_is_forbidden(tmp_path: Path) -> None:
    result = _run(tmp_path, 'echo "HTTP 403: Resource not accessible" >&2; exit 1')
    assert result.returncode == 0
    assert "::warning" in result.stdout
    assert "job summary" in result.stdout


def _run_step(tmp_path: Path, run_args: str) -> list[str]:
    """Run the 'Run the golden set' step with a fake ``rag-regress``; return argv."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "rag-regress"
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$0.argv"\n', encoding="utf-8")
    fake.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GOLDEN": "eval/golden.jsonl",
        "PIPELINE": "app:answer",
        "RUNNER_TEMP": str(tmp_path),
        "RUN_ARGS": run_args,
    }
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-eo",
            "pipefail",
            "-c",
            _step_script("Run the golden set"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return (bin_dir / "rag-regress.argv").read_text(encoding="utf-8").splitlines()


def test_run_step_passes_run_args_to_rag_regress(tmp_path: Path) -> None:
    argv = _run_step(tmp_path, "--k 1 --k 10 --repeats 3")
    assert argv[:1] == ["run"]
    assert argv[argv.index("--golden") + 1] == "eval/golden.jsonl"
    assert argv[argv.index("--pipeline") + 1] == "app:answer"
    assert argv[-6:] == ["--k", "1", "--k", "10", "--repeats", "3"]


def test_run_step_without_run_args_is_unchanged(tmp_path: Path) -> None:
    argv = _run_step(tmp_path, "")
    assert argv == [
        "run",
        "--golden",
        "eval/golden.jsonl",
        "--pipeline",
        "app:answer",
        "--out",
        f"{tmp_path}/rag-regress-candidate.json",
    ]


def test_install_step_includes_the_judge_extra() -> None:
    # run-args may carry --judge-model, which needs httpx from the judge extra.
    text = ACTION.read_text(encoding="utf-8")
    assert '--quiet "$GITHUB_ACTION_PATH[judge]"' in text
