"""Optional LLM-as-judge answer metrics.

Two scores in [0, 1], added only when a judge is configured and the pipeline
returned an answer:

- ``judge_relevance``: does the answer address the question?
- ``judge_faithfulness``: is every claim in the answer supported by the
  retrieved passages? Needs the pipeline to return ``contexts`` (the passage
  texts), so it is skipped otherwise.

The judge must reply with strict JSON. A malformed reply is retried, then the
question gets a ``judge_error`` and no judge scores; it is never scored 0 by
accident. Replies are cached on disk by (model, prompt), so re-running an
unchanged question returns the same score. Scores are still not comparable
across judge models or prompt versions, which is why the deterministic
metrics remain the default CI gate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable, Sequence
from datetime import UTC
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import httpx

# Statuses that usually clear up on their own: rate limiting and server hiccups.
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})

# The cache key includes the full prompt text, so editing a prompt below
# invalidates its cached replies automatically.
RELEVANCE_PROMPT = """You grade a question-answering system.
Question:
{query}

Answer:
{answer}

Does the answer directly address the question? Ignore whether it is true.
Reply with JSON only: {{"score": <number from 0 to 1>, "reason": "<one sentence>"}}"""

FAITHFULNESS_PROMPT = """You grade a question-answering system.
Retrieved passages:
{contexts}

Answer:
{answer}

What fraction of the answer's claims is supported by the passages above?
Use 1 if every claim is supported and 0 if none is.
Reply with JSON only: {{"score": <number from 0 to 1>, "reason": "<one sentence>"}}"""


class JudgeError(RuntimeError):
    """The judge could not produce a valid score."""


class JudgeClient(Protocol):
    def complete(self, prompt: str) -> str: ...


def _retry_after_seconds(value: str) -> float | None:
    """Parse ``Retry-After`` (seconds or HTTP date); ``None`` if unusable."""
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = max(0.0, when.timestamp() - time.time())
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


class OpenAICompatibleClient:
    """Chat completions over HTTP; works with OpenAI and compatible servers."""

    def __init__(
        self,
        model: str,
        *,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 2,
        backoff: float = 1.0,
        max_retry_delay: float = 30.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        try:
            import httpx  # optional dependency: pip install "rag-regress[judge]"
        except ImportError:
            raise JudgeError(
                'the LLM judge needs httpx: pip install "rag-regress[judge]"'
            ) from None

        self.model = model
        self.max_retries = max(0, max_retries)
        self.backoff = backoff
        self.max_retry_delay = max_retry_delay
        self._sleep = sleep
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def _delay(self, attempt: int, response: httpx.Response | None) -> float:
        """Seconds before the next try: ``Retry-After`` if usable, else backoff.

        ``Retry-After`` is either a number of seconds or an HTTP date.
        """
        delay = self.backoff * 2.0**attempt
        if response is not None:
            header = _retry_after_seconds(response.headers.get("Retry-After", ""))
            if header is not None:
                delay = header
        return min(delay, self.max_retry_delay)

    def _post(self, prompt: str) -> httpx.Response:
        """POST the prompt, retrying transient statuses and connection errors."""
        import httpx

        for attempt in range(self.max_retries + 1):
            last_try = attempt == self.max_retries
            try:
                response = self._http.post(
                    "/chat/completions",
                    json={
                        "model": self.model,
                        "temperature": 0,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
            except httpx.TransportError:
                if last_try:
                    raise
                self._sleep(self._delay(attempt, None))
                continue
            if response.status_code in RETRY_STATUSES and not last_try:
                self._sleep(self._delay(attempt, response))
                continue
            return response
        raise AssertionError("unreachable")  # pragma: no cover

    def complete(self, prompt: str) -> str:
        response = self._post(prompt)
        if response.is_error:
            raise JudgeError(
                f"judge {self.model!r} returned HTTP {response.status_code}: "
                f"{response.text[:200]}"
            )
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, LookupError, TypeError):
            content = None
        if isinstance(content, list):
            # Some servers return typed parts: [{"type": "text", "text": "..."}].
            parts = [
                part["text"]
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            content = "".join(parts) if parts else None
        if not isinstance(content, str):
            raise JudgeError(
                f"judge {self.model!r} returned no completion: {response.text[:200]}"
            )
        return content


class JudgeCache:
    """Replies keyed by (model, prompt), stored as one JSON file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._data: dict[str, str] = self._load()

    def _load(self) -> dict[str, str]:
        """Read the cache file; an invalid one is a ``JudgeError`` naming the path."""
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except OSError as exc:
            raise JudgeError(
                f"{self.path}: cannot read judge cache ({exc.strerror or exc})"
            ) from None
        except ValueError as exc:  # invalid JSON or invalid UTF-8
            raise JudgeError(
                f"{self.path}: judge cache is not valid JSON ({exc})"
            ) from None
        if not isinstance(data, dict) or not all(
            isinstance(value, str) for value in data.values()
        ):
            raise JudgeError(
                f"{self.path}: judge cache must be a JSON object of string replies"
            )
        return data

    @staticmethod
    def key(model: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\0{prompt}".encode()).hexdigest()

    def get(self, model: str, prompt: str) -> str | None:
        return self._data.get(self.key(model, prompt))

    def put(self, model: str, prompt: str, reply: str) -> None:
        self._data[self.key(model, prompt)] = reply
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._data, indent=1), encoding="utf-8")


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def _verdict_object(reply: str) -> dict[str, object] | None:
    """First JSON object in ``reply`` that has a ``score``, else the first object.

    Scanning with ``raw_decode`` keeps a verdict usable when the reply has other
    braces before or after it (``{"score": 1} (see {rubric})``).
    """
    decoder = json.JSONDecoder()
    first: dict[str, object] | None = None
    for match in re.finditer(r"\{", reply):
        try:
            value, _ = decoder.raw_decode(reply, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            if "score" in value:
                return value
            first = first or value
    return first


def parse_score(reply: str) -> float:
    if not _JSON_OBJECT.search(reply):
        raise JudgeError("reply contains no JSON object")
    data = _verdict_object(reply)
    if data is None or "score" not in data:
        raise JudgeError("reply is not JSON with a 'score'")
    score = data["score"]
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise JudgeError("score is not a number")
    if not 0.0 <= score <= 1.0:
        raise JudgeError(f"score {score} is outside [0, 1]")
    return float(score)


class Judge:
    def __init__(
        self,
        client: JudgeClient,
        model: str,
        *,
        cache: JudgeCache | None = None,
        retries: int = 1,
    ) -> None:
        self.client, self.model, self.cache, self.retries = (
            client,
            model,
            cache,
            retries,
        )

    def _score(self, prompt: str) -> float:
        cached = self.cache.get(self.model, prompt) if self.cache else None
        if cached is not None:
            return parse_score(cached)
        last: JudgeError | None = None
        for _ in range(self.retries + 1):
            reply = self.client.complete(prompt)
            try:
                score = parse_score(reply)
            except JudgeError as exc:
                last = exc
                continue
            if self.cache:
                self.cache.put(self.model, prompt, reply)
            return score
        raise JudgeError(f"no valid score after {self.retries + 1} tries: {last}")

    def metrics(
        self, query: str, answer: str, contexts: Sequence[str] | None
    ) -> dict[str, float]:
        scores = {
            "judge_relevance": self._score(
                RELEVANCE_PROMPT.format(query=query, answer=answer)
            )
        }
        if contexts:
            passages = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
            scores["judge_faithfulness"] = self._score(
                FAITHFULNESS_PROMPT.format(contexts=passages, answer=answer)
            )
        return scores


def judge_from_env(
    model: str, *, base_url: str | None = None, cache_path: str | Path | None = None
) -> Judge:
    """Build a judge for the CLI; the API key comes from the environment."""
    api_key_env = "RAG_REGRESS_JUDGE_API_KEY"
    # A key copied from a file or secret store often ends in a newline, which is
    # an illegal header value; strip it instead of failing every question.
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        api_key_env = "OPENAI_API_KEY"
        api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        raise JudgeError("set RAG_REGRESS_JUDGE_API_KEY or OPENAI_API_KEY")
    if any(char.isspace() or not char.isprintable() for char in api_key):
        raise JudgeError(f"{api_key_env} contains whitespace or control characters")
    client = OpenAICompatibleClient(
        model,
        api_key=api_key,
        base_url=base_url
        or os.environ.get("RAG_REGRESS_JUDGE_BASE_URL", "https://api.openai.com/v1"),
    )
    cache = JudgeCache(cache_path) if cache_path else None
    return Judge(client, model, cache=cache)
