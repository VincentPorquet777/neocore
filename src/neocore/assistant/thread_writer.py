"""Story answer hygiene and bounded concurrent execution. No autonomous model wakes."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Any

STORY_LIMIT = 6000
ATTEMPTS = 3
BACKOFF = (2.0, 4.0)
DEFAULT_WORKERS = 6
AWAY_WAIT_MINUTES = (15, 30, 60, 120, 240, 360)


def answer_failure(error: Exception, *, answered: bool = False) -> bool:
    """Only a malformed answer is charged to an input; unavailable writers are not."""
    from neocore.llm import NoJSON

    return not isinstance(error, NoJSON) and (
        isinstance(error, json.JSONDecodeError)
        or answered and isinstance(error, (ValueError, TypeError, KeyError)))


def concurrency(config: dict[str, Any]) -> int:
    value = config.get("thread_workers", DEFAULT_WORKERS)
    return max(1, min(32, value)) if isinstance(value, int) and not isinstance(value, bool) \
        else DEFAULT_WORKERS


def normalize(answer: Any) -> Any:
    """Unwrap CLI structured_output and repeatedly JSON-encoded story objects for any writer."""
    about = ""
    wrapped = False
    for _ in range(64):  # malformed/cyclic wrappers fail closed rather than spinning
        if isinstance(answer, str):
            answer = json.loads(answer)
            wrapped = True
            continue
        if not isinstance(answer, dict):
            return answer
        if "structured_output" in answer:
            answer = answer["structured_output"]
            wrapped = True
            continue
        about = answer.get("about") or about
        story = answer.get("story")
        if isinstance(story, str):
            try:
                inner = json.loads(story)
            except ValueError:
                inner = None
            if isinstance(inner, dict) and ("story" in inner or "structured_output" in inner):
                answer = inner
                wrapped = True
                continue
        return {**answer, "about": about} if wrapped and "about" not in answer else answer
    raise ValueError("StoryNesting")


def sentence_clip(text: str, limit: int = STORY_LIMIT) -> str:
    """Never invent a sentence boundary at the character limit. Empty means none fits."""
    text = text.strip()
    if len(text) <= limit:
        return text
    ends = [m.end() for m in re.finditer(r'(?:[.!?]["\u2019\u201d\')\]]*(?=\s|$)|[。！？])', text)
            if m.end() <= limit]
    return text[:ends[-1]].rstrip() if ends else ""


def transient(error: Exception) -> bool:
    import http.client
    import subprocess
    import urllib.error

    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status in (408, 429, 500, 502, 503, 504, 529):
        return True
    if isinstance(error, (TimeoutError, ConnectionError, subprocess.TimeoutExpired,
                          http.client.HTTPException)):
        return True
    if isinstance(error, urllib.error.URLError) and isinstance(error.reason, Exception):
        return transient(error.reason)
    # CLI errors carry the provider's rate-limit/overload result in stderr, not an HTTP code.
    detail = " ".join(str(getattr(error, k, "") or "") for k in ("stderr", "stdout"))
    detail += " " + type(error).__name__ + " " + str(error)
    return bool(re.search(r"rate.?limit|too many requests|overload|temporar|try again|"
                          r"timed out|timeout|service unavailable|connection.?error|"
                          r"connection (?:reset|refused)|ECONNRESET|ECONNREFUSED|"
                          r"\b(?:408|429|500|502|503|504|529)\b", detail, re.I))


def retry_delay(error: Exception, attempt: int) -> float:
    """Respect numeric provider Retry-After guidance, bounded to a minute per retry."""
    base = BACKOFF[min(attempt, len(BACKOFF) - 1)]
    value = getattr(error, "retry_after", None)
    headers = getattr(error, "headers", None)
    if value is None and headers is not None:
        value = headers.get("Retry-After")
    if value is None:
        found = re.search(r"retry (?:after|in)\s+(\d+(?:\.\d+)?)\s*(?:s\b|seconds?)",
                          str(getattr(error, "stderr", "")) + " " + str(error), re.I)
        value = found[1] if found else None
    try:
        return max(base, min(60.0, float(value)))
    except (TypeError, ValueError):
        return base


def parallel(jobs: Iterable[Any], worker: Callable[[Any], Any],
             accept: Callable[[Any, Any], None], workers: int, cancel: Any) -> None:
    """Only the coordinator accepts/checkpoints results. Drain successes before interrupting.

    Keep at most ``workers`` jobs submitted: interruption cannot leave an unbounded queue.
    The scope lock remains held until every running call has settled.
    """
    queue = iter(jobs)
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="neocore-story")
    pending: dict[Any, Any] = {}
    interruption: BaseException | None = None

    def submit() -> None:
        while not cancel.is_set() and len(pending) < workers:
            try:
                job = next(queue)
            except StopIteration:
                break
            pending[executor.submit(worker, job)] = job

    def collect(future: Any) -> None:
        nonlocal interruption
        job = pending.pop(future)
        if future.cancelled():
            return
        try:
            result = future.result()
        except BaseException as error:
            interruption = interruption or error
            cancel.set()
        else:
            accept(job, result)

    try:
        submit()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                collect(future)
            submit()
    except BaseException as error:
        interruption = interruption or error
        cancel.set()
    finally:
        if cancel.is_set():
            for future in pending:
                future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)
        for future in list(pending):
            collect(future)
    if interruption is not None:
        raise interruption
