#!/usr/bin/env python3
"""How fast is recall? LoCoMo's 1,540 questions through the released package, no API key.

Each conversation is remembered exactly as in ``locomo.py`` (session logs plus the formed
facts in ``data/locomo10-facts.jsonl``), with the embedder ``neocore setup`` downloaded.
Then every question is recalled with the benchmark settings and timed, the embedding of
the question itself included. The first recall of each conversation builds its index and
is not counted. Every receipt is checked for model calls: there should be none.

    python evals/recall_speed.py          # a few minutes on a desktop CPU, free
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from locomo import DATA, RECALL, questions, samples, session_log, session_time, sessions  # noqa: E402

from neocore import Memory  # noqa: E402


def main() -> int:
    facts = [json.loads(line) for line in
             (DATA / "locomo10-facts.jsonl").read_text(encoding="utf-8").splitlines()]
    times: list[float] = []
    sizes: list[int] = []
    calls = 0
    for sample in samples():
        memory = Memory(":memory:")
        if memory.engine.embedder is None:
            sys.exit("No embedder found: run `neocore setup` first.")
        evidence: dict[int, str] = {}
        for number, when, turns in sessions(sample):
            evidence[number] = memory.add(
                conversation=sample["sample_id"], turn=f"s{number}",
                user=session_log(sample, number, when, turns), at=session_time(when))[0]
        for record in facts:
            if record["conv"] == sample["sample_id"] and record["session"] in evidence:
                for fact in record["facts"]:
                    memory.engine.add_fact(fact, [evidence[record["session"]]],
                                           former="gpt-4o-mini")
        memory.engine.backfill(None)
        rows = questions(sample)
        memory.recall(rows[0]["question"], **RECALL)  # builds the index; not counted
        for row in rows:
            began = time.perf_counter()
            result = memory.recall(row["question"], **RECALL)
            times.append((time.perf_counter() - began) * 1000)
            calls += result.receipt["model_calls"]
            sizes.append(len(result.rendered.encode("utf-8")))
        print(f"{sample['sample_id']}: {len(rows)} questions", file=sys.stderr)

    times.sort()

    def pct(q: float) -> float:
        return round(times[min(len(times) - 1, int(q * len(times)))], 1)

    print(json.dumps({
        "neocore": version("neocore-memory"), "machine": platform.processor() or platform.machine(),
        "questions": len(times), "recall_model_calls": calls,
        "recall_p50_ms": pct(0.50), "recall_p95_ms": pct(0.95), "recall_max_ms": round(times[-1], 1),
        "mean_context_bytes": round(statistics.mean(sizes)),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
