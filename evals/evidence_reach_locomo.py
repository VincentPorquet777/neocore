#!/usr/bin/env python3
"""Zero-call evidence reach on LoCoMo (1,540 questions, categories 1-4): does every evidence line
the dataset names reach the recalled context? No reader, no judge, no model calls in recall.

    evidence_reach_locomo.py [--variants base,fact_lines=0,...] [--cuda]

Variant syntax matches ``evidence_reach.py`` (``fact_lines=0+top_spans=48``).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import locomo as C  # noqa: E402
from evidence_reach import MODEL, CudaBge  # noqa: E402

from neocore.recall import query_terms  # noqa: E402

CATEGORY = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}


def options_for(variant: str) -> dict[str, Any]:
    options = dict(C.RECALL)
    for token in variant.split("+"):  # "base", or recall options such as fact_lines=0+top_spans=48
        if "=" in token:
            key, value = token.split("=")
            options[key] = float(value) if "." in value else int(value)
    return options


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default="base")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    embedder = CudaBge(MODEL) if args.cuda else None
    variants = args.variants.split(",")
    stats = {v: {"all": 0, "any": 0, "n": 0, "words": [], "ms": [], "bytes": [], "per": {}}
             for v in variants}
    t0 = time.time()
    for sample in C.samples():
        lines = {t["dia_id"]: " ".join(f"{t['speaker']}: {t['text']}".split())[:80]
                 for _, _, turns in C.sessions(sample) for t in turns}
        memory = C.build(sample, embedder, facts=True)
        for qa in (q for q in sample["qa"] if q["category"] != 5):
            gold = [lines[e] for e in qa.get("evidence", []) if e in lines]
            if not gold:
                continue
            answer = set(query_terms(str(qa["answer"])))
            memory.recall(qa["question"], **C.RECALL)  # warm-up, untimed: no variant pays the cold start
            for v in variants:
                began = time.perf_counter()
                res = memory.recall(qa["question"], **options_for(v))
                s = stats[v]
                s["ms"].append((time.perf_counter() - began) * 1000)
                s["bytes"].append(len(res.rendered.encode()))
                ctx = " ".join(res.rendered.split())
                hits = [g in ctx for g in gold]
                full, some = all(hits), any(hits)
                s["n"] += 1
                s["all"] += full
                s["any"] += some
                if answer:
                    s["words"].append(len(answer & set(query_terms(res.rendered))) / len(answer))
                per = s["per"].setdefault(CATEGORY[qa["category"]], [0, 0])
                per[0] += full
                per[1] += 1
    for v in variants:
        s = stats[v]
        ms = sorted(s["ms"])
        print(json.dumps({
            "variant": v, "n": s["n"], "all_evidence": round(s["all"] / s["n"], 3),
            "any_evidence": round(s["any"] / s["n"], 3),
            "answer_words": round(statistics.mean(s["words"]), 3),
            "by_category": {k: f"{a}/{b}" for k, (a, b) in sorted(s["per"].items())},
            "p50_ms": round(statistics.median(ms), 1), "p95_ms": round(ms[int(0.95 * (len(ms) - 1))], 1),
            "mean_bytes": round(statistics.mean(s["bytes"])), "secs": round(time.time() - t0)}),
            flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
