#!/usr/bin/env python3
"""Zero-call evidence reach on LongMemEval-S: does ALL the evidence for a question reach the
recalled context, or only some of it? No reader, no judge, no model calls in recall.

    evidence_reach.py [--limit N] [--variants base,fact_lines=0] [--diag] [--cuda]

Embeds with bge-small-en (GPU via --cuda, fp16; otherwise the packaged ONNX on CPU).
Prints one JSON line per variant: all/any evidence, by question type, recall p50/p95 ms,
mean rendered bytes. ``--diag`` also explains each miss of the base variant: never ranked,
ranked but past top_spans, or ranked and cut by the byte budget.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import longmemeval as L  # noqa: E402
from neocore.recall import query_terms  # noqa: E402

MODEL = Path(os.environ.get("NEOCORE_BGE_HF", ""))


class CudaBge:
    """bge-small-en-v1.5 on the GPU (fp16); refuses to fall back to the CPU."""

    model_id = "bge-small-en-cuda"

    def __init__(self, folder: Path) -> None:
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModel

        assert torch.cuda.is_available(), "no CUDA: refusing a CPU fallback"
        self.torch = torch
        self.model = AutoModel.from_pretrained(str(folder), torch_dtype=torch.float16).cuda().eval()
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_length=512)
        self.tok.enable_padding()

    def __call__(self, texts: Any) -> list[list[float]]:
        torch = self.torch
        texts = [str(t) for t in texts]
        out: list[Any] = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        with torch.inference_mode():
            for s in range(0, len(order), 64):
                chunk = order[s:s + 64]
                enc = self.tok.encode_batch([texts[i] for i in chunk])
                ids = torch.tensor([e.ids for e in enc], device="cuda")
                mask = torch.tensor([e.attention_mask for e in enc], device="cuda")
                h = self.model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
                v = torch.nn.functional.normalize(h[:, 0], dim=1).cpu().numpy()
                for i, vec in zip(chunk, v, strict=True):
                    out[i] = vec.tolist()
        return out


def evidence_ids(memory: Any, item: dict[str, Any]) -> list[str]:
    """Evidence rows holding each has_answer message (matched on its opening words)."""
    rows = memory.store.rows("SELECT evidence_id,content FROM evidence")
    want = [" ".join(str(t["content"]).split())[:80]
            for s in item["haystack_sessions"] for t in s if t.get("has_answer")]
    found = []
    for w in want:
        ids = [str(r["evidence_id"]) for r in rows if " ".join(str(r["content"]).split()).startswith(w)]
        found.append(ids[0] if ids else "")
    return found


def reached(item: dict[str, Any], rendered: str) -> list[bool]:
    ctx = " ".join(rendered.split())
    return [" ".join(str(t["content"]).split())[:80] in ctx
            for s in item["haystack_sessions"] for t in s if t.get("has_answer")]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--variants", default="base")
    parser.add_argument("--diag", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    embedder: Any = CudaBge(MODEL) if args.cuda else L.Embedder() if hasattr(L, "Embedder") else None
    variants = args.variants.split(",")
    items = [i for i in L.items(args.limit) if not i["question_id"].endswith("_abs")]
    stats: dict[str, dict[str, Any]] = {v: {"all": 0, "any": 0, "turns": 0, "words": [],
                                             "ms": [], "bytes": [], "per": {}} for v in variants}
    diag: dict[str, int] = {}
    rows_out = []
    t0 = time.time()
    for item in items:
        memory = L.build(item, embedder)
        row: dict[str, Any] = {"qid": item["question_id"], "type": item["question_type"]}
        gold = [e for e in evidence_ids(memory, item) if e]
        answer = set(query_terms(str(item["answer"])))
        memory.recall(item["question"], **L.RECALL)  # warm-up, untimed: no variant pays the cold start
        for v in variants:
            options = dict(L.RECALL)
            for token in v.split("+"):  # "base", or recall options such as fact_lines=0+top_spans=100
                if "=" in token:
                    key, value = token.split("=")
                    options[key] = float(value) if "." in value else int(value)
            start = time.perf_counter()
            res = memory.recall(item["question"], **options)
            stats[v]["ms"].append((time.perf_counter() - start) * 1000)
            stats[v]["bytes"].append(len(res.rendered.encode()))
            hits = reached(item, res.rendered)
            full, some = bool(hits) and all(hits), any(hits)
            s = stats[v]
            s["all"] += full
            s["any"] += some
            sent = {sp.evidence_id for sp in res.spans}
            s["turns"] += bool(gold) and all(e in sent for e in gold)
            if answer:
                ctx_terms = set(query_terms(res.rendered))
                s["words"].append(len(answer & ctx_terms) / len(answer))
            per = s["per"].setdefault(item["question_type"], [0, 0])
            per[0] += full
            per[1] += 1
            row[v] = [int(h) for h in hits]
        if args.diag:
            base = memory.recall(item["question"], **L.RECALL)
            hits = reached(item, base.rendered)
            sent = {s.evidence_id for s in base.spans}
            if not all(hits):
                ids = evidence_ids(memory, item)
                engine = memory.engine
                permitted = engine._permitted_evidence({"internal"}, set())
                deep = engine._rank_spans(item["question"], permitted, 400,
                                          engine._query_vector(item["question"]))
                order: list[str] = []
                for h in deep:
                    if str(h["evidence_id"]) not in order:
                        order.append(str(h["evidence_id"]))
                top = {str(h["evidence_id"]) for h in deep[:L.RECALL["top_spans"]]}
                for ok, eid in zip(hits, ids, strict=True):
                    if ok:
                        continue
                    if not eid:
                        why = "unmatched"
                    elif eid in sent:
                        why = "partial-turn"
                    elif eid in top:
                        why = "budget"
                    elif eid in order:
                        rank = order.index(eid)
                        why = "rank<100" if rank < 100 else "rank>=100"
                    else:
                        why = "never"
                    diag[why] = diag.get(why, 0) + 1
                row["miss"] = diag
        rows_out.append(row)
    for v in variants:
        s = stats[v]
        n = len(items)
        ms = sorted(s["ms"])
        print(json.dumps({
            "variant": v, "n": n, "all_evidence": round(s["all"] / n, 3),
            "any_evidence": round(s["any"] / n, 3), "all_turns": round(s["turns"] / n, 3),
            "answer_words": round(statistics.mean(s["words"]), 3) if s["words"] else None,
            "by_type": {k: f"{a}/{b}" for k, (a, b) in sorted(s["per"].items())},
            "p50_ms": round(statistics.median(ms), 1), "p95_ms": round(ms[int(0.95 * (n - 1))], 1),
            "mean_bytes": round(statistics.mean(s["bytes"])), "secs": round(time.time() - t0)}),
            flush=True)
    if args.diag:
        print(json.dumps({"base_misses": diag}), flush=True)
    if args.out:
        args.out.write_text("\n".join(json.dumps(r) for r in rows_out), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
