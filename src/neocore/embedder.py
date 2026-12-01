"""Local sentence embedder for Governed Recall: bge-small ONNX on the host CPU.

No text leaves the host and no model is downloaded at runtime: the host points ``model_dir`` at an
already-present ONNX export (``model_optimized.onnx`` or ``model.onnx`` plus ``tokenizer.json``).
``onnxruntime``, ``tokenizers`` and ``numpy`` are optional dependencies; they are imported only
when an embedder is constructed.

Pooling matches the reference recipe of the model (CLS token for bge, mean for e5,
L2-normalised), so vectors are interchangeable with ones computed offline by other runtimes for
the same export. A ``neocore-embedder.json`` beside the model names that recipe:
``{"pooling": "mean", "query_prefix": "query: ", "passage_prefix": "passage: ",
"same_topic": 0.92}``; without it the bge recipe applies (CLS, no prefixes, same topic at 0.80).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_MODEL_FILES = ("model_optimized.onnx", "model.onnx")
RECIPE = "neocore-embedder.json"
SAME_TOPIC = 0.80  # bge-small


class LocalEmbedder:
    def __init__(
        self, model_dir: str | Path, *, threads: int = 2, max_length: int = 512, batch: int = 32
    ) -> None:
        import numpy as np
        import onnxruntime  # type: ignore[import-not-found,unused-ignore]
        from tokenizers import Tokenizer  # type: ignore[import-not-found,unused-ignore]

        directory = Path(model_dir)
        model_path = next(
            (directory / name for name in _MODEL_FILES if (directory / name).exists()), None
        )
        if model_path is None:
            raise FileNotFoundError(f"no ONNX model in {directory}")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self._np = np
        self._session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding()
        self._batch = batch
        recipe: dict[str, Any] = {}
        if (directory / RECIPE).exists():
            recipe = dict(json.loads((directory / RECIPE).read_text(encoding="utf-8")))
        self.pooling = str(recipe.get("pooling") or "cls")
        self.query_prefix = str(recipe.get("query_prefix") or "")
        self.passage_prefix = str(recipe.get("passage_prefix") or "")
        # Cosine at which two facts are on the same topic: it depends on the model's scale.
        self.same_topic = float(recipe.get("same_topic") or SAME_TOPIC)
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]
        # Content-addressed: moving the model directory must not invalidate stored vectors.
        self.model_id = f"onnx:{model_path.name}:{digest}"
        if recipe:
            # The same weights pooled or prefixed differently give other vectors: a recipe that
            # is added, lost or edited must not let old and new vectors be compared.
            shape = json.dumps([self.pooling, self.query_prefix, self.passage_prefix])
            self.model_id += ":" + hashlib.sha256(shape.encode()).hexdigest()[:8]

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectors for stored text (memories, facts)."""
        return self._embed(texts, self.passage_prefix)

    def query(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectors for what is being looked up (some models embed the two sides differently)."""
        return self._embed(texts, self.query_prefix)

    def _embed(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        np = self._np
        out: list[Any] = [None] * len(texts)
        # Length-sorted batches keep padding (and CPU time) proportional to the real text.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), self._batch):
            chunk = order[start : start + self._batch]
            # A lone surrogate (half an emoji from a Windows console) is not valid text for the
            # tokenizer, which raises TypeError on it; replace it instead of failing the recall.
            encoded = self._tokenizer.encode_batch(
                [(prefix + str(texts[i])).encode("utf-8", "replace").decode("utf-8")
                 for i in chunk])
            feed = {
                "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
            }
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in encoded], dtype=np.int64)
            hidden = self._session.run(None, feed)[0]
            if hidden.ndim != 3:
                pooled = hidden
            elif self.pooling == "mean":
                mask = feed["attention_mask"][..., None].astype(np.float32)
                pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
            else:
                pooled = hidden[:, 0]
            pooled = pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            for index, vector in zip(chunk, pooled, strict=True):
                out[index] = vector.astype(np.float32).tolist()
        return out
