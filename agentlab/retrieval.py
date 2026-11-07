"""
retrieval.py — بحث TF-IDF + cosine من غير أي مكتبة (أساس الـ RAG).

في الـ production غالبا هتستخدم embeddings + vector DB (pgvector / Qdrant ...) أو hybrid (BM25 + vectors).
هنا TF-IDF علشان يفضل المشروع zero-dependency وتفهم الفكرة: chunk → index → score → top-k.
الواجهة (add_document / search) هي نفسها اللي تتبدل بـ vector DB من غير ما الـ agent يتغيّر.
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass

_TOK = re.compile(r"\w+", re.UNICODE)
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "for", "on", "with", "it", "be", "as", "at",
         "by", "this", "that", "what", "how", "do", "does", "can", "i", "my", "you", "your"}


def tokenize(text: str) -> list[str]:
    return [t for t in (w.lower() for w in _TOK.findall(text)) if t not in _STOP and len(t) > 1]


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    idx: int
    text: str

    @property
    def ref(self) -> str:
        return f"doc:{self.doc_id}#{self.idx}"


class TfidfIndex:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._vecs: list[dict[str, float]] = []
        self._idf: dict[str, float] = {}
        self._dirty = False

    def add_document(self, doc_id: str, text: str, chunk_chars: int = 500) -> int:
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        buf, n = "", 0
        for p in paras + [""]:
            if p and len(buf) + len(p) < chunk_chars:
                buf = f"{buf}\n{p}".strip()
                continue
            if buf:
                self.chunks.append(Chunk(doc_id, n, buf))
                n += 1
            buf = p
        self._dirty = True
        return n

    @classmethod
    def from_dir(cls, path: str) -> "TfidfIndex":
        idx = cls()
        if os.path.isdir(path):
            for fn in sorted(os.listdir(path)):
                if fn.endswith((".md", ".txt")):
                    with open(os.path.join(path, fn), encoding="utf-8") as f:
                        idx.add_document(os.path.splitext(fn)[0], f.read())
        return idx

    def _build(self) -> None:
        docs = [Counter(tokenize(c.text)) for c in self.chunks]
        df: Counter = Counter(t for d in docs for t in d)
        n = max(1, len(docs))
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1 for t, c in df.items()}
        self._vecs = []
        for d in docs:
            v = {t: (1 + math.log(c)) * self._idf[t] for t, c in d.items()}
            norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            self._vecs.append({t: x / norm for t, x in v.items()})
        self._dirty = False

    def search(self, query: str, k: int = 3, min_score: float = 0.05) -> list[tuple[Chunk, float]]:
        if self._dirty or not self._vecs:
            self._build()
        q = Counter(t for t in tokenize(query) if t in self._idf)
        if not q:
            return []
        qv = {t: (1 + math.log(c)) * self._idf[t] for t, c in q.items()}
        qn = math.sqrt(sum(x * x for x in qv.values())) or 1.0
        scored = [(c, sum(qv[t] * v.get(t, 0.0) for t in qv) / qn) for c, v in zip(self.chunks, self._vecs)]
        scored = [s for s in scored if s[1] >= min_score]
        return sorted(scored, key=lambda s: -s[1])[:k]
