"""RAG over the logistics knowledge base (app/knowledge/*.md).

Backends:
- vector: Gemini embeddings + in-memory cosine search (embeddings cached in data/embeddings.json)
- chroma: ChromaDB persistent vector store with Gemini embeddings (optional, `pip install chromadb`)
- bm25:   built-in keyword search (no dependencies, works offline)
"auto" = vector when a Gemini key is configured, else bm25. Any failure falls back to bm25.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from app.config import BASE_DIR, KNOWLEDGE_DIR, get_settings
from app.telemetry import aspan, record_event

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set("the a an of to and or for in on at by with from is are be as it this that these those use should "
            "can not no into than then over under about which when where".split())


def stem(t: str) -> str:
    """Very light stemmer so 'drivers'/'driver', 'landslides'/'landslide', 'transporting'/'transport' match."""
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def expand_query(query: str) -> tuple[str, list[str]]:
    """Add the state of every known place in the query (e.g. Tawang -> Arunachal Pradesh) so that
    rules written per state are retrieved. Returns (expanded query, lowercase place/state names)."""
    from app.tools.network import find_places_in_text, resolve_place

    extra, names = [], []
    for p in find_places_in_text(query):
        loc = resolve_place(p)
        names.append(p.lower())
        if loc and loc.state:
            extra.append(loc.state)
            names.append(loc.state.lower())
    return (query + " " + " ".join(extra)).strip(), names


@dataclass
class Chunk:
    id: str
    source: str
    heading: str
    text: str


@lru_cache
def load_chunks() -> tuple[Chunk, ...]:
    chunks: list[Chunk] = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        title = content.splitlines()[0].lstrip("# ").strip() if content else path.stem
        parts = re.split(r"^## ", content, flags=re.M)
        for i, part in enumerate(parts[1:]):
            heading, _, body = part.partition("\n")
            chunks.append(Chunk(id=f"{path.stem}#{i}", source=path.name, heading=f"{title} > {heading.strip()}",
                                text=body.strip()))
    return tuple(chunks)


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.toks = [tokenize(d) for d in docs]
        self.avgdl = sum(map(len, self.toks)) / max(1, len(self.toks))
        df = Counter(t for doc in self.toks for t in set(doc))
        n = len(self.toks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(doc) for doc in self.toks]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, doc in zip(self.tf, self.toks):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl))
            out.append(s)
        return out


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class KnowledgeBase:
    MIN_LEXICAL_SUPPORT = 3.0   # minimum BM25 score for a question to count as "covered by the knowledge base"

    def __init__(self, backend: Optional[str] = None):
        self.chunks = list(load_chunks())
        self.bm25 = BM25([f"{c.heading} {c.text}" for c in self.chunks])
        self.vocab = {t for doc in self.bm25.toks for t in doc}
        self.requested = (backend or get_settings().rag_backend).lower()
        self._collection = None
        self._vectors: Optional[list[list[float]]] = None
        self.backend = "bm25"
        if self.requested == "chroma":
            self._try_init_chroma()
        elif self.requested in ("auto", "vector"):
            self._try_init_vector()

    # ---- in-memory vectors (Gemini embeddings) ------------------------------
    def _content_hash(self) -> str:
        h = hashlib.sha256()
        for c in self.chunks:
            h.update((c.id + c.heading + c.text).encode())
        return h.hexdigest()[:16]

    def _try_init_vector(self) -> None:
        from app.llm import get_llm

        llm = get_llm()
        if llm is None:
            return
        cache = BASE_DIR / "data" / "embeddings.json"
        key = f"{llm.embed_model}:{self._content_hash()}"
        try:
            if cache.exists():
                data = json.loads(cache.read_text())
                if data.get("key") == key and len(data.get("vectors", [])) == len(self.chunks):
                    self._vectors = data["vectors"]
            if self._vectors is None:
                self._vectors = llm.embed([f"{c.heading}\n{c.text}" for c in self.chunks], "RETRIEVAL_DOCUMENT")
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps({"key": key, "vectors": self._vectors}))
            self.backend = "vector"
        except Exception as e:
            record_event("rag_fallback", "vector_init", error=str(e)[:150])
            self._vectors = None

    def _vector_search(self, query: str, k: int) -> list[dict]:
        from app.llm import get_llm

        q = get_llm().embed([expand_query(query)[0]], task_type="RETRIEVAL_QUERY")[0]  # type: ignore[union-attr]
        sims = [_cos(q, v) for v in self._vectors]  # type: ignore[union-attr]
        order = sorted(range(len(sims)), key=lambda i: -sims[i])[:k]
        return [self._hit(i, sims[i]) for i in order]

    # ---- chroma (optional) ---------------------------------------------------
    def _try_init_chroma(self) -> None:
        from app.llm import get_llm

        llm = get_llm()
        if llm is None:
            return
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(BASE_DIR / "data" / "chroma"))
            self._collection = client.get_or_create_collection("ne_logistics", metadata={"hnsw:space": "cosine"},
                                                               embedding_function=None)
            if self._collection.count() != len(self.chunks):
                self.build_index()
            self.backend = "chroma"
        except Exception as e:
            record_event("rag_fallback", "chroma_init", error=str(e)[:150])
            self._collection = None

    def build_index(self) -> int:
        from app.llm import get_llm

        llm = get_llm()
        if llm is None:
            raise RuntimeError("needs GEMINI_API_KEY")
        texts = [f"{c.heading}\n{c.text}" for c in self.chunks]
        if self._collection is None:            # vector backend: (re)compute the cache
            self._vectors = None
            cache = BASE_DIR / "data" / "embeddings.json"
            if cache.exists():
                cache.unlink()
            self._try_init_vector()
            return len(texts) if self._vectors else 0
        embs = llm.embed(texts, task_type="RETRIEVAL_DOCUMENT")
        existing = self._collection.get()["ids"]
        if existing:
            self._collection.delete(ids=existing)
        self._collection.add(ids=[c.id for c in self.chunks], embeddings=embs, documents=texts,
                             metadatas=[{"source": c.source, "heading": c.heading} for c in self.chunks])
        return len(texts)

    def _chroma_search(self, query: str, k: int) -> list[dict]:
        from app.llm import get_llm

        q = get_llm().embed([query], task_type="RETRIEVAL_QUERY")[0]  # type: ignore[union-attr]
        res = self._collection.query(query_embeddings=[q], n_results=k)
        idx = {c.id: i for i, c in enumerate(self.chunks)}
        return [self._hit(idx[cid], 1 - float(dist)) for cid, dist in zip(res["ids"][0], res["distances"][0])]

    # ---- search ------------------------------------------------------------
    def _hit(self, i: int, score: float) -> dict:
        c = self.chunks[i]
        return {"id": c.id, "source": c.source, "heading": c.heading, "text": c.text, "score": round(score, 3)}

    def _bm25_search(self, query: str, k: int) -> list[dict]:
        expanded, names = expand_query(query)
        sc = self.bm25.scores(expanded)
        for i, c in enumerate(self.chunks):          # boost passages that name the place / state asked about
            body = (c.heading + " " + c.text).lower()
            sc[i] += sum(2.5 for n in names if n in body) if sc[i] > 0 else 0
        order = sorted(range(len(sc)), key=lambda i: -sc[i])[:k]
        return [self._hit(i, sc[i]) for i in order if sc[i] > 0]

    def lexical_support(self, query: str) -> float:
        """Best BM25 score: how strongly the knowledge base's own words support the query."""
        sc = self.bm25.scores(query)
        return max(sc) if sc else 0.0

    def search(self, query: str, k: int = 4) -> list[dict]:
        try:
            if self.backend == "vector" and self._vectors:
                return self._vector_search(query, k)
            if self.backend == "chroma" and self._collection is not None:
                return self._chroma_search(query, k)
        except Exception as e:
            record_event("rag_fallback", f"{self.backend}_query", error=str(e)[:150])
        return self._bm25_search(query, k)

    async def asearch(self, query: str, k: int = 4) -> list[dict]:
        async with aspan("tool", "rag_search", backend=self.backend, query=query[:80]) as sp:
            res = self.search(query, k)
            sp.set(hits=len(res))
            return res


_kb: Optional[KnowledgeBase] = None


def get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb
