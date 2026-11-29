"""(Re)build the vector index from app/knowledge/*.md using Gemini embeddings.

    python scripts/ingest_knowledge.py            # in-memory vectors cached in data/embeddings.json
    python scripts/ingest_knowledge.py chroma     # ChromaDB (needs `pip install chromadb`)

Without GEMINI_API_KEY or chromadb the app automatically uses the built-in BM25 search instead.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.store import KnowledgeBase, load_chunks  # noqa: E402

if __name__ == "__main__":
    chunks = load_chunks()
    print(f"{len(chunks)} chunks from {len({c.source for c in chunks})} documents")
    backend = sys.argv[1] if len(sys.argv) > 1 else "vector"      # vector (default) or chroma
    kb = KnowledgeBase(backend=backend)
    if kb.backend == "bm25":
        print("Gemini embeddings unavailable (set GEMINI_API_KEY in .env; for chroma also `pip install chromadb`). "
              "BM25 keyword search will be used instead.")
        sys.exit(1)
    n = kb.build_index()
    print(f"Indexed {n} chunks with Gemini embeddings ({kb.backend} backend)")
    for q in ["inner line permit Arunachal", "snow on Sela Pass"]:
        top = kb.search(q, k=1)[0]
        print(f"  test query '{q}' -> {top['heading']} (score {top['score']})")
