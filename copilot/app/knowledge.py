"""Knowledge base: the restaurant's service rules, split into chunks and stored in a vector database.

Vector store: Pinecone when PINECONE_API_KEY is set (serverless index, created if missing),
otherwise LangChain's in-memory vector store, so the service also runs offline and in tests.
Embeddings: Gemini (GEMINI_API_KEY) or, offline, a deterministic hashing embedding
(word and word-pair features, L2-normalised) that is good enough for small keyword-heavy docs.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


class HashEmbeddings(Embeddings):
    """Offline embedding: hashed unigrams + bigrams into a fixed vector."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        v = [0.0] * self.dim
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def get_embeddings() -> Embeddings:
    if os.getenv("GEMINI_API_KEY"):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        return GoogleGenerativeAIEmbeddings(model=os.getenv("EMBED_MODEL", "models/gemini-embedding-001"),
                                            google_api_key=os.environ["GEMINI_API_KEY"])
    return HashEmbeddings()


def load_chunks(folder: Path = KNOWLEDGE_DIR) -> list[Document]:
    """One chunk per '## ' section (or bullet group), keeping the document title and section as metadata."""
    docs = []
    for path in sorted(folder.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = (re.search(r"^# (.+)$", text, re.M) or [None, path.stem])[1]
        parts = re.split(r"^## ", text, flags=re.M)
        sections = [("Overview", parts[0].split("\n", 1)[1] if "\n" in parts[0] else "")] + \
                   [(p.split("\n", 1)[0].strip(), p.split("\n", 1)[1] if "\n" in p else "") for p in parts[1:]]
        for name, body in sections:
            body = body.strip()
            if body:
                docs.append(Document(page_content=f"{title} - {name}\n{body}",
                                     metadata={"source": path.name, "section": name}))
    return docs


def build_store(docs: list[Document] | None = None, embeddings: Embeddings | None = None):
    docs = docs if docs is not None else load_chunks()
    emb = embeddings or get_embeddings()
    if os.getenv("PINECONE_API_KEY"):
        from langchain_pinecone import PineconeVectorStore
        from pinecone import Pinecone, ServerlessSpec
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        name = os.getenv("PINECONE_INDEX", "service-copilot")
        if name not in pc.list_indexes().names():
            pc.create_index(name=name, dimension=len(emb.embed_query("dimension check")), metric="cosine",
                            spec=ServerlessSpec(cloud=os.getenv("PINECONE_CLOUD", "aws"), region=os.getenv("PINECONE_REGION", "us-east-1")))
        store = PineconeVectorStore(index_name=name, embedding=emb, namespace=os.getenv("PINECONE_NAMESPACE", "sop"))
        store.add_documents(docs, ids=[f"{d.metadata['source']}#{i}" for i, d in enumerate(docs)])  # same ids = re-ingest overwrites
        return store, "pinecone"
    from langchain_core.vectorstores import InMemoryVectorStore
    return InMemoryVectorStore.from_documents(docs, emb), "in-memory"
