"""Service Copilot API (FastAPI).

  POST /ask     {"question": "..."} -> answer, route, sources, tools used, tokens, cost, latency
  POST /ingest  rebuild the knowledge index from knowledge/*.md
  GET  /usage   token and cost totals since start
  GET  /health

LLM: Gemini via LangChain (GEMINI_API_KEY). Vector store: Pinecone (PINECONE_API_KEY) or in-memory.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .graph import build_graph
from .knowledge import build_store

# USD per 1M tokens, for the cost estimate only. Set PRICE_IN / PRICE_OUT to your model's current price.
PRICE_IN = float(os.getenv("PRICE_IN", "0.30"))
PRICE_OUT = float(os.getenv("PRICE_OUT", "2.50"))
USAGE_LOG = Path(os.getenv("USAGE_LOG", "usage.jsonl"))


def get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    if not os.getenv("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY (free key from aistudio.google.com).")
    return ChatGoogleGenerativeAI(model=os.getenv("MODEL", "gemini-2.5-flash"), temperature=0,
                                  google_api_key=os.environ["GEMINI_API_KEY"])


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Copilot:
    def __init__(self, llm=None, store=None):
        self.llm = llm
        self.store, self.store_kind = (store, "custom") if store is not None else build_store()
        self.graph = None
        self.totals = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}

    def _graph(self):
        if self.graph is None:
            self.llm = self.llm or get_llm()
            self.graph = build_graph(self.llm, self.store)
        return self.graph

    def ask(self, question: str) -> dict:
        t0 = time.time()
        s = self._graph().invoke({"question": question})
        usage = s.get("usage", [])
        tin, tout = sum(u["input_tokens"] for u in usage), sum(u["output_tokens"] for u in usage)
        cost = tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT
        out = {
            "answer": s.get("answer", ""),
            "route": s.get("route"),
            "sources": [f"{d['source']} / {d['section']}" for d in s.get("kept") or []],
            "tools": [{"tool": r["tool"], "args": r.get("args", {})} for r in s.get("tool_results") or []],
            "search_query": s.get("query"),
            "tokens": {"input": tin, "output": tout, "total": tin + tout, "by_step": usage},
            "cost_usd": round(cost, 6),
            "latency_ms": int((time.time() - t0) * 1000),
        }
        self.totals["requests"] += 1
        self.totals["input_tokens"] += tin
        self.totals["output_tokens"] += tout
        self.totals["cost_usd"] = round(self.totals["cost_usd"] + cost, 6)
        with USAGE_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "question": question, "route": out["route"],
                                "tokens": out["tokens"]["total"], "cost_usd": out["cost_usd"], "latency_ms": out["latency_ms"]}) + "\n")
        return out


COPILOT: Copilot | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global COPILOT
    COPILOT = COPILOT or Copilot()
    yield


app = FastAPI(title="Service Copilot", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "vector_store": COPILOT.store_kind if COPILOT else None}


@app.post("/ask")
def ask(q: Ask):
    try:
        return COPILOT.ask(q.question)
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.post("/ingest")
def ingest():
    COPILOT.store, COPILOT.store_kind = build_store()
    COPILOT.graph = None
    return {"status": "ok", "vector_store": COPILOT.store_kind}


@app.get("/usage")
def usage():
    return COPILOT.totals
