"""The Service Copilot agent, built as a LangGraph state graph.

    question
       |
     route ---- other ----------------------------> refuse
       |  \\
     data  knowledge / both
       |      |
       |   retrieve <---- rewrite (once, if nothing relevant)
       |      |              ^
       |    grade -----------+
       |      |   (both: also needs data)
     plan_tools <-------------+
       |
     answer  (cites [S1].. for rules, uses tool results for numbers)

- route:      LLM decides if the question needs shift data, the rule book, both, or is out of scope.
- retrieve:   vector search in the knowledge base (Pinecone, or in memory offline).
- grade:      LLM keeps only the chunks that actually answer the question (corrective RAG).
- rewrite:    no relevant chunk -> LLM rewrites the search query, one more try.
- plan_tools: LLM picks which LangChain tools to call and with which arguments; they run here.
- answer:     LLM writes the answer from the kept chunks and tool results only.

Every LLM call records its token usage (input/output) per node; main.py adds cost.
"""
from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .service_data import TOOLS, TOOLS_BY_NAME

ROUTES = ("data", "knowledge", "both", "other")


class State(TypedDict, total=False):
    question: str
    route: str
    query: str
    retries: int
    docs: list
    kept: list
    tool_calls: list
    tool_results: list
    answer: str
    usage: Annotated[list, operator.add]


def _json(text: str) -> Any:
    m = re.search(r"\{.*\}|\[.*\]", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def _usage(node: str, msg) -> list[dict]:
    u = getattr(msg, "usage_metadata", None) or {}
    return [{"node": node, "input_tokens": int(u.get("input_tokens", 0)), "output_tokens": int(u.get("output_tokens", 0))}]


def build_graph(llm, store, k: int = 4):
    def ask(node: str, system: str, user: str):
        msg = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return (msg.content if isinstance(msg.content, str) else str(msg.content)), _usage(node, msg)

    def route(s: State) -> State:
        text, u = ask("route", "You route questions for a restaurant's service assistant. Reply with JSON only: "
                      '{"route": "data" | "knowledge" | "both" | "other"}. '
                      "data = about tonight's shift (tables, waits, alerts, calls, waiter visits). "
                      "knowledge = about the restaurant's rules (service times, sections, allergens, complaints). "
                      "both = needs both. other = anything else.", s["question"])
        r = (_json(text) or {}).get("route")
        return {"route": r if r in ROUTES else "both", "query": s["question"], "retries": 0, "usage": u}

    def retrieve(s: State) -> State:
        docs = store.similarity_search(s["query"], k=k)
        return {"docs": [{"text": d.page_content, "source": d.metadata.get("source"), "section": d.metadata.get("section")} for d in docs]}

    def grade(s: State) -> State:
        listing = "\n\n".join(f"[{i}] {d['text']}" for i, d in enumerate(s["docs"]))
        text, u = ask("grade", 'Which passages help answer the question? Reply with JSON only: {"relevant": [indices]}.',
                      f"Question: {s['question']}\n\nPassages:\n{listing}")
        idx = (_json(text) or {}).get("relevant", [])
        kept = [s["docs"][i] for i in idx if isinstance(i, int) and 0 <= i < len(s["docs"])]
        return {"kept": kept, "usage": u}

    def rewrite(s: State) -> State:
        text, u = ask("rewrite", "Rewrite the question as a short search query for a restaurant rule book. Reply with the query only.",
                      s["question"])
        return {"query": text.strip().strip('"') or s["question"], "retries": s.get("retries", 0) + 1, "usage": u}

    def plan_tools(s: State) -> State:
        specs = "\n".join(f"- {t.name}({', '.join(f'{a}: {v.get('type', 'any')}' for a, v in t.args.items())}): {t.description}" for t in TOOLS)
        text, u = ask("plan_tools", "Choose the tools that answer the question. Reply with JSON only: "
                      '{"calls": [{"name": "...", "args": {...}}]} (at most 3 calls).\nTools:\n' + specs, s["question"])
        calls = [c for c in ((_json(text) or {}).get("calls") or []) if isinstance(c, dict) and c.get("name") in TOOLS_BY_NAME][:3]
        results = []
        for c in calls:
            try:
                results.append({"tool": c["name"], "args": c.get("args", {}), "result": json.loads(TOOLS_BY_NAME[c["name"]].invoke(c.get("args", {})))})
            except Exception as e:  # a bad argument must not crash the request
                results.append({"tool": c["name"], "args": c.get("args", {}), "error": str(e)})
        return {"tool_calls": calls, "tool_results": results, "usage": u}

    def answer(s: State) -> State:
        kept = s.get("kept") or []
        ctx = "\n\n".join(f"[S{i + 1}] {d['text']}" for i, d in enumerate(kept)) or "(no rule passages)"
        data = json.dumps(s.get("tool_results") or [], ensure_ascii=False)
        text, u = ask("answer", "You are the restaurant's service assistant for the floor manager. Answer in 1-4 short sentences, "
                      "using ONLY the rule passages and the shift data given. Cite rule passages like [S1]. "
                      "Give numbers from the shift data exactly. If the information is not there, say you don't know.",
                      f"Question: {s['question']}\n\nRule passages:\n{ctx}\n\nShift data (tool results):\n{data}")
        return {"answer": text.strip(), "usage": u}

    def refuse(s: State) -> State:
        return {"answer": "I can answer questions about this restaurant's service rules and tonight's shift (tables, waits, alerts, waiters)."}

    def after_route(s: State) -> str:
        return {"data": "plan_tools", "knowledge": "retrieve", "both": "retrieve", "other": "refuse"}[s["route"]]

    def after_grade(s: State) -> str:
        if not s.get("kept") and s.get("retries", 0) < 1:
            return "rewrite"
        return "plan_tools" if s["route"] == "both" else "answer"

    g = StateGraph(State)
    for name, fn in [("route", route), ("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
                     ("plan_tools", plan_tools), ("answer", answer), ("refuse", refuse)]:
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_conditional_edges("route", after_route, ["plan_tools", "retrieve", "refuse"])
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["rewrite", "plan_tools", "answer"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("plan_tools", "answer")
    g.add_edge("answer", END)
    g.add_edge("refuse", END)
    return g.compile()
