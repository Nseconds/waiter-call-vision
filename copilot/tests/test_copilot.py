"""Service Copilot tests. A scripted fake LLM (LangChain's GenericFakeChatModel) plays each step,
so the graph, tools, retrieval, API and token accounting are tested with no API key."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import main  # noqa: E402
from app.graph import build_graph  # noqa: E402
from app.knowledge import HashEmbeddings, build_store, load_chunks  # noqa: E402
from app.service_data import alerts_between, longest_waits, shift_summary, table_report  # noqa: E402


def msg(text, i=120, o=15):
    return AIMessage(content=text, usage_metadata={"input_tokens": i, "output_tokens": o, "total_tokens": i + o})


def fake(*texts):
    return GenericFakeChatModel(messages=iter([msg(t) for t in texts]))


@pytest.fixture(scope="module")
def store(monkeypatch_module=None):
    s, kind = build_store(load_chunks(), HashEmbeddings())
    assert kind == "in-memory"
    return s


def test_knowledge_is_chunked_by_section():
    chunks = load_chunks()
    assert len(chunks) >= 8 and all(c.metadata["source"].endswith(".md") for c in chunks)


@pytest.mark.parametrize("q,source", [
    ("Which dishes contain nuts?", "allergens-and-menu.md"),
    ("Who is the waiter for section B?", "sections-and-roles.md"),
    ("How many minutes until the order must be taken?", "service-standards.md"),
    ("What do we do when a guest complains about waiting?", "complaints-and-escalation.md"),
])
def test_offline_retrieval_finds_the_right_document(store, q, source):
    assert source in [d.metadata["source"] for d in store.similarity_search(q, k=3)]


def test_data_tools_compute_from_the_events():
    s = json.loads(shift_summary.invoke({}))
    assert s["groups_seated"] == 12 and s["waiting_alerts"] == 6 and s["hand_raise_calls"] == 7
    top = json.loads(longest_waits.invoke({"n": 2}))
    assert len(top) == 2 and top[0]["longest_wait_min"] >= top[1]["longest_wait_min"]
    assert json.loads(table_report.invoke({"table": "99"}))["error"]
    assert json.loads(alerts_between.invoke({"start": "19:00", "end": "20:00"}))["count"] > 0


def test_data_question_calls_tools_and_counts_tokens(store):
    g = build_graph(fake('{"route": "data"}', '{"calls": [{"name": "shift_summary", "args": {}}]}', "6 waiting alerts tonight."), store)
    s = g.invoke({"question": "How many waiting alerts tonight?"})
    assert s["route"] == "data" and s["tool_results"][0]["result"]["waiting_alerts"] == 6
    assert [u["node"] for u in s["usage"]] == ["route", "plan_tools", "answer"]
    assert sum(u["input_tokens"] for u in s["usage"]) == 360


def test_knowledge_question_grades_and_rewrites_when_nothing_is_relevant(store):
    g = build_graph(fake('{"route": "knowledge"}', '{"relevant": []}', "nut allergy dishes",
                         '{"relevant": [0]}', "Cashew curry, badam milk and pistachio kulfi contain nuts [S1]."), store)
    s = g.invoke({"question": "Anything a guest with a nut problem should avoid?"})
    assert s["retries"] == 1 and s["query"] == "nut allergy dishes" and len(s["kept"]) == 1
    assert "[S1]" in s["answer"]


def test_both_route_uses_rules_and_data(store):
    g = build_graph(fake('{"route": "both"}', '{"relevant": [0, 1]}', '{"calls": [{"name": "longest_waits", "args": {"n": 1}}]}', "ok"), store)
    s = g.invoke({"question": "Did the longest wait break our order rule?"})
    assert s["kept"] and s["tool_results"][0]["tool"] == "longest_waits"


def test_out_of_scope_is_refused_without_more_llm_calls(store):
    s = build_graph(fake('{"route": "other"}'), store).invoke({"question": "Who won the cricket match?"})
    assert "service rules" in s["answer"] and len(s["usage"]) == 1


def test_bad_llm_output_is_handled(store):
    g = build_graph(fake("not json", '{"relevant": "x"}', "q", '{"relevant": []}', '{"calls": [{"name": "drop_table"}]}', "fine"), store)
    s = g.invoke({"question": "What is the order rule?"})
    assert s["route"] == "both" and s["tool_results"] == [] and s["answer"] == "fine"


def test_api_returns_answer_tokens_and_cost(store, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "USAGE_LOG", tmp_path / "usage.jsonl")
    main.COPILOT = main.Copilot(llm=fake('{"route": "data"}', '{"calls": [{"name": "longest_waits", "args": {"n": 3}}]}', "Tables 2, 8 and 7."), store=store)
    with TestClient(main.app) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/ask", json={"question": "Which tables waited longest?"}).json()
        assert r["answer"] == "Tables 2, 8 and 7." and r["tools"][0]["tool"] == "longest_waits"
        assert r["tokens"]["total"] == 3 * 135 and r["cost_usd"] > 0
        assert c.get("/usage").json()["requests"] == 1
        assert c.post("/ask", json={"question": "x"}).status_code == 422
    assert (tmp_path / "usage.jsonl").read_text().count("\n") == 1
    main.COPILOT = None
