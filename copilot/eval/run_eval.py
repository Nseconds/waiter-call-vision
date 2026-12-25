"""Live evaluation of the Service Copilot (needs GEMINI_API_KEY).

  python -m eval.run_eval            # from the copilot/ folder

Scores: route accuracy, fact recall (expected facts found in the answer), refusal on out-of-scope
questions, and average tokens, cost and latency per question. Writes eval/results.json.
"""
import json
import statistics
import time
from pathlib import Path

from app.main import Copilot

HERE = Path(__file__).parent


def main():
    cop = Copilot()
    rows = [json.loads(l) for l in (HERE / "questions.jsonl").read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        res = cop.ask(r["q"])
        ans = res["answer"].lower()
        hits = [f for f in r["facts"] if f.lower() in ans]
        out.append({**r, "got_route": res["route"], "answer": res["answer"], "facts_found": hits,
                    "tokens": res["tokens"]["total"], "cost_usd": res["cost_usd"], "latency_ms": res["latency_ms"]})
        time.sleep(1)   # free-tier rate limits
    with_facts = [o for o in out if o["facts"]]
    summary = {
        "questions": len(out),
        "route_accuracy": round(sum(o["route"] == o["got_route"] for o in out) / len(out), 3),
        "fact_recall": round(sum(len(o["facts_found"]) for o in with_facts) / sum(len(o["facts"]) for o in with_facts), 3),
        "out_of_scope_refused": sum(o["got_route"] == "other" for o in out if o["route"] == "other"),
        "avg_tokens": round(statistics.mean(o["tokens"] for o in out)),
        "avg_cost_usd": round(statistics.mean(o["cost_usd"] for o in out), 6),
        "avg_latency_ms": round(statistics.mean(o["latency_ms"] for o in out)),
    }
    (HERE / "results.json").write_text(json.dumps({"summary": summary, "rows": out}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
