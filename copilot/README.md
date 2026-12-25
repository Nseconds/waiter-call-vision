# Service Copilot

An AI assistant for the restaurant's floor manager, on top of Waiter Call Vision. Ask it in plain English about **tonight's service** or **the restaurant's rules**, and it answers with numbers from the CCTV events and citations from the rule book:

> **Q:** Did any table wait longer than our 10-minute escalation limit tonight?
> **A:** Yes. Tables 2 and 8 waited 11.6 minutes, over the 10-minute limit after which the floor manager must be told [S1].

Built with **LangGraph** (agent graph), **LangChain** (models, tools, documents), **Pinecone** (vector database), **Gemini** (LLM and embeddings), **FastAPI** (API) and **Docker**. Every answer reports its **token usage per step and its cost**.

## How the agent works

```mermaid
flowchart TD
    q([question]) --> route{route}
    route -- data --> plan[plan_tools: LLM picks tools + arguments]
    route -- knowledge / both --> ret[retrieve: vector search, Pinecone]
    route -- other --> refuse([refuse politely])
    ret --> grade{grade: LLM keeps relevant chunks}
    grade -- nothing relevant, first try --> rew[rewrite the search query] --> ret
    grade -- knowledge --> ans
    grade -- both --> plan
    plan --> ans[answer: cites rules S1.., numbers from tools]
    ans --> e([answer + sources + tokens + cost])
```

| Step | What it does |
|---|---|
| **route** | The LLM decides if the question needs shift data, the rule book, both, or is out of scope (no more calls for out-of-scope questions). |
| **retrieve** | Similarity search over the rule book, split into one chunk per section. |
| **grade** | The LLM keeps only the chunks that answer the question (corrective RAG). |
| **rewrite** | If nothing was relevant, the LLM rewrites the question as a search query and retrieves again, once. |
| **plan_tools** | The LLM chooses up to 3 **LangChain tools** and their arguments: `shift_summary`, `table_report(table)`, `longest_waits(n)`, `alerts_between(start, end)`. They compute the numbers with pandas from the CCTV app's `events.jsonl`, so the LLM never invents a number. |
| **answer** | The LLM answers from the kept chunks and tool results only, citing `[S1]`. |

Bad LLM output (no JSON, unknown tools, wrong arguments) is handled at each step instead of crashing the request.

## API

| Endpoint | |
|---|---|
| `POST /ask` | `{"question": "..."}` → `answer`, `route`, `sources`, `tools`, `search_query`, `tokens` (input, output, total, per step), `cost_usd`, `latency_ms` |
| `POST /ingest` | rebuild the vector index from `knowledge/*.md` |
| `GET /usage` | requests, tokens and cost since start (every request is also logged to `usage.jsonl`) |
| `GET /health` | status and which vector store is in use |

Interactive docs at `http://localhost:8000/docs`.

## Run it

```bash
cd copilot
cp .env.example .env          # add GEMINI_API_KEY (free key from aistudio.google.com); PINECONE_API_KEY optional
docker compose up --build     # or: pip install -r requirements.txt && uvicorn app.main:app
curl -X POST localhost:8000/ask -H "content-type: application/json" -d '{"question": "Which tables waited longest tonight?"}'
```

- **Vector store:** with `PINECONE_API_KEY` set, it creates a serverless Pinecone index (`service-copilot`, cosine, the embedding's dimension) and upserts the chunks with stable ids, so re-ingesting overwrites instead of duplicating. Without it, a LangChain in-memory store is used.
- **Embeddings:** Gemini (`models/gemini-embedding-001`) with a key; offline, a small hashing embedding so the tests run with no network.
- **Data:** `sample_data/shift_events.jsonl` is a simulated 3-hour dinner shift (8 tables) produced by running the real Waiter Call Vision rules (`make_sample_shift.py`). Point `EVENTS_FILE` at the CCTV app's `output/events.jsonl` for live data.
- **Rule book:** `knowledge/` holds sample service rules for a fictional restaurant; replace them with the real restaurant's.

## Tests and evaluation

- `pytest copilot/tests`: 12 tests with a scripted fake LLM (no key needed): retrieval finds the right document, the data tools' numbers, each route, the grade → rewrite → retrieve loop, refusal, bad LLM output, and the API with token and cost accounting.
- GitHub Actions (`.github/workflows/ci.yml`) runs all tests and builds and starts the Docker image on every push.
- `python -m eval.run_eval` runs 15 questions (data, rules, both, out of scope) against the live model and reports route accuracy, fact recall, refusals, and average tokens, cost and latency. **Not run yet**: it needs a Gemini key.

## Honest status

- The LangGraph logic, tools, API and tests are complete and passing offline.
- The live Gemini path and the Pinecone path are written to the libraries' documented APIs but have **not been run against the real services yet** (no keys in the build environment).
- Cost figures are estimates from `PRICE_IN` / `PRICE_OUT`; set them to your model's current price.
