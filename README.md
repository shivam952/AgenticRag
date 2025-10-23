# Agentic RAG — Local, Fast, and Evidence-Grounded

An **agentic Retrieval-Augmented Generation** system that runs **fully local** on a 16-GB Mac (M1+).
It combines **LangGraph** (agent loop), **LangChain** (LLM I/O), **LlamaIndex** (index + retrieval + rerank), and **Ollama** (local models), wrapped in a **FastAPI** service.

> ✅ Reads your docs → plans whether to retrieve → gathers & reranks evidence → writes a cited answer → self-checks → retries (bounded)
> ✅ Falls back to **chat** when retrieval isn’t needed (no loops, no fake citations)
> ✅ Session-aware memory for natural, multi-turn conversations

---

## ✨ Highlights

* **Agentic planning**: LLM **intent gate** decides **DOCS** vs **CHAT** vs **SUMMARY**.
* **Precise retrieval**: dense search + **BGE cross-encoder reranker**.
* **Cited answers**: answers must include inline `[1] [2] …` references or the agent retries (within budget).
* **Loop-safe**: evidence threshold + hop budget + recursion guard → **no infinite loops**.
* **Conversation memory**: per-session history; query condensation makes follow-ups retrieve the right passages.
* **Local-first**: defaults to `llama3.2:3b-instruct` + `nomic-embed-text` on **Ollama**. Runs on a 16-GB Mac.
* **API ready**: `/ask` (POST) + `/health` (GET). CLI script for quick smoke tests.
* **Resume-worthy**: clean architecture, modern stack, and thoughtful safety/quality controls.

---

## 🧩 Architecture (at a glance)

```
                ┌──────────┐
   User/Client  │  FastAPI │  /ask   /health
                └────┬─────┘
                     │
               ┌─────▼──────────────┐
               │   LangGraph App    │
               │  (StateGraph)      │
               └─┬───────────┬──────┘
     plan ───────┘           │
       │                     │
   DOCS? ── yes ──► retrieve │  no ──► open_chat
       │                     │
       ▼                     ▼
  rerank (BGE)          chat prompt
       │                     │
       └────► synthesize (LLM) ──► verify (citations? evidence ok? hops left?)
                                   │
                                   ├── yes → retrieve (once more)
                                   └── no  → END (answer)
```

* **Checkpointer**: `SqliteSaver` persists graph state by `thread_id`.
* **Index**: LlamaIndex vector store (persisted to `storage/`).
* **Evidence gate**: if reranker scores are weak, agent **stops** (no pointless loops).

---

## 📦 Tech Stack

* **LangGraph** for the agent loop & state machine
* **LangChain** (`ChatOllama`) for LLM I/O
* **LlamaIndex**: indexing, query engine, reranker (`BAAI/bge-reranker-base`)
* **Ollama** models (local):

  * Chat: `llama3.2:3b-instruct` (default) or `qwen2.5:3b-instruct`
  * Planner/Gate: `phi3:mini` (optional)
  * Embeddings: `nomic-embed-text`
* **FastAPI** + **Uvicorn** service layer
* **SQLite** for checkpointer + (in-memory) session chat history

---

## 📁 Project Structure

```
.
├─ app/
│  └─ main.py            # FastAPI endpoints (/ask, /health)
├─ rag/
│  ├─ graph.py           # Agent graph, nodes, gating, verification
│  └─ indexer.py         # Build & persist the LlamaIndex
├─ data/                 # Your documents (pdf/docx/md/…)
├─ storage/              # Persisted index (auto-created)
├─ scripts/
│  └─ rag_cli.py         # Tiny CLI to index/ask from terminal
├─ config.yaml           # Models, paths, retrieval, agent limits
└─ README.md
```

---

## ⚙️ Requirements

* macOS with **Ollama** installed
* Python 3.10+
* 16-GB RAM works with the default quant/models

Pull the models:

```bash
ollama pull llama3.2:3b-instruct
ollama pull nomic-embed-text
ollama pull phi3:mini   # optional gate/rewriter
```

Install Python deps:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

---

## 🔧 Configure

`config.yaml` (sample)

```yaml
model:
  chat: llama3.2:3b-instruct
  embed: nomic-embed-text
paths:
  data: data
  storage: storage
retrieval:
  top_k: 8
  rerank_top_n: 4
agent:
  max_hops: 2          # bounded retries after synthesis
  history_turns: 6     # how many past turns to condition on
```

> Tip: On tight memory, set `num_ctx=1024` and `num_batch=8` (already defaulted in code).

---

## 🏗️ Index your documents

Place PDFs/DOCX/Markdown in `data/`, then:

```bash
python -m scripts.rag_cli index
# → "Indexed N files → storage"
```

(Uses PyMuPDF/Docx/Markdown readers and trims long “References” sections to reduce noise.)

---

## 🚀 Run the API

Start the server:

```bash
uvicorn app.main:app --reload --port 8000
```

Try it:

```bash
# health
curl :8000/health

# ask (RAG)
curl -s -X POST :8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","question":"Summarize key ideas in my documents and cite where they appear."}' | jq .

# follow-up in same session
curl -s -X POST :8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","question":"Focus on the first paper\u2019s methodology."}' | jq .
```

Open Swagger UI: `http://127.0.0.1:8000/docs`

---

## 🧠 What makes it “Agentic”

* **Plan** — An LLM **intent gate** decides whether the user expects a **docs-grounded** answer (DOCS), a **corpus summary**, or just **chat**.
* **Act (Tool Use)** — When DOCS are needed, the agent runs **retrieval** and **cross-encoder reranking** to gather strong, relevant snippets.
* **Reason / Reflect** — The **verify** node checks: *Did we cite sources? Was evidence strong enough? Do we still have hop budget?*
* **Adapt** — If needed, it loops once or twice with **refined retrieval**; if not, it **stops** (no recursion errors).
* **Remember** — Session history + **query condensation** make follow-ups coherent and retrievable.

---

## 🧪 Design Choices

* **BGE Reranking**: dramatically improves precision vs. raw vector similarity → fewer hallucinations, tighter answers.
* **Evidence threshold**: we compute `evidence_score` from reranker outputs; below threshold the agent stops re-retrieving.
* **Bounded hops**: `max_hops` prevents endless loops; `recursion_limit` is also set on the graph run.
* **Chat fallback**: if DOCS aren’t required (or evidence is weak), the agent answers **without fake citations**.

---

## 📊 Example Answer Style

> “The paper argues X and proposes Y. [1] It evaluates Z under conditions A/B with metric M. [2] The ablation shows … [3]”

Where `[1] [2] [3]` map to the retrieved snippets (file name/section embedded in the context).

---

## 🔍 Troubleshooting

* **Model OOM / slow first token**
  Reduce `num_ctx` to 1024; keep `num_batch=8`; use quantized 3B models (`llama3.2:3b-instruct` or `qwen2.5:3b-instruct`).
* **ReadTimeout talking to Ollama**
  We set generous timeouts; also “pre-warm” once:
  `ollama run llama3.2:3b-instruct "ready"`.
* **GraphRecursionError**
  This build prevents it (evidence gate + hop budget). If you tune aggressively, keep `agent.max_hops` modest (1–3).
* **No citations in answers**
  That’s intentional in **open_chat** mode or when evidence is weak; we refuse to fabricate sources.

---

## 🗺️ Roadmap

* Web UI (chat + sources viewer)
* Persistent chat memory (SQLite/Redis)
* Faithfulness scorer (LLM-as-judge) in `verify_node`
* Toolformer-style routing for summarization vs. QA vs. question rewriting
* Eval harness (answerability, citation correctness, groundedness)

---

## 🤝 Acknowledgements

* LangGraph / LangChain teams
* LlamaIndex community
* BAAI `bge-reranker` authors
* The Ollama ecosystem & open-model contributors

---

## 📝 License

MIT — see `LICENSE`.

---

## ⚡ One-liner Demo (CLI)

```bash
python - <<'PY'
from rag.graph import chat
sid="demo"
print(chat("Hi!", sid))
print(chat("Summarize key ideas in my documents and cite where they appear.", sid))
print(chat("Great, now zoom into the evaluation section.", sid))
PY
```

---

