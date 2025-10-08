# rag/graph.py
from typing import TypedDict, List, Optional, Dict
import yaml, sqlite3, time
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.llms.ollama import Ollama as LIOllama
from llama_index.embeddings.ollama import OllamaEmbedding

def load_config(cfg_path="config.yaml"):
    with open(cfg_path, "r") as f:
        return yaml.safe_load(f)

# ---- Agent state tracks hops, history, routing flags & evidence ----
class AgentState(TypedDict):
    question: str
    need_retrieval: bool
    context: List[str]
    answer: Optional[str]
    summary_mode: bool
    hops: int
    history: List[Dict[str, str]]
    has_context: bool           # did retrieval produce usable context?
    open_chat: bool             # route to chat-without-docs
    evidence_score: float       # max reranker/retriever score observed

def build_app(cfg_path="config.yaml"):
    cfg = load_config(cfg_path)
    persist_dir = cfg["paths"]["storage"]
    top_k = int(cfg["retrieval"]["top_k"])
    rerank_top_n = int(cfg["retrieval"]["rerank_top_n"])
    max_hops = int(cfg.get("agent", {}).get("max_hops", 2))
    history_turns = int(cfg.get("agent", {}).get("history_turns", 6))

    # models via Ollama (longer timeouts help first-token latency)
    Settings.llm = LIOllama(model=cfg["model"]["chat"], request_timeout=120.0)
    Settings.embed_model = OllamaEmbedding(model_name=cfg["model"]["embed"], request_timeout=120.0)
    llm = ChatOllama(
        model=cfg["model"]["chat"],
        temperature=0,
        num_ctx=1024,
        num_batch=8,
        keep_alive="30m",
        base_url="http://localhost:11434",
        request_timeout=120,
    )
    parser = StrOutputParser()

    # optional tiny planner for gating/rewriting
    try:
        planner_llm = ChatOllama(model="phi3:mini", temperature=0, request_timeout=60)
    except Exception:
        planner_llm = llm

    # ----- helpers -----
    def render_history(history: List[Dict[str, str]]) -> str:
        if not history:
            return ""
        trimmed = history[-history_turns:]
        return "\n".join(f"{m.get('role','user').upper()}: {m.get('content','').strip()}" for m in trimmed)

    def condense_question(history: List[Dict[str, str]], question: str) -> str:
        if not history:
            return question
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Rewrite the user's question into a standalone query using prior context, "
                       "but do NOT add facts. Keep it brief."),
            ("human", "History:\n{history}\n\nUser question: {q}\n\nStandalone query:")
        ])
        msg = prompt.format_messages(history=render_history(history), q=question)
        try:
            return (planner_llm | parser).invoke(msg).strip() or question
        except Exception:
            return question

    def needs_docs_intent(llm_gate: ChatOllama, question: str, history_text: str) -> bool:
        """LLM gate: decide if the user expects a docs-grounded answer (DOCS) or general chat (CHAT)."""
        prompt = ChatPromptTemplate.from_messages([
            ("system", "Classify if the question requires consulting the user's uploaded documents. "
                       "Answer ONLY 'DOCS' or 'CHAT'. "
                       "'DOCS' if it asks about facts/details likely in the docs; 'CHAT' for small talk, "
                       "personal memory, meta-questions, or general chit-chat."),
            ("human", "History (recent):\n{h}\n\nQuestion:\n{q}\n\nLabel:")
        ])
        try:
            label = (llm_gate | StrOutputParser()).invoke(
                prompt.format_messages(h=history_text[-1200:], q=question.strip())
            ).strip().upper()
            return "DOCS" in label
        except Exception:
            # If the gate fails, allow one retrieval attempt; verify will stop if evidence is weak.
            return True

    def _node_score(n) -> float:
        # Try typical locations where LlamaIndex/rerankers store scores
        val = getattr(n, "score", None)
        if isinstance(val, (int, float)): return float(val)
        try:
            meta = getattr(n, "metadata", None) or getattr(getattr(n, "node", None), "metadata", {}) or {}
            val = meta.get("relevance_score") or meta.get("score")
            if isinstance(val, (int, float)):
                return float(val)
        except Exception:
            pass
        return 0.0

    # ----- prompts -----
    answer_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a careful assistant. Use ONLY the provided context to answer.\n"
         "Cite sources inline as [#]. If context is insufficient, say so.\n"
         "You may use the conversation history to maintain continuity, but do not invent facts."),
        ("human", "Conversation history (most recent first):\n{history}\n\n"
                  "Question: {question}\n\nContext:\n{context}\n\nAnswer:")
    ])

    open_chat_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful, concise assistant. Do not invent citations."),
        ("human", "Conversation history (most recent first):\n{history}\n\nUser: {question}\n\nAssistant:")
    ])

    # ----- retrieval stack -----
    storage = StorageContext.from_defaults(persist_dir=persist_dir)
    index = load_index_from_storage(storage)
    retriever: BaseRetriever = index.as_retriever(similarity_top_k=top_k)
    reranker = SentenceTransformerRerank(model="BAAI/bge-reranker-base", top_n=rerank_top_n)

    # ----- nodes -----
    def plan_node(state: AgentState) -> dict:
        q_raw = state["question"].strip()
        hist_txt = render_history(state.get("history", []))
        wants_docs = needs_docs_intent(planner_llm, q_raw, hist_txt)
        summary_like = any(k in q_raw.lower() for k in ["summarize", "summary", "overview", "key ideas"])
        return {
            "need_retrieval": wants_docs,
            "summary_mode": summary_like and wants_docs,  # only summarize if it's a docs question
            "open_chat": not wants_docs,
            "has_context": False,
            "evidence_score": 0.0,
        }

    def doc_summary_node(state: AgentState) -> dict:
        engine = index.as_query_engine(response_mode="tree_summarize")
        prompt = (
            f"{state['question']}\n\n"
            "Format:\n- Bullet points per document\n- Include citations like [file_name p.#] when possible."
        )
        resp = engine.query(prompt)
        return {"answer": str(resp)}

    def retrieve_node(state: AgentState) -> dict:
        query = condense_question(state.get("history", []), state["question"])
        nodes = retriever.retrieve(query)
        if not nodes:
            return {"context": [], "has_context": False, "evidence_score": 0.0, "hops": state.get("hops", 0)}

        reranked = reranker.postprocess_nodes(nodes, query_str=query) or []
        scores, ctx_snippets = [], []
        for i, n in enumerate(reranked[:10], start=1):  # cap for safety
            scores.append(_node_score(n))
            text = getattr(n, "text", None) or getattr(getattr(n, "node", None), "text", None) or ""
            if not text and hasattr(n, "get_text"):
                text = n.get_text()
            meta = {}
            if hasattr(n, "metadata"): meta = n.metadata or {}
            elif hasattr(n, "node") and hasattr(n.node, "metadata"): meta = n.node.metadata or {}
            src = meta.get("file_name") or meta.get("source") or f"doc{i}"
            ctx_snippets.append(f"[{i}] {text[:1000]}\n(Source: {src})")

        ev_score = max(scores) if scores else 0.0
        HAS_EVIDENCE = ev_score >= 0.2 and len(ctx_snippets) > 0  # tune threshold as needed

        return {
            "context": ctx_snippets if HAS_EVIDENCE else [],
            "has_context": HAS_EVIDENCE,
            "evidence_score": ev_score,
            "hops": state.get("hops", 0),
        }

    def synthesize_node(state: AgentState) -> dict:
        ctx = "\n\n".join(state.get("context", []))[:12000]
        msg = answer_prompt.format_messages(
            question=state["question"],
            context=ctx,
            history=render_history(state.get("history", []))
        )
        for _ in range(2):  # simple retry on timeouts
            try:
                out = (llm | parser).invoke(msg)
                return {"answer": out}
            except Exception as e:
                if "timeout" in str(e).lower():
                    time.sleep(2); continue
                raise
        return {"answer": "Temporary timeout talking to the local model. Please try again."}

    def open_chat_node(state: AgentState) -> dict:
        msg = open_chat_prompt.format_messages(
            history=render_history(state.get("history", [])),
            question=state["question"]
        )
        out = (llm | parser).invoke(msg)
        return {"answer": out}

    def verify_node(state: AgentState) -> dict:
        ans = (state.get("answer") or "")
        hop = int(state.get("hops", 0))
        ev = float(state.get("evidence_score", 0.0))
        has_ctx = bool(state.get("has_context", False))

        # If no usable evidence, do NOT loop back to retrieval.
        if not has_ctx or ev < 0.2:
            return {"need_retrieval": False, "hops": hop}

        # Otherwise require citations; allow limited retries.
        needs_more = ("[" not in ans) and ("insufficient" not in ans.lower()) and (hop < max_hops)
        next_hop = hop + 1 if needs_more else hop
        return {"need_retrieval": needs_more, "hops": next_hop}

    # ----- graph wiring -----
    builder = StateGraph(AgentState)
    builder.add_node("plan", plan_node)
    builder.add_node("open_chat", open_chat_node)
    builder.add_node("doc_summary", doc_summary_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("synthesize", synthesize_node)
    builder.add_node("verify", verify_node)
    builder.set_entry_point("plan")

    def after_plan(s: AgentState):
        if s.get("open_chat"):
            return "open_chat"
        if s.get("summary_mode"):
            return "doc_summary"
        return "retrieve" if s["need_retrieval"] else "synthesize"

    builder.add_conditional_edges(
        "plan", after_plan,
        {"open_chat": "open_chat", "doc_summary": "doc_summary", "retrieve": "retrieve", "synthesize": "synthesize"}
    )
    builder.add_edge("retrieve", "synthesize")
    builder.add_edge("synthesize", "verify")
    builder.add_edge("open_chat", "verify")
    builder.add_conditional_edges(
        "verify",
        lambda s: "retrieve" if s["need_retrieval"] else END,
        {"retrieve": "retrieve", END: END}
    )

    # persistent SQLite checkpointer
    conn = sqlite3.connect("agent_threads.sqlite3", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    app = builder.compile(checkpointer=checkpointer)
    return app

# -------- Chat API with per-session memory ----------
_SESSIONS: Dict[str, List[Dict[str, str]]] = {}

def chat(question: str, session_id: str = "default", cfg_path="config.yaml"):
    app = build_app(cfg_path)
    history = _SESSIONS.get(session_id, [])

    state = {
        "question": question,
        "context": [],
        "need_retrieval": True,
        "answer": None,
        "summary_mode": False,
        "hops": 0,
        "history": history,
        "has_context": False,
        "open_chat": False,
        "evidence_score": 0.0,
    }

    # one combined config: thread_id + recursion guard
    run_config = {"configurable": {"thread_id": session_id}, "recursion_limit": 20}

    result = app.invoke(state, run_config)
    answer = result["answer"]

    # append to session history
    history = history + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    _SESSIONS[session_id] = history
    return answer
