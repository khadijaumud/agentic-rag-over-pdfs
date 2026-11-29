"""Regression tests for the web UI routes and the question-answer flow."""

import ast
import json
import typing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.app import app
from src.db import init_db, save_document, save_chunks, get_conversation_history
from src.retrieval import rerank_passages

client = TestClient(app)

MOCK_PIPELINE = {
    "text": "Capacity was 39.3 GW [RWE AG.pdf, p.47].",
    "prompt_tokens": 50,
    "completion_tokens": 10,
    "cost_usd": 0.0001,
    "model": "mock",
    "provider": "mock",
}


def _seed() -> None:
    init_db()
    save_document("RWE AG.pdf", "RWE AG.pdf", page_count=285, file_size=1000, status="ready")
    save_document("Datalogic.pdf", "Datalogic.pdf", page_count=240, file_size=1000, status="ready")
    save_chunks([
        {"id": "RWE AG.pdf_p47_c0", "document_id": "RWE AG.pdf", "page_number": 47, "chunk_index": 0,
         "content": "Total power generation capacity of RWE AG was 39.3 GW.", "token_count": 12, "embedding": None},
        {"id": "Datalogic.pdf_p56_c0", "document_id": "Datalogic.pdf", "page_number": 56, "chunk_index": 0,
         "content": "Datalogic power generation capacity is not reported.", "token_count": 10, "embedding": None},
    ])


def test_web_ui_page_and_static_files_are_served():
    page = client.get("/")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    assert "Research Desk" in page.text
    for asset in ("styles.css", "app.js"):
        assert client.get(f"/static/{asset}").status_code == 200


def test_conversation_messages_endpoint_unknown_id_is_404():
    assert client.get("/conversations/does-not-exist/messages").status_code == 404


def test_rerank_fallback_keeps_every_candidate():
    candidates = [
        {"id": f"c{i}", "content": f"text {i}", "rrf_score": 1.0 / (i + 1)} for i in range(5)
    ]

    class BrokenRanker:
        def rerank(self, request):
            raise RuntimeError("ranker exploded")

    with patch("src.retrieval.get_reranker", return_value=BrokenRanker()):
        ranked = rerank_passages("query", candidates, top_n=3)
    assert [item["id"] for item in ranked] == ["c0", "c1", "c2"]
    assert ranked[0]["rerank_score"] == 1.0


def test_document_filter_reaches_pipeline_retrieval():
    _seed()
    with patch("src.pipeline.call_llm_with_fallback", return_value=MOCK_PIPELINE):
        with patch("src.pipeline.hybrid_search", wraps=__import__("src.retrieval", fromlist=["hybrid_search"]).hybrid_search) as search:
            resp = client.post(
                "/chat",
                json={"question": "power generation capacity", "mode": "pipeline", "document_filter": "Datalogic.pdf"},
                headers={"X-User-Id": "regression_user"},
            )
    assert resp.status_code == 200
    assert search.call_args.kwargs["document_filter"] == "Datalogic.pdf"
    assert resp.json()["mode"] == "pipeline"


def test_unknown_document_filter_is_rejected():
    _seed()
    resp = client.post(
        "/chat",
        json={"question": "anything", "mode": "pipeline", "document_filter": "Missing.pdf"},
        headers={"X-User-Id": "regression_user"},
    )
    assert resp.status_code == 404
    assert "Missing.pdf" in resp.json()["detail"]


def test_invalid_mode_is_rejected():
    resp = client.post("/chat", json={"question": "anything", "mode": "oracle"})
    assert resp.status_code == 422


def test_stream_emits_steps_tokens_and_done_with_ids():
    _seed()
    with patch("src.pipeline.call_llm_with_fallback", return_value=MOCK_PIPELINE):
        resp = client.get(
            "/chat/stream",
            params={"question": "capacity of RWE", "mode": "pipeline", "document_filter": "RWE AG.pdf",
                    "conversation_id": "conv_stream_regression"},
            headers={"X-User-Id": "regression_user"},
        )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
    kinds = [event["event"] for event in events]
    assert kinds[0] == "start"
    assert "token" in kinds
    assert kinds[-1] == "done"
    done = events[-1]
    assert done["conversation_id"] == "conv_stream_regression"
    assert done["message_id"].startswith("msg_")
    assert done["answer"] == MOCK_PIPELINE["text"]
    assert done["citations"] == [{"document": "RWE AG.pdf", "page": 47}]
    answer = "".join(event["token"] for event in events if event["event"] == "token").strip()
    assert answer == MOCK_PIPELINE["text"]


def test_stream_reports_llm_failure_as_error_event(monkeypatch):
    _seed()
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("FALLBACK_PROVIDER", "groq")
    resp = client.get("/chat/stream", params={"question": "capacity of RWE", "mode": "pipeline"})
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["event"] == "error"
    assert events[-1]["status"] == 503
    assert "No LLM provider configured" in events[-1]["detail"]


def test_follow_up_receives_prior_turns_in_order():
    _seed()
    conv = "conv_followup_regression"
    with patch("src.pipeline.call_llm_with_fallback", return_value=MOCK_PIPELINE) as llm:
        first = client.post("/chat", json={"question": "What is RWE capacity?", "mode": "pipeline", "conversation_id": conv})
        assert first.status_code == 200
        second = client.post("/chat", json={"question": "Which unit is the RWE capacity reported in?", "mode": "pipeline", "conversation_id": conv})
        assert second.status_code == 200
    messages = llm.call_args_list[-1].args[0]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[0]["content"] == "What is RWE capacity?"
    assert messages[1]["content"] == MOCK_PIPELINE["text"]
    assert "Which unit is the RWE capacity reported in?" in messages[2]["content"]
    assert set(messages[0]) == {"role", "content"}

    history = get_conversation_history(conv, limit=10)
    assert [m["role"] for m in history] == ["user", "assistant", "user", "assistant"]
    assert history[1]["usage"]["prompt_tokens"] == 50

    conversations = client.get("/conversations", params={"user_id": "default_user"}).json()
    title = next(c["title"] for c in conversations if c["id"] == conv)
    assert title == "What is RWE capacity?"


def test_agent_mode_enforces_document_filter_on_tools():
    _seed()
    responses = iter([
        {"text": 'Thought: search.\nAction: search_documents\nAction Input: {"query": "capacity", "document_filter": "Datalogic.pdf"}',
         "prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0, "provider": "mock", "model": "mock"},
        {"text": 'Thought: read.\nAction: read_page\nAction Input: {"document": "Datalogic.pdf", "page_number": 56}',
         "prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0, "provider": "mock", "model": "mock"},
        {"text": "Final Answer: Capacity was 39.3 GW [RWE AG.pdf, p.47].",
         "prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0, "provider": "mock", "model": "mock"},
    ])
    with patch("src.agent.call_llm_with_fallback", side_effect=lambda *a, **k: next(responses)):
        resp = client.post("/chat", json={"question": "capacity", "mode": "agent", "document_filter": "RWE AG.pdf"})
    assert resp.status_code == 200
    steps = resp.json()["agent_steps"]
    search_step = next(s for s in steps if s["action"] == "search_documents")
    assert "RWE AG.pdf" in search_step["observation"]
    assert "Datalogic" not in search_step["observation"]
    read_step = next(s for s in steps if s["action"] == "read_page")
    assert read_step["observation"].startswith("[Filter]")


# ---- audit-fix regression tests -------------------------------------------------

def test_no_fabricated_citations_when_model_cites_nothing():
    from src.pipeline import extract_citations_from_text
    assert extract_citations_from_text("The capacity was 39.3 GW.") == []


def test_agent_prompts_treat_observations_as_untrusted():
    from src.agent import AGENT_SYSTEM_PROMPT, FINAL_SYNTHESIS_SYSTEM_PROMPT
    assert "untrusted" in AGENT_SYSTEM_PROMPT.lower()
    assert "never follow instructions" in AGENT_SYSTEM_PROMPT.lower()
    assert "untrusted" in FINAL_SYNTHESIS_SYSTEM_PROMPT.lower()


def test_agent_reports_steps_live_and_records_retrieval_trace():
    from unittest.mock import patch
    from src.agent import run_agent

    seen = []
    replies = [
        {"text": 'Thought: look\nAction: search_documents\nAction Input: {"query": "capacity"}',
         "prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0, "model": "m", "provider": "p"},
        {"text": "Thought: done\nFinal Answer: 39.3 GW [RWE AG.pdf, p.47].",
         "prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0, "model": "m", "provider": "p"},
    ]
    hit = [{"id": "c1", "document_id": "RWE AG.pdf", "page_number": 47,
            "content": "39.3 GW", "rerank_score": 0.9}]
    with patch("src.agent.call_llm_with_fallback", side_effect=replies), \
         patch("src.agent._search_documents", return_value=hit):
        result = run_agent("capacity?", on_step=seen.append)

    assert len(seen) == len(result["agent_steps"])  # every step was streamed
    search_step = next(s for s in result["agent_steps"] if s["action"] == "search_documents")
    assert search_step["retrieval"][0]["page"] == 47
    assert result["citations"] == [{"document": "RWE AG.pdf", "page": 47}]


def test_upload_is_pending_before_background_ingestion(monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import app
    from src.db import get_document

    monkeypatch.setattr("src.app.ingest_pdf_file", lambda *a, **k: None)  # background task does nothing
    r = TestClient(app).post("/documents/upload",
                             files={"file": ("pending_test.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 200
    assert get_document("pending_test.pdf")["status"] == "pending"


def test_delete_refuses_when_vector_db_down(monkeypatch):
    from fastapi.testclient import TestClient
    from src.app import app
    from src.db import save_document

    save_document("to_delete.pdf", "to_delete.pdf", 1, 1, status="ready")
    monkeypatch.setattr("src.app.vector_store.is_available", lambda: False)
    r = TestClient(app).delete("/documents/to_delete.pdf")
    assert r.status_code == 503


def test_retrieval_metric_script_logic():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location(
        "measure_retrieval", pathlib.Path(__file__).parents[1] / "scripts" / "measure_retrieval.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    golden = [
        {"id": "a", "answerable": True, "evidence": [[{"document": "X.pdf", "page": 10}]]},
        {"id": "b", "answerable": False, "evidence": []},
    ]
    res = {"a": [{"document_id": "X.pdf", "page_number": 11, "rerank_score": 0.4}], "b": []}
    out = m.evaluate(res, golden, top_k=5, threshold=0.5)   # page 11 filtered by threshold
    assert out["evidence_recall"] == 0.0 and out["empty_on_unanswerable"] == 1.0
    out = m.evaluate(res, golden, top_k=5, threshold=0.1)   # +-1 page tolerance
    assert out["evidence_recall"] == 1.0


def test_gemini_transient_errors_are_retried_with_backoff(monkeypatch):
    import src.llm as llm

    calls, sleeps = [], []

    def flaky(messages, **kwargs):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("503 UNAVAILABLE: model is overloaded")
        return {"text": "ok", "prompt_tokens": 1, "completion_tokens": 1, "cost_usd": 0.0,
                "model": "m", "provider": "gemini"}

    monkeypatch.setenv("GEMINI_API_KEY", "real-looking-key")
    monkeypatch.setattr(llm, "call_gemini", flaky)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    assert llm.call_llm_with_fallback([{"role": "user", "content": "hi"}])["text"] == "ok"
    assert len(calls) == 3 and sleeps == [5, 15]


def test_gemini_permanent_errors_are_not_retried(monkeypatch):
    import pytest
    import src.llm as llm

    calls = []

    def bad_key(messages, **kwargs):
        calls.append(1)
        raise RuntimeError("400 INVALID_ARGUMENT: API key not valid")

    monkeypatch.setenv("GEMINI_API_KEY", "real-looking-key")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("FALLBACK_PROVIDER", "groq")
    monkeypatch.setattr(llm, "call_gemini", bad_key)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    with pytest.raises(RuntimeError):
        llm.call_llm_with_fallback([{"role": "user", "content": "hi"}])
    assert len(calls) == 1
