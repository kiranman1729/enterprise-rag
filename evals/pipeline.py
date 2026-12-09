"""
Phase 1 — Live Pipeline.
Calls the running FastAPI /query endpoint for each golden sample.
Captures: actual_response (truncated to 300 chars), actual_contexts (from sources),
and actual_tools_called (detected from thought_process).
"""


import time
import copy
import json
import os
import requests
import logfire

# Chars of each live answer kept for the judge; EVAL_RESPONSE_TRUNCATE=0 keeps the full answer.
RESPONSE_TRUNCATE = int((os.getenv("EVAL_RESPONSE_TRUNCATE") or "300").strip()) or None
# Groq free tier: 8,000 tokens/minute per model, and one question (planner + responder with up to
# 12,000 chars of context, plus gpt-oss reasoning) uses roughly 4-6k tokens. The course's 10 s gap
# was too short for that (429 errors), so wait longer and retry failed queries.
DELAY_BETWEEN_CALLS = 30   # seconds between questions
MAX_ATTEMPTS = 3           # per question, if the app answers with status "error"
RETRY_WAIT = 60            # seconds before retrying (lets the per-minute token window reset)
REQUEST_TIMEOUT = 120      # seconds — guardrails + LangGraph + Groq can take >60s




def api_url() -> str:
    """The FastAPI /query endpoint. BACKEND_URL (same variable the chat UI uses) overrides the default."""
    return os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/") + "/query"


def api_headers() -> dict:
    """The API requires 'Authorization: Bearer <RAG_API_KEY>' (read from .env / the environment)."""
    return {"Authorization": f"Bearer {os.getenv('RAG_API_KEY', '')}"}


def detect_tool(thought_process: list) -> str:
    """
    Maps the thought_process list from /query response to a tool name.
    Planner sets:  'Intent: Technical' + 'Search Term: ...' → retrieve_documents
                   'Intent: Conversational/Memory'           → direct_answer
                   'Intent: Off-topic'                       → off_topic
    main.py sets:  'Intent: Guardrails Fired'                → guardrails
    """
    joined = " ".join(thought_process).lower()
    if "guardrails fired" in joined:
        return "guardrails"
    if "intent: off-topic" in joined:
        return "off_topic"
    if "intent: technical" in joined or "search term:" in joined or "context retrieved" in joined:
        return "retrieve_documents"
    if "conversational" in joined or "memory" in joined:
        return "direct_answer"
    return "unknown"


def run_pipeline(golden_dataset: dict, progress_callback=None) -> dict:
    """
    Enriches each rag_sample in golden_dataset with live API results.
    Returns a deep copy with actual_response, actual_contexts, actual_tools_called filled.
    progress_callback(i, total, question, stage, response="") is called per step.
    """
    dataset = copy.deepcopy(golden_dataset)
    samples = dataset["rag_samples"]
    n = len(samples)
    # Fresh thread ids for every run: the app remembers each thread's history (MemorySaver),
    # so reusing "eval_run_0" would put the previous run's conversation into the prompts.
    run_id = time.strftime("%Y%m%d-%H%M%S")

    with logfire.span("🚀 Eval Phase 1 — Live Pipeline", total_samples=n):
        for i, sample in enumerate(samples):
            question = sample["question"]

            if progress_callback:
                progress_callback(i, n, question, "calling")

            with logfire.span(
                f"📤 Live Query {i + 1}/{n}",
                question=question[:80],
                domain=sample.get("domain", ""),
            ):
                try:
                    for attempt in range(1, MAX_ATTEMPTS + 1):
                        resp = requests.post(
                            api_url(),
                            # new thread per attempt: a failed attempt must not leave history behind
                            json={"q": question, "thread_id": f"eval_run_{run_id}_{i}_{attempt}"},
                            headers=api_headers(),
                            timeout=REQUEST_TIMEOUT,
                        )
                        resp.raise_for_status()
                        data = resp.json()
                        # main.py answers HTTP 200 with status "error" when the pipeline failed —
                        # on Groq's free tier usually the 8,000 tokens/minute limit (429). Wait and retry.
                        if data.get("status") != "error" or attempt == MAX_ATTEMPTS:
                            break
                        logfire.warning(f"⚠️ Query {i + 1} failed (attempt {attempt}) — retrying in {RETRY_WAIT}s")
                        if progress_callback:
                            progress_callback(i, n, question, f"retry in {RETRY_WAIT}s")
                        time.sleep(RETRY_WAIT)

                    raw_answer = data.get("answer") or ""
                    thought_process = data.get("thought_process") or []
                    sources = data.get("sources") or []

                    sample["actual_response"] = raw_answer[:RESPONSE_TRUNCATE]
                    sample["actual_contexts"] = sources[:5]
                    sample["actual_tools_called"] = [detect_tool(thought_process)]

                    logfire.info(
                        "✅ Response captured",
                        tool=sample["actual_tools_called"][0],
                        response_chars=len(raw_answer),
                        context_chunks=len(sources),
                    )

                except requests.exceptions.ConnectionError:
                    logfire.error(f"❌ Cannot reach FastAPI at {api_url()} — is the app running?")
                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []   # course used the golden contexts here, hiding the failure
                    sample["actual_tools_called"] = ["unknown"]

                except Exception as e:
                    logfire.error(f"❌ Query failed: {e}")
                    sample["actual_response"] = ""
                    sample["actual_contexts"] = []
                    sample["actual_tools_called"] = ["unknown"]

            if progress_callback:
                progress_callback(i, n, question, "done", sample["actual_response"])

            if i < n - 1:
                time.sleep(DELAY_BETWEEN_CALLS)

    return dataset


def save_results(dataset: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(dataset, f, indent=2)
        
        
def load_golden_dataset() -> dict:
    golden_path = os.path.join(os.path.dirname(__file__), "golden_dataset.json")
    with open(golden_path) as f:
        return json.load(f)
