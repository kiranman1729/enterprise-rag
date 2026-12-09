"""
Phase 2 — RAGAS + Tool Correctness metrics.
Uses JUDGE_GROQ key so production GROQ_API_KEY is never exhausted by eval runs.
All LLM-based metrics run in batches of 5 with 30s cooldowns between sub-batches
and 60s cooldowns between experiments — calibrated for Groq's 6,000 TPM on_demand tier.
Contexts are truncated to 300 chars (2 chunks max) so no single request exceeds the limit.
"""


import os
import re
import asyncio
import unicodedata
from types import SimpleNamespace
import logfire
import pandas as pd
from openai import AsyncOpenAI


from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas import SingleTurnSample
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    AnswerCorrectness,
)

def _env_int(name: str, default: int) -> int:
    value = (os.getenv(name) or "").strip()
    return int(value) if value else default


def _env_limit(name: str, default: int):
    """A size limit from the environment; 0 means 'no limit' (None, so slicing keeps everything)."""
    value = _env_int(name, default)
    return None if value == 0 else value


# Every setting below can be overridden from the environment; the defaults are the Groq free-tier setup.
# Example (OpenRouter judge, full text, 3 samples at a time):
#   JUDGE_BASE_URL=https://openrouter.ai/api/v1  JUDGE_MODEL=nvidia/nemotron-3.5-super-vl:free
#   JUDGE_API_KEY=<openrouter key>  EVAL_CONTEXT_LIMIT=0  EVAL_CONTEXT_TRUNCATE=0
#   EVAL_BATCH_SIZE=3  EVAL_COOLDOWN_MINI=0  EVAL_COOLDOWN_STANDARD=0
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
JUDGE_BASE_URL = os.getenv("JUDGE_BASE_URL") or GROQ_BASE_URL
# The course used llama-3.1-8b-instant, which Groq retired in August 2026.
# gpt-oss-20b was tested as the RAGAS judge with all 5 LLM metrics (2026-12-02).
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "openai/gpt-oss-20b"
COOLDOWN_STANDARD = _env_int("EVAL_COOLDOWN_STANDARD", 62)
COOLDOWN_MINI = _env_int("EVAL_COOLDOWN_MINI", 40)  # between batches — lets Groq's sliding TPM window recover (~2,800 tok/sample)
GENERAL_BATCH_SIZE = _env_int("EVAL_BATCH_SIZE", 1)  # Groq: one sample at a time, because abatch_score fires a
                         # batch's calls concurrently, and batch>1 stacks several samples' tokens into the same second
JUDGE_ATTEMPTS = 3      # per batch; a rate-limited (429) attempt waits 60 s before the next one
CONTEXT_TRUNCATE = _env_limit("EVAL_CONTEXT_TRUNCATE", 300)  # chars per chunk (Groq: ~7,700 -> ~400 tokens per request)
CONTEXT_LIMIT = _env_limit("EVAL_CONTEXT_LIMIT", 2)          # chunks passed to RAGAS per sample


def _build_judge():
    api_key = os.getenv("JUDGE_API_KEY") or os.getenv("JUDGE_GROQ") or os.getenv("GROQ_API_KEY")
    client = AsyncOpenAI(api_key=api_key, base_url=JUDGE_BASE_URL)
    # gpt-oss is a reasoning model: its hidden reasoning counts against max_tokens. With RAGAS's
    # default of 1024 the JSON answer got cut off ("Failed to validate JSON"); RAGAS's own docs
    # say reasoning models need 4096+ for structured output.
    # Full-length answers need more: Faithfulness lists every claim of the answer as JSON, and a
    # 3,000-9,000-char answer's list ran past 4,096 tokens (IncompleteOutputException). EVAL_JUDGE_MAX_TOKENS overrides.
    extra = {}
    if (os.getenv("EVAL_JUDGE_REASONING") or "").strip().lower() == "off":
        # OpenRouter only: models with optional reasoning (e.g. Nemotron) otherwise spent the whole
        # token cap on hidden reasoning before writing the JSON (16,384 tokens and 3-5 min per call).
        extra["extra_body"] = {"reasoning": {"enabled": False}}
    llm = llm_factory(JUDGE_MODEL, provider="openai", client=client,
                      max_tokens=_env_int("EVAL_JUDGE_MAX_TOKENS", 4096), **extra)
    embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2",
        use_api=False,
    )
    return llm, embeddings

async def _cooldown(seconds: int, label: str, status_cb=None):
    if seconds <= 0:
        return
    msg = f"⏳ {seconds}s cooldown after {label} (Groq TPM buffer)..."
    if status_cb:
        status_cb(msg)
    for _ in range(seconds // 10):
        await asyncio.sleep(10)
    if status_cb:
        status_cb(f"✅ Ready — starting next experiment.")
        
        
def _clean_for_judge(text: str) -> str:
    """
    Plain-text version of an answer for the judge LLM. Live answers are markdown and are cut at
    300 chars, which can leave an unclosed ``` code block; together with emojis such as '1️⃣'
    that made the judge's JSON output fail Groq's validation (400 "Failed to validate JSON").
    Removing that formatting does not change what the answer says.
    """
    text = re.sub(r"```[a-zA-Z0-9_-]*", " ", text)                  # code-fence markers (keep the code)
    text = text.replace("**", "").replace("`", "")                   # bold / inline-code markers
    text = unicodedata.normalize("NFKC", text)                       # special hyphens/spaces -> plain
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                                         "‐": "-", "‑": "-", "–": "-", "—": "-",
                                         "…": "...", "→": "->"}))
    text = "".join(ch for ch in text if ord(ch) < 0x2000 or ch.isalnum())  # drop emoji & symbols
    return re.sub(r"[ \t]+", " ", text).strip()


def _prep_samples(golden_dataset: dict) -> list:
    """
    Returns only samples with actual_response populated.
    Truncates contexts to CONTEXT_TRUNCATE chars and limits to CONTEXT_LIMIT chunks
    so a single RAGAS LLM call stays well under the 6,000 TPM ceiling.
    (Live contexts from Qdrant are ~1,500 chars each — without truncation a single
    Faithfulness request exceeds 7,000 tokens which hard-fails on the on_demand tier.)
    """
    valid = []
    for s in golden_dataset["rag_samples"]:
        response = s.get("actual_response", "").strip()
        if not response:
            continue
        # Only what the app really retrieved. (The course fell back to the golden
        # relevant_contexts here, which gave refused/failed questions perfect context scores.)
        raw_contexts = s.get("actual_contexts") or []
        contexts = [_clean_for_judge(c[:CONTEXT_TRUNCATE]) for c in raw_contexts[:CONTEXT_LIMIT]]
        valid.append({**s, "actual_response": _clean_for_judge(response), "actual_contexts": contexts})
    return valid


def _score_df(metric_key: str, samples: list, scores) -> pd.DataFrame:
    """One row per sample; a sample the judge could not score shows as NaN (skipped by .mean())."""
    return pd.DataFrame([
        {"question": s["question"][:65],
         metric_key: round(float(r.value), 3) if r is not None else float("nan")}
        for s, r in zip(samples, scores)
    ])


async def _batched_score(metric, inputs: list, samples: list, status_cb=None, label: str = "") -> list:
    """
    Runs abatch_score in chunks of GENERAL_BATCH_SIZE with cooldowns between chunks.
    Keeps each burst under 6,000 TPM on Groq's on_demand tier.
    A batch the judge fails on is retried once; if it fails again its scores are None,
    so one bad sample can't crash a ~50-minute run.
    """
    all_scores = []
    batches = [inputs[i : i + GENERAL_BATCH_SIZE] for i in range(0, len(inputs), GENERAL_BATCH_SIZE)]
    for b_idx, batch in enumerate(batches):
        if b_idx > 0:
            await _cooldown(COOLDOWN_MINI, f"{label} batch {b_idx}", status_cb)
        if all(inp.get("retrieved_contexts") == [] for inp in batch):
            # Context-based metric but the app retrieved nothing: score 0 without asking the judge.
            all_scores.extend(SimpleNamespace(value=0.0) for _ in batch)
            continue
        scores = None
        for attempt in range(1, JUDGE_ATTEMPTS + 1):
            try:
                scores = await metric.abatch_score(batch)
                break
            except Exception as e:
                rate_limited = "ratelimit" in type(e).__name__.lower() or "429" in str(e) or "rate limit" in str(e).lower()
                logfire.warning(f"⚠️ {label} batch {b_idx + 1} failed (attempt {attempt}/{JUDGE_ATTEMPTS}): {str(e)[:200]}")
                if status_cb:
                    status_cb(f"⚠️ {label} batch {b_idx + 1} failed (attempt {attempt}/{JUDGE_ATTEMPTS})"
                              + (" — rate limit, waiting 60s" if rate_limited else ""))
                if not rate_limited and attempt >= 2:
                    break            # a non-rate-limit error that repeats won't fix itself
                if rate_limited and attempt < JUDGE_ATTEMPTS:
                    await asyncio.sleep(60)   # Groq free tier: let the per-minute token window reset
        if scores is None and len(batch) > 1:
            # One bad sample shouldn't blank the whole batch: score the batch's samples one at a time.
            scores = []
            for inp in batch:
                if inp.get("retrieved_contexts") == []:
                    scores.append(SimpleNamespace(value=0.0))
                    continue
                try:
                    scores.extend(await metric.abatch_score([inp]))
                except Exception as e:
                    logfire.warning(f"⚠️ {label} single-sample retry failed: {str(e)[:200]}")
                    scores.append(None)
        all_scores.extend(scores if scores is not None else [None] * len(batch))
    return all_scores

async def run_all_metrics(golden_dataset: dict, status_cb=None) -> dict:
    """
    Runs all 6 experiments. Returns dict keyed by metric name → DataFrame.
    status_cb(message: str) is called for live UI updates.
    """
    judge_llm, ragas_embeddings = _build_judge()
    samples = _prep_samples(golden_dataset)

    if not samples:
        raise ValueError("No samples with actual_response found. Run Phase 1 first.")

    results = {}

    with logfire.span("🧪 Eval Phase 2 — All Metrics", total_samples=len(samples)):

        # ── Exp 1: Faithfulness ───────────────────────────────────────────────
        if status_cb:
            status_cb(f"🧪 Exp 1/6 — Faithfulness ({len(samples)} samples)...")
        with logfire.span("🧪 Exp 1 — Faithfulness"):
            inputs = [
                {
                    "user_input": s["question"],
                    "response": s["actual_response"],
                    "retrieved_contexts": s["actual_contexts"],
                }
                for s in samples
            ]
            scores = await _batched_score(Faithfulness(llm=judge_llm), inputs, samples, status_cb, "Faithfulness")
            df = _score_df("faithfulness", samples, scores)
            results["faithfulness"] = df
            logfire.info("🧪 Faithfulness done", avg=round(df["faithfulness"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Faithfulness", status_cb)

        # ── Exp 2: Answer Relevancy ───────────────────────────────────────────
        if status_cb:
            status_cb(f"🧪 Exp 2/6 — Answer Relevancy ({len(samples)} samples)...")
        with logfire.span("🧪 Exp 2 — Answer Relevancy"):
            inputs = [
                {"user_input": s["question"], "response": s["actual_response"]}
                for s in samples
            ]
            scores = await _batched_score(
                AnswerRelevancy(llm=judge_llm, embeddings=ragas_embeddings),
                inputs, samples, status_cb, "Answer Relevancy"
            )
            df = _score_df("answer_relevancy", samples, scores)
            results["answer_relevancy"] = df
            logfire.info("🧪 Answer Relevancy done", avg=round(df["answer_relevancy"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Answer Relevancy", status_cb)

        # ── Exp 3: Context Precision ──────────────────────────────────────────
        if status_cb:
            status_cb(f"🧪 Exp 3/6 — Context Precision ({len(samples)} samples)...")
        with logfire.span("🧪 Exp 3 — Context Precision"):
            inputs = [
                {
                    "user_input": s["question"],
                    "reference": s["reference"],
                    "retrieved_contexts": s["actual_contexts"],
                }
                for s in samples
            ]
            scores = await _batched_score(ContextPrecision(llm=judge_llm), inputs, samples, status_cb, "Context Precision")
            df = _score_df("context_precision", samples, scores)
            results["context_precision"] = df
            logfire.info("🧪 Context Precision done", avg=round(df["context_precision"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Context Precision", status_cb)

        # ── Exp 4: Context Recall ─────────────────────────────────────────────
        if status_cb:
            status_cb(f"🧪 Exp 4/6 — Context Recall ({len(samples)} samples)...")
        with logfire.span("🧪 Exp 4 — Context Recall"):
            inputs = [
                {
                    "user_input": s["question"],
                    "reference": s["reference"],
                    "retrieved_contexts": s["actual_contexts"],
                }
                for s in samples
            ]
            scores = await _batched_score(ContextRecall(llm=judge_llm), inputs, samples, status_cb, "Context Recall")
            df = _score_df("context_recall", samples, scores)
            results["context_recall"] = df
            logfire.info("🧪 Context Recall done", avg=round(df["context_recall"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Context Recall", status_cb)

        # ── Exp 5: Answer Correctness (split into batches) ────────────────────
        if status_cb:
            status_cb(f"🧪 Exp 5/6 — Answer Correctness batch 1/2...")
        with logfire.span("🧪 Exp 5 — Answer Correctness"):
            inputs = [
                {
                    "user_input": s["question"],
                    "response": s["actual_response"],
                    "reference": s["reference"],
                }
                for s in samples
            ]
            all_scores = await _batched_score(
                AnswerCorrectness(llm=judge_llm, embeddings=ragas_embeddings),
                inputs, samples, status_cb, "Answer Correctness"
            )
            df = _score_df("answer_correctness", samples, all_scores)
            results["answer_correctness"] = df
            logfire.info("🧪 Answer Correctness done", avg=round(df["answer_correctness"].mean(), 3))

        await _cooldown(COOLDOWN_STANDARD, "Answer Correctness", status_cb)

        # ── Exp 6: Tool Correctness (no LLM — Jaccard) ───────────────────────
        if status_cb:
            status_cb("⚡ Exp 6/6 — Tool Correctness (zero LLM calls)...")
        with logfire.span("🧪 Exp 6 — Tool Correctness"):
            tool_rows = []
            for s in samples:
                called = set(s.get("actual_tools_called") or [])
                expected = set(s.get("expected_tools") or [])
                union = len(called | expected)
                score = len(called & expected) / union if union > 0 else 0.0
                tool_rows.append({"question": s["question"][:65], "tool_correctness": round(score, 3)})
            df = pd.DataFrame(tool_rows)
            results["tool_correctness"] = df
            logfire.info("🧪 Tool Correctness done", avg=round(df["tool_correctness"].mean(), 3))

        if status_cb:
            status_cb("✅ All 6 experiments complete!")

    return results
