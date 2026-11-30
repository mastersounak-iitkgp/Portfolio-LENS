"""Shared Groq LLM settings + a JSON helper (used by the chatbot and the AI analyst)."""
from __future__ import annotations

import json
import os

# Strongest first. Override with GROQ_MODEL=<id>.
MODELS = [m for m in [os.getenv("GROQ_MODEL"), "openai/gpt-oss-120b", "openai/gpt-oss-20b"] if m]


def is_configured() -> bool:
    return bool(os.getenv("GROQ_API_KEY"))


def reasoning_effort() -> str:
    return os.getenv("GROQ_REASONING_EFFORT", "medium")


class LLMError(RuntimeError):
    pass


def complete_json(system: str, user: str, max_tokens: int = 2048) -> tuple[dict, str]:
    """Ask for a JSON object. Returns (parsed_json, model_used). Raises LLMError."""
    if not is_configured():
        raise LLMError("GROQ_API_KEY is not set")
    import groq

    client = groq.Groq(timeout=90, max_retries=3)  # the SDK waits per Groq's retry-after on 429s
    last = None
    # Groq occasionally rejects a generation that isn't valid JSON (HTTP 400 "Failed to validate JSON");
    # that is random per generation, so every model gets a second try.
    for model in MODELS + MODELS:
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object"},
                temperature=0.2,
                max_completion_tokens=max_tokens,
                reasoning_effort=reasoning_effort(),
            )
            return json.loads(r.choices[0].message.content), model
        except groq.AuthenticationError as exc:
            raise LLMError("Groq rejected the API key") from exc
        except groq.APIConnectionError as exc:
            raise LLMError("Couldn't reach Groq (network)") from exc
        except (groq.APIStatusError, json.JSONDecodeError) as exc:  # 429/413/404/5xx or bad JSON -> next model
            last = exc
            continue
        except Exception as exc:  # unexpected SDK error — surface it, don't crash the page
            raise LLMError(f"Unexpected error from Groq: {type(exc).__name__}") from exc
    raise LLMError(f"All Groq models failed: {type(last).__name__}: {str(last)[:200]}")


# Models on Groq that can run the built-in `browser_search` tool (live web search).
SEARCH_MODELS = [m for m in [os.getenv("GROQ_SEARCH_MODEL"), "openai/gpt-oss-120b", "openai/gpt-oss-20b"] if m]


def _extract_json(text: str) -> dict:
    """Parse a JSON object from model text that may be wrapped in ``` fences or prose."""
    import re

    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise json.JSONDecodeError("no JSON object", text, 0)
    return json.loads(text[start:end + 1])


def search_json(system: str, user: str, max_tokens: int = 4096) -> tuple[dict, str, list[str]]:
    """Ask a web-search-enabled model for a JSON object.

    Returns (parsed_json, model_used, search_queries_run). Raises LLMError.
    The model decides what to search; we record the queries it actually ran so
    the UI can show that a live search happened.
    """
    if not is_configured():
        raise LLMError("GROQ_API_KEY is not set")
    import groq

    client = groq.Groq(timeout=150, max_retries=2)
    import time

    last = None
    for model in [m for m in SEARCH_MODELS for _ in range(2)]:  # each model gets a retry
        if last is not None:
            time.sleep(2)
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                tools=[{"type": "browser_search"}],
                tool_choice="required",
                temperature=0.2,
                max_completion_tokens=max_tokens,
                reasoning_effort="low",
            )
            msg = r.choices[0].message
            queries = []
            for t in getattr(msg, "executed_tools", None) or []:
                try:
                    args = json.loads(getattr(t, "arguments", "") or "{}")
                    if args.get("query"):
                        queries.append(args["query"])
                except Exception:
                    pass
            return _extract_json(msg.content), model, queries
        except groq.AuthenticationError as exc:
            raise LLMError("Groq rejected the API key") from exc
        except groq.APIConnectionError as exc:
            raise LLMError("Couldn't reach Groq (network)") from exc
        except (groq.APIStatusError, json.JSONDecodeError) as exc:
            last = exc
            continue
        except Exception as exc:
            raise LLMError(f"Unexpected error from Groq: {type(exc).__name__}") from exc
    raise LLMError(f"Web-search models failed: {type(last).__name__}: {str(last)[:200]}")
