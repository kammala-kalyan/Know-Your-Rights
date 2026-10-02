"""
llm.py
------
Local LLM client using Ollama (offline after model pull).

All HTTP calls use a fixed loopback URL (127.0.0.1) — never "localhost".

Fallback:
  1) POST /api/chat (messages)
  2) If 404, POST /api/generate (prompt)
"""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

from app.core.config import settings

# Use settings for configuration to keep it centralized and consistent.
OLLAMA_BASE_URL = settings.ollama_url
OLLAMA_MODEL = settings.ollama_model


def _messages_to_prompt(messages: list[dict]) -> str:
    """
    Flatten OpenAI-style messages into one prompt for /api/generate.

    Ollama's generate API expects a single string; we preserve role labels
    so the model still sees system vs user separation.
    """
    lines: list[str] = []
    for m in messages:
        role = (m.get("role") or "user").strip()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        lines.append(f"[{role.upper()}]\n{content}")
    return "\n\n".join(lines).strip()


from app.services.llm_client import chat_complete

