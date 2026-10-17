"""
Translate the non-English test queries into English with the local LLM (route C1).
Output: research/eval/dataset/translated_to_en.json  {"<id>:<lang>": "<english text>"}
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.core.config import settings  # noqa: E402
from app.services.llm_client import chat_complete  # noqa: E402

NAMES = {"hi": "Hindi", "te": "Telugu", "ta": "Tamil", "kn": "Kannada", "bn": "Bengali", "mr": "Marathi"}
OUT = ROOT / "research" / "eval" / "dataset" / "translated_to_en.json"


async def main() -> None:
    settings.llm_provider = "ollama"
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    rows = [json.loads(l) for l in (ROOT / "research/eval/dataset/questions_multilingual.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        for lang, text in r["translations"].items():
            key = f"{r['id']}:{lang}"
            if key in done:
                continue
            msg = [
                {"role": "system", "content": f"Translate the user's {NAMES[lang]} text into English. Output only the translation."},
                {"role": "user", "content": text},
            ]
            done[key] = (await chat_complete(msg, temperature=0.0, max_tokens=200)).strip()
            OUT.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
            print(key, "->", done[key][:80], flush=True)


if __name__ == "__main__":
    asyncio.run(main())
