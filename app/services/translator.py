"""
translator.py
-------------
Translate English answers into the user's language with IndicTrans2 (AI4Bharat,
ai4bharat/indictrans2-en-indic-dist-200M), running locally.

Why: the local 7B LLM writes accurate English but poor Indian-language text (repetition and
wrong legal facts were observed for Hindi), so answers are generated in English and then
translated by a dedicated translation model.

The model's custom code needs transformers 4.x, while this app uses 5.x, so it runs in a
separate Python environment (settings.translation_python) as a persistent worker process
(translation_worker.py) that keeps the model loaded.

Citations such as [BNS s.103], the five English headings and list markers are kept out of
the translation and re-attached unchanged, so citation verification still applies.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import threading
from pathlib import Path

from app.core.config import settings

logger = logging.getLogger(__name__)

LANG_CODES = {
    "Hindi": "hin_Deva",
    "Marathi": "mar_Deva",
    "Bengali": "ben_Beng",
    "Telugu": "tel_Telu",
    "Tamil": "tam_Taml",
    "Kannada": "kan_Knda",
}
HEADINGS = ("Situation Identified:", "Relevant Laws:", "Legal Information:", "What You Can Do:", "Important Notes:")

_CITE = re.compile(r"\[[A-Z]{2,6}\s*s\.[^\]]*\]")
_MARKER = re.compile(r"^(\s*(?:\d+[.)]|[-*•])\s+)")
_WORKER = Path(__file__).with_name("translation_worker.py")

_proc: subprocess.Popen | None = None
_lock = threading.Lock()


def _worker() -> subprocess.Popen:
    global _proc
    if _proc is None or _proc.poll() is not None:
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        if settings.translation_cache_dir:
            env["HF_HOME"] = str(Path(settings.translation_cache_dir).parent)
        _proc = subprocess.Popen(
            [settings.translation_python, str(_WORKER), settings.translation_model,
             settings.translation_model_to_english],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", env=env,
        )
        ready = json.loads(_proc.stdout.readline() or "{}")
        if not ready.get("ready"):
            raise RuntimeError("IndicTrans2 worker failed to start")
    return _proc


def _translate_batch(texts: list[str], tgt: str, src: str = "eng_Latn") -> list[str]:
    if not texts:
        return []
    with _lock:
        proc = _worker()
        proc.stdin.write(json.dumps({"texts": texts, "src": src, "tgt": tgt}, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        reply = json.loads(proc.stdout.readline())
    if "error" in reply:
        raise RuntimeError(reply["error"])
    return reply["out"]


def _split_line(line: str) -> tuple[str, str, str, str]:
    """-> (prefix kept as is, heading, text to translate, citations kept as is)"""
    prefix = ""
    m = _MARKER.match(line)
    if m:
        prefix = m.group(1)
        line = line[m.end():]
    heading = ""
    for h in HEADINGS:
        if line.startswith(h):
            heading, line = h + " ", line[len(h):].strip()
            break
    cites = " ".join(_CITE.findall(line))
    core = " ".join(_CITE.sub(" ", line).split())
    core = re.sub(r"\s+([.,;:])", r"\1", core)  # "punished ." -> "punished."
    if not re.search(r"\w", core):  # only separators left (", ," between citations)
        core = ""
    return prefix, heading, core, cites


def _translate_answer_sync(answer: str, language: str) -> str:
    tgt = LANG_CODES[language]
    parts = [_split_line(l) for l in answer.split("\n")]
    # translate only lines that carry words (not just citations or numbers)
    todo = [i for i, (_, _, core, _) in enumerate(parts) if re.search(r"[A-Za-z]{2,}", core)]
    translated = _translate_batch([parts[i][2] for i in todo], tgt)
    result = dict(zip(todo, translated))
    lines = []
    for i, (prefix, heading, core, cites) in enumerate(parts):
        body = result.get(i, core)
        lines.append((prefix + heading + body + (" " + cites if cites else "")).rstrip())
    return "\n".join(lines)


async def translate_answer(answer: str, language: str) -> str:
    return await asyncio.to_thread(_translate_answer_sync, answer, language)


def _to_english_sync(text: str, language: str) -> str:
    return _translate_batch([text], "eng_Latn", src=LANG_CODES[language])[0]


async def translate_to_english(text: str, language: str) -> str:
    """Translate a user's Indian-language question into English (IndicTrans2 Indic->English)."""
    return await asyncio.to_thread(_to_english_sync, text, language)
