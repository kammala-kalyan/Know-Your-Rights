"""
translation_worker.py
---------------------
Standalone IndicTrans2 worker. Runs in its own Python environment because the model's
custom code requires transformers 4.x, while the main app uses transformers 5.x.

Started once by app/services/translator.py, it keeps the models loaded and answers one JSON
request per line on stdin:
    {"texts": ["..."], "tgt": "tel_Telu"}                    English -> Indian language
    {"texts": ["..."], "src": "tel_Telu", "tgt": "eng_Latn"} Indian language -> English
and replies {"out": ["..."]} or {"error": "..."}.

IndicTrans2 works internally in Devanagari ("script unification"): Indic input is
transliterated to Devanagari before translation, and Indic output is transliterated back
to the target script, as the official IndicTransToolkit does.

argv[1] = English->Indic model (loaded at start), argv[2] = Indic->English model (loaded on
first use, so a missing download does not stop English->Indic translation).
"""

import json
import sys

import torch
from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EN_INDIC = sys.argv[1] if len(sys.argv) > 1 else "ai4bharat/indictrans2-en-indic-dist-200M"
INDIC_EN = sys.argv[2] if len(sys.argv) > 2 else "ai4bharat/indictrans2-indic-en-dist-200M"
# Languages written in a non-Devanagari script (indic-nlp codes)
SCRIPT_OF = {"tel_Telu": "te", "tam_Taml": "ta", "kan_Knda": "kn", "ben_Beng": "bn"}

_models = {}


def _load(name):
    if name not in _models:
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(name, trust_remote_code=True).eval()
        _models[name] = (tok, model)
    return _models[name]


def _translate(texts, src, tgt):
    to_english = tgt == "eng_Latn"
    tok, model = _load(INDIC_EN if to_english else EN_INDIC)
    if to_english and src in SCRIPT_OF:
        texts = [UnicodeIndicTransliterator.transliterate(t, SCRIPT_OF[src], "hi") for t in texts]
    out = []
    for i in range(0, len(texts), 4):
        chunk = texts[i : i + 4]
        batch = tok([f"{src} {tgt} {t}" for t in chunk], return_tensors="pt",
                    padding=True, truncation=True, max_length=256)
        gen = model.generate(**batch, num_beams=2, max_length=256)
        with tok.as_target_tokenizer():
            dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        if not to_english and tgt in SCRIPT_OF:
            dec = [UnicodeIndicTransliterator.transliterate(d, "hi", SCRIPT_OF[tgt]) for d in dec]
        out.extend(d.strip() for d in dec)
    return out


def main() -> None:
    _load(EN_INDIC)
    torch.set_grad_enabled(False)
    print(json.dumps({"ready": True}), flush=True)

    for line in sys.stdin:
        try:
            req = json.loads(line)
            out = _translate(req["texts"], req.get("src", "eng_Latn"), req["tgt"])
            print(json.dumps({"out": out}, ensure_ascii=False), flush=True)
        except Exception as exc:  # report and keep serving
            print(json.dumps({"error": repr(exc)[:300]}), flush=True)


if __name__ == "__main__":
    main()
