# Point the Hugging Face model cache at HF_HOME from .env before any model library is
# imported (drive C: of the development laptop is too small for the models).
import os
from pathlib import Path

try:
    from dotenv import dotenv_values

    _hf_home = dotenv_values(Path(__file__).resolve().parents[1] / ".env").get("HF_HOME")
    if _hf_home:
        os.environ.setdefault("HF_HOME", _hf_home)
except ImportError:
    pass
