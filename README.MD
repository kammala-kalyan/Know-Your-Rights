# Know Your Rights: OCR-Integrated Multilingual Legal Awareness (RAG)

A locally run retrieval-augmented generation (RAG) assistant that explains Indian law in plain
language, in seven languages, with every legal statement tied to a verified statutory section.

> Legal information, not legal advice. Always consult a lawyer or the District Legal Services
> Authority for your specific case.

## Features
1. **Statute-aware knowledge base** – 27 central and state Acts plus the Constitution, split into
   labelled sections (e.g. `[BNS s.304]`) by a parser robust to contents pages, comparison tables
   and footnotes.
2. **Multilingual retrieval** – questions in English, Hindi, Telugu, Tamil, Kannada, Bengali or
   Marathi; translated to English with IndicTrans2, rewritten in legal terms, searched with dense
   (multilingual-E5) + BM25 retrieval and reranked by a cross-encoder.
3. **Grounded, verified answers** – a local LLM (Mistral 7B via Ollama) writes a five-part answer;
   each cited section is checked against the retrieved law, and the answer is translated back into
   the user's language.
4. **Safe refusal** – a calibrated score threshold plus an LLM relevance check decline questions the
   corpus does not cover, with the message in the user's language.
5. **Document upload with OCR** – PDF, DOCX, TXT and images; scans and photos are read by IndicOCR.
   Everything runs locally: no data leaves the machine.

## Repository layout
```
app/                    FastAPI backend
  api/endpoints.py      /health, /ingest, /upload, /query
  services/             retrieval, reranking, RAG chain, OCR, translation, statute parser
  data/                 Acts (PDF), FAQs; generated indexes are not committed
frontend/               React (Vite) web interface
research/               research paper and experiments (see research/README.md)
streamlit_app.py        optional Streamlit demo
requirements.txt        backend dependencies
requirements-translation.txt   separate environment for the IndicTrans2 worker
```

## Setup
1. **Backend**
   ```bash
   python -m venv venv
   venv\Scripts\activate            # Linux/Mac: source venv/bin/activate
   pip install -r requirements.txt
   copy .env.example .env           # then edit .env
   ```
2. **Local LLM** – install [Ollama](https://ollama.com) and run `ollama pull mistral`.
3. **Translation worker** (Indian-language answers)
   ```bash
   python -m venv translation-env
   translation-env\Scripts\pip install -r requirements-translation.txt
   ```
   Accept the model terms on Hugging Face for `ai4bharat/indictrans2-en-indic-dist-200M` and
   `ai4bharat/indictrans2-indic-en-dist-200M`, and log in with `huggingface-cli login`.
4. **Build the index** (once, or after adding Acts to `app/data/`)
   ```bash
   python research/eval/build_index.py --out app/data/faiss_db_app_v3 --chunking statute ^
     --embedding intfloat/multilingual-e5-small --passage-prefix "passage: " ^
     --exclude "INDIAN EVIDENCE ACT" "the protection of civil.pdf"
   ```
   (or call `POST /api/v1/ingest` with the backend running).
5. **Run**
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   cd frontend && npm install && npm run dev      # http://127.0.0.1:5173
   ```

## Hardware notes
Tested on a laptop with 16 GB RAM and a 4 GB GPU. Mistral 7B needs about 5 GB of free memory;
close heavy applications if Ollama fails to load the model. An answer takes about 1–3 minutes on
such a laptop; refusals take about 10–25 seconds.

## Research
The accompanying IEEE-format paper, *An OCR-Integrated Multilingual Retrieval-Augmented Generation
System for Situational Legal Awareness and Accessible Legal Information*, and all experiment code,
data and results are in [`research/`](research/README.md).

## Authors
Kondasani Sarayu, Kammala Kalyan, Bhumika Damodar Moger, and Dr. U. Pavan Kumar (guide),
Department of CSE (Data Science), Dayananda Sagar University, Bangalore.

## License
For educational and research purposes. Statute texts are public documents of the Government of
India and the Government of Karnataka. Models are used under their own licences (see the model
cards of Mistral 7B, multilingual-E5, mMARCO cross-encoder, IndicTrans2 and IndicOCR).
