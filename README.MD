# ⚖️ KYR – Know Your Rights (Legal AI Assistant)

KYR (Know Your Rights) is an AI-powered legal assistant designed to simplify access to legal information.
It uses a **Retrieval-Augmented Generation (RAG)** approach to provide accurate, context-based answers from legal documents.

---

## 🚀 Features

* 🔍 **Legal Q&A System** – Ask questions and get answers from verified legal documents
* 📚 **Knowledge Base** – Supports PDFs of legal acts (Consumer Protection, Property Rights, etc.)
* 🤖 **RAG Pipeline** – Combines document retrieval with AI-generated responses
* 🌐 **FastAPI Backend** – High-performance API for handling requests
* 🗣️ **Multi-language Support (Planned)**
* 🔊 **Voice Support (Planned)**
* ⚖️ **Regulatory Evidence Section** – Displays legal references (NDCTR, NPRD, ICMR, WHO)

---

## 🏗️ Project Structure

```
KYR/
│── backend/
│   ├── main.py
│   ├── rag/
│   ├── models/
│   ├── utils/
│   └── requirements.txt
│
│── frontend/
│   ├── index.html
│   ├── styles/
│   └── scripts/
│
│── data/
│   ├── legal_pdfs/
│
│── README.md
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/kyr-project.git
cd kyr-project
```

### 2️⃣ Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r backend/requirements.txt
```

---

## ▶️ Running the Project

### Start Backend (FastAPI)

```bash
cd backend
uvicorn main:app --reload
```

### API will run at:

```
http://127.0.0.1:8000
```

### Swagger Docs:

```
http://127.0.0.1:8000/docs
```

---

## 🧠 How It Works (RAG)

1. 📄 Legal PDFs are loaded into the system
2. ✂️ Text is split into chunks
3. 🔢 Embeddings are generated
4. 🗄️ Stored in a Vector Database (Chroma/Qdrant/FAISS)
5. ❓ User query → relevant chunks retrieved
6. 🤖 AI generates final answer using context

---

## 🛠️ Tech Stack

* **Backend:** FastAPI
* **AI/ML:** LangChain, Transformers, Sentence Transformers
* **Vector DB:** Chroma / Qdrant / FAISS
* **Frontend:** HTML, CSS, JavaScript
* **Other:** Python, REST APIs

---

## 📂 Supported Legal Areas

* Consumer Protection Laws
* Property Rights
* Regulatory Guidelines
* Medical & Ethical Policies

---

## 🔐 Future Enhancements

* 🌍 Multi-language legal support
* 🎙️ Speech-to-text & text-to-speech
* 📱 Mobile-friendly UI
* 🧾 Case-based reasoning
* 📊 User learning dashboard

---

## 🤝 Contributing

Contributions are welcome!
Feel free to fork the repo and submit a pull request.

---

## 📜 License

This project is for educational and research purposes.

---

## 👨‍💻 Author

**Kalyan (KYR Project Developer)**
Building AI solutions to make legal knowledge accessible to everyone.

---

## ⚠️ Disclaimer

This system provides informational assistance only and should not be considered as professional legal advice.
Always consult a qualified legal expert for official guidance.
