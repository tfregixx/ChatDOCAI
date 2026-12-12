# 🤖 ChatDocAI – AI Document Assistant (RAG | Gemini | LangChain)

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://chatdocc.streamlit.app/)
[![GitHub Repository](https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github)](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-Framework-00A67E?style=for-the-badge)
![Gemini](https://img.shields.io/badge/Google-Gemini%202.5%20Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)
![RAG](https://img.shields.io/badge/RAG-Retrieval%20Augmented%20Generation-success?style=for-the-badge)
![FAISS](https://img.shields.io/badge/Vector%20Database-FAISS-purple?style=for-the-badge)
![UI](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Embeddings](https://img.shields.io/badge/Embeddings-Sentence%20Transformers-yellow?style=for-the-badge)
![Documents](https://img.shields.io/badge/Documents-PDF%20%7C%20TXT-blue?style=for-the-badge)
![Quiz](https://img.shields.io/badge/Quiz-MCQ%20Generator-orange?style=for-the-badge)
![Language](https://img.shields.io/badge/Language-Multilingual-red?style=for-the-badge)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit%20Cloud-FF4B4B?style=for-the-badge)

![Hit@3](https://img.shields.io/badge/Retrieval%20Hit%20Rate%20%40%203-90%25-brightgreen?style=for-the-badge)
![Answer time](https://img.shields.io/badge/Median%20Gemini%20Call-1.46%20s-brightgreen?style=for-the-badge)
![Retrieval](https://img.shields.io/badge/Retrieval%20Latency-~30%20ms-brightgreen?style=for-the-badge)

🚀 Upload Documents → Ask Questions → Generate Quizzes → Get AI-Powered Answers

---

## 📖 Overview

ChatDocAI is a **GenAI-powered Document Assistant** built using **Retrieval-Augmented Generation (RAG)** that lets users upload PDF and TXT documents and interact with them in natural language.

It combines **Google Gemini 2.5 Flash**, **LangChain**, **FAISS vector search** and **Sentence Transformer embeddings** to give context-aware answers grounded in the uploaded documents, and shows the retrieved source passages next to every answer.

---

## 🎯 Problem

Users often struggle to find important information inside long documents. Keyword search cannot understand meaning and frequently misses relevant passages buried in lengthy content.

---

## 💡 Solution

ChatDocAI implements a complete RAG pipeline that:

- Extracts text from uploaded documents
- Splits it into overlapping chunks (800 characters, 100 overlap)
- Generates semantic embeddings
- Stores the vectors in a FAISS index
- Retrieves the most relevant chunks through similarity search
- Generates grounded answers with Gemini and displays the source context

---

## 📊 Results at a Glance

All numbers below were measured with the scripts in this repository (see [Performance & Evaluation](#-performance--evaluation) for the method and limits).

| Metric | Result |
|---|---|
| Retrieval Precision@1 (top result relevant) | **80%** (8 of 10 questions) |
| Retrieval Hit Rate @3 / @5 | **90%** / **100%** |
| Retrieval latency per query | **23–35 ms** (median ≈ 30 ms) |
| Gemini API call time (45 calls) | median **1.46 s**, p95 ≈ 2.63 s, max 4.83 s |
| Indexing speed | **~16 chunks/s** (500 pages = 1,500 chunks in **94.7 s**, single CPU thread) |
| Largest document tested | **500 pages** (1,500 chunks) |
| File sizes ingested | **1 MB to 100 MB** (6 PDFs, all passed) |
| Embedding model size | **~470 MB** (down from ~1.1 GB, about **58% smaller**) |

---

## ✨ Features

### 📂 Smart Document Processing
- Upload PDF documents
- Upload TXT files
- Multi-document support
- Automatic content extraction

### 💬 AI-Powered Chat
- ChatGPT-style conversation interface
- Context-aware responses
- Grounded document answers
- Real-time interaction

### 🧠 Retrieval-Augmented Generation (RAG)
- Semantic similarity search
- Embedding-based retrieval
- Top-K contextual search
- FAISS vector indexing

### 🌐 Multilingual Support
- English
- Tamil
- Hindi
- Spanish
- French

### 🎯 AI Quiz Generator
- Generate MCQs from uploaded documents
- Learning-focused assessments
- Instant knowledge testing

### 📄 Source Transparency
- Displays retrieved context (source text, file and page)
- Improves explainability
- Supports answer verification

### 🛡️ Reliability
- Clear error messages for an invalid or missing API key (401), a rejected model name (400) and rate limits (429)
- API key read from Streamlit secrets, never hard-coded
- Clear message when no text can be extracted from a file or no relevant context is found

---

## 🌐 Live Demo

### 🚀 Streamlit Application
[https://chatdocc.streamlit.app/](https://chatdocc.streamlit.app/)

### 💻 GitHub Repository
[https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-)

---

## 🛠️ Technologies Used

### Frontend
- Streamlit
- HTML
- CSS

### Backend & AI
- LangChain
- Google Gemini 2.5 Flash
- Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2`)

### Vector Database
- FAISS

### Document Processing
- PyPDF
- TextLoader

### Programming Language
- Python

### Version Control
- Git
- GitHub

---

## 🧠 Architecture

```mermaid
flowchart TD
    A[Upload Documents] --> B[Document Parsing]
    B --> C[Text Extraction]
    C --> D[Text Chunking]
    D --> E[Generate Embeddings]
    E --> F[(FAISS Vector Store)]

    G[User Question] --> H[Semantic Retrieval]
    H --> F
    H --> I[Relevant Context]
    I --> J[Google Gemini 2.5 Flash]
    J --> K[Generated Answer]
    K --> L[Source Context Display]
```

---

## 🎥 Demo

[▶️ Watch Demo](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-/blob/main/demo.webm)

### 🌐 Live Application
[https://chatdocc.streamlit.app/](https://chatdocc.streamlit.app/)

✨ Upload documents → Ask questions → Get AI-powered answers

---

## 🖼️ Screenshots

### 📂 Upload Documents
> Upload PDFs and start querying instantly

[![Upload UI](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-/raw/main/upload.png)](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-/blob/main/upload.png)

---

### 💬 Chat Interface
> Ask questions and get AI-powered answers

[![Chat UI](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-/raw/main/chat.png)](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-/blob/main/chat.png)

---

### 🤖 AI Generated Response
> Context-aware answers with document grounding

[![AI Output](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-/raw/main/response.png)](https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-/blob/main/response.png)

---

## 📈 Performance & Evaluation

Benchmarks were run in **December 2026**.

**Test environment:** GitHub Codespace (about 8 GB RAM), CPU only, one CPU thread (`OMP_NUM_THREADS=1`). Embedding model `paraphrase-multilingual-MiniLM-L12-v2`, chunk size 800 / overlap 100, FAISS index, Gemini 2.5 Flash. Timings are **warm** (the model was loaded and warmed up first). The embedding model takes about 10–13 s to load once per session.

### 🎯 Retrieval accuracy (10-question test set)

The test document is a 3-page set of machine-learning notes (8 chunks). Each question has expected keywords taken from the passage that answers it. A question is a **hit @k** if any expected keyword appears in the text of the top-k retrieved chunks.

| Metric | Result |
|---|---|
| **Precision@1** (the top chunk is relevant; equals hit rate @1) | **80%** (8 / 10) |
| **Hit rate @3** | **90%** (9 / 10) |
| **Hit rate @5** | **100%** (10 / 10) |
| Median retrieval time (per question) | 25–35 ms |

| # | Question (short) | Retrieval (ms) | Hit@1 | Hit@3 | Hit@5 |
|---|---|---:|:-:|:-:|:-:|
| 1 | AI vs ML vs Deep Learning | 34.8 | ✅ | ✅ | ✅ |
| 2 | Three types of machine learning | 28.3 | ✅ | ✅ | ✅ |
| 3 | Classification vs regression examples | 28.2 | ✅ | ✅ | ✅ |
| 4 | Machine learning workflow steps | 30.1 | ✅ | ✅ | ✅ |
| 5 | Overfitting vs underfitting | 29.6 | ✅ | ✅ | ✅ |
| 6 | Bias-variance trade-off | 25.0 | ❌ | ❌ | ✅ |
| 7 | Precision, recall, F1 | 31.5 | ✅ | ✅ | ✅ |
| 8 | How a neural network learns | 33.4 | ✅ | ✅ | ✅ |
| 9 | Best architecture per data type | 29.7 | ✅ | ✅ | ✅ |
| 10 | Ethical issues and challenges | 26.1 | ❌ | ✅ | ✅ |

> **How to read this:** the document has only 8 chunks, so hit rate @5 is a lenient measure. Precision@1 and hit rate @3 are the more meaningful numbers. This is a small, self-written test set on one short document.

### ⚡ Indexing speed and retrieval at scale

Generated text PDFs of increasing length (synthetic text on machine-learning topics):

| Document | Characters | Chunks | Total index time | Speed | Retrieval per query |
|---|---:|---:|---:|---:|---:|
| 50 pages | 85,189 | 150 | 17.99 s | 8.6 chunks/s | 28.7 ms |
| 200 pages | 341,330 | 600 | 41.66 s | 14.7 chunks/s | 23.3 ms |
| 500 pages | 854,004 | 1,500 | 94.73 s | 16.1 chunks/s | 23.3 ms |

- Indexing time grows roughly in line with size (about 0.19 s per page, after a few seconds of fixed start-up cost).
- Retrieval stays at about 23–29 ms while the index grows tenfold.
- Highest process memory reached: 1.46 GB → 1.76 GB across the run (a process-wide peak, not a per-file figure).

### 🤖 Gemini API response time

**45 calls** (5 questions × 3 repeats × 3 runs, 5 s apart) with the real RAG prompt and `gemini-2.5-flash`:

| Measure | Time |
|---|---:|
| Median | **1.46 s** |
| Average | 1.60 s |
| p95 (approx.) | 2.63 s |
| Fastest / slowest | 0.72 s / 4.83 s |
| Calls under 3 s | 43 of 45 |
| Retrieval added before each call | 30–60 ms |

End to end (retrieve + generate) a question takes about **1.5 s**. This measures the answer step only, from the Codespace, and does not include file upload, indexing or browser rendering.

### 📁 File-size ingestion

Six PDFs from 1 MB to 100 MB were uploaded and indexed. Their text is identical (3 pages, 4,584 characters, 8 chunks); the extra size is a hidden binary attachment, so this tests large-file handling, not long documents.

| File size | Pages | Chunks | Total time | Status |
|---:|---:|---:|---:|:-:|
| 1.0 MB | 3 | 8 | 0.80 s | ✅ |
| 5.0 MB | 3 | 8 | 0.58 s | ✅ |
| 18.1 MB | 3 | 8 | 0.94 s | ✅ |
| 20.0 MB | 3 | 8 | 0.61 s | ✅ |
| 50.0 MB | 3 | 8 | 0.58 s | ✅ |
| 100.0 MB | 3 | 8 | 0.62 s | ✅ |

### 📦 Model size

The embedding model was changed from `paraphrase-multilingual-mpnet-base-v2` (~1.1 GB) to `paraphrase-multilingual-MiniLM-L12-v2` (~470 MB), about **58% smaller**, to reduce download size and memory use for deployment. All accuracy and speed figures above were measured with the MiniLM model; the larger model was not benchmarked for comparison.

---

## 🧪 Testing

| Test | What it checks | Script |
|---|---|---|
| Retrieval accuracy | Precision@1 and hit rate @3 / @5 on 10 questions, retrieval time (median of 5 runs per question) | `scripts/simple_benchmark.py` |
| File-size ingestion | Six PDFs, 1 MB to 100 MB: load, split, embed, index, peak memory | `scripts/simple_benchmark.py` |
| Long documents | 50, 200 and 500 page PDFs: chunks, indexing time, chunks per second, retrieval time | `scripts/long_test.py` |
| Gemini response time | 45 timed calls with the app's RAG prompt, 5 s apart, rate-limit errors recorded | `scripts/gemini_timing.py` |
| Pipeline smoke test | Load → split → embed → FAISS → retrieve works end to end | `scripts/pipeline_test.py` |
| Retrieval check | Same pipeline on every test file | `test_retrieval.py` |
| Error handling | 401 (invalid key), 400 (bad model name) and 429 (rate limit) show friendly messages (checked with mocked errors) | `app.py` |
| App start-up | Streamlit starts and returns HTTP 200 with no traceback | manual |
| Static checks | Python syntax compiled for the app and scripts | `python -m py_compile` |

Results are written to CSV files in `results/` (not committed).

---

## 🔁 Reproduce the Benchmarks

```bash
# 1. Install app and benchmark dependencies
pip install -r requirements.txt -r requirements-dev.txt

# 2. Download the embedding model once (resumable)
bash scripts/download_model.sh

# 3. Add your Gemini key to .streamlit/secrets.toml (see Installation)

# 4. Retrieval accuracy + file-size ingestion
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
  python -W ignore -u scripts/simple_benchmark.py

# 5. Long-document test (put your PDFs in test_pdfs_long/)
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
  python -W ignore -u scripts/long_test.py

# 6. Gemini response time (uses your API quota)
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
  python -u scripts/gemini_timing.py
```

The test PDFs (`test_pdfs/`, `test_pdfs_long/`) and results (`results/`) are git-ignored. Run the benchmarks one at a time; they load the embedding model and need several GB of free memory.

---

## ⚠️ Limitations

Honest notes on what these numbers do and do not show:

- Accuracy is measured on **one short document and 10 questions** with keyword-based relevance. It is a sanity check, not a general accuracy claim.
- Long-document PDFs are **generated test text**, not real books or papers.
- The large-file test used **padded PDFs**, so it measures file handling, not text volume.
- Timings are from a **Codespace on a single CPU thread**. The hosted app runs on Streamlit Community Cloud, whose resources are limited and can differ.
- Answer quality (is Gemini's final answer correct?) has **not been graded yet**; only retrieval was scored.
- No concurrency or real-user load testing has been done.

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/tfregixx/ChatDocAI-RAG-based-AI-Document-Assistant-.git
cd ChatDocAI-RAG-based-AI-Document-Assistant-
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure your Gemini API key. Create the file `.streamlit/secrets.toml` with exactly one line:

```toml
GOOGLE_API_KEY = "YOUR_GEMINI_API_KEY"
```

Get a key at [Google AI Studio](https://aistudio.google.com/apikey). Never commit this file (it is listed in `.gitignore`).

4. Run the application:

```bash
streamlit run app.py
```

5. Open in your browser: [http://localhost:8501](http://localhost:8501)

---

## 📦 Requirements

`requirements.txt`

- streamlit
- langchain
- langchain-community
- langchain-google-genai
- faiss-cpu
- sentence-transformers
- pypdf
- scikit-learn

`requirements-dev.txt` (benchmarks only): the above plus `psutil`.

---

## 🗂️ Project Structure

```
ChatDocAI/
├── app.py                  # Streamlit app (upload, chat, quiz, source context)
├── agent.py
├── model_config.py         # Embedding model name (single source of truth)
├── model_cache.py          # Checks the model is fully cached before use
├── benchmark.py            # Full benchmark suite
├── test_retrieval.py       # Retrieval check across test files
├── scripts/
│   ├── download_model.sh   # Resumable model download
│   ├── run_benchmark.sh    # Runs the benchmark offline
│   ├── pipeline_test.py    # End-to-end smoke test
│   ├── simple_benchmark.py # Retrieval accuracy + file-size ingestion
│   ├── long_test.py        # 50 / 200 / 500 page indexing test
│   └── gemini_timing.py    # Gemini response-time test
├── .streamlit/config.toml  # Upload limit (200 MB)
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
└── README.md
```

---

## 📊 Key Insights

- ✅ RAG gives context-aware answers grounded in the uploaded document
- ✅ Semantic search ranked the correct passage first for 8 of 10 questions and in the top 3 for 9 of 10
- ✅ FAISS retrieval stays near 23–35 ms as the index grows from 150 to 1,500 chunks
- ✅ Indexing, not search or Gemini, is the slowest step for long documents
- ✅ Gemini answers in about 1.5 s per question (median 1.46 s)
- ✅ Showing source context makes answers easy to verify

---

## 🏗️ System Workflow

- 📄 Document ingestion
- ✂️ Text chunking
- 🧠 Embedding generation
- 📊 FAISS indexing
- 🔍 Semantic retrieval
- 🤖 Gemini response generation
- 📄 Source evidence display

---

## 🧠 Advanced Capabilities

- ✅ RAG pipeline built from scratch
- ✅ Semantic search
- ✅ Vector similarity retrieval
- ✅ Multi-document querying
- ✅ AI quiz generation
- ✅ Multilingual responses
- ✅ Source-grounded answers
- ✅ Measured retrieval accuracy, latency and capacity

---

## 🔮 Future Work

- 📝 Grade final answer quality (correct / partly correct / wrong) on a larger question set
- 🌐 Benchmark the deployed app and test concurrent users
- 💾 Cache the FAISS index per document to skip re-indexing
- 🔥 Conversational memory
- 📊 Citation-based responses
- 🧠 Multi-document reasoning
- 📄 Automated summarization
- 🎤 Voice-based interaction
- 🤖 Agentic AI workflows
- 📚 Knowledge graph integration

---

## 💡 Learnings

- Built a complete RAG pipeline from scratch
- Implemented semantic search with sentence embeddings and FAISS
- Integrated the Google Gemini API and handled its error cases
- Measured retrieval accuracy, latency, indexing speed and API response time instead of assuming them
- Reduced the embedding model size by about 58% for deployment
- Debugged real issues: invalid credentials, a malformed model name, an incomplete model cache and empty retrieval context

---

## 📌 Author

### Preethi Regina S D

- AI Engineer | Generative AI | RAG Developer
- 🔗 LinkedIn: [https://www.linkedin.com/in/regina2022/](https://www.linkedin.com/in/regina2022/)
- 💻 GitHub: [https://github.com/tfregixx](https://github.com/tfregixx)

---

## ⭐ Support

If you found this project useful:

- 🌟 Star the repository
- 🍴 Fork the project
- 🚀 Share it with others
- 💡 Contribute to future improvements

---

Made with ❤️ using Gemini, LangChain, FAISS & Streamlit
