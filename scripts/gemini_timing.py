import csv
import os
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_config import EMBEDDING_MODEL_NAME
from scripts.simple_benchmark import QUESTIONS

PDF_PATH = ROOT / "test_pdfs" / "AI_Notes_1MB.pdf"
RESULTS_DIR = ROOT / "results"
SELECTED_QUESTION_NUMBERS = (1, 2, 5, 7, 8)
RUNS_PER_QUESTION = 3
GEMINI_DELAY_SECONDS = 5
RETRIEVAL_K = 8
ANSWER_FIELDS = (
    "row_type",
    "question_number",
    "question",
    "run",
    "run_type",
    "retrieval_time_ms",
    "gemini_time_s",
    "total_time_s",
    "median_total_time_s",
    "max_total_time_s",
    "cold_run_total_time_s",
    "status",
    "error",
)
PROMPT_TEMPLATE = """
You are ChatDocAI.

Answer ONLY using the provided context.

Rules:

1. Use context only.
2. If partial information exists, answer with available information.
3. Translate the answer into {language}.
4. Do not invent facts.
5. If absolutely no information exists,
respond:

"I could not find this information in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
"""


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _step(name, operation):
    print(f"[{_timestamp()}] START {name}", flush=True)
    started = time.perf_counter()
    status = "PASS"
    try:
        result = operation()
    except BaseException:
        status = "FAIL"
        raise
    finally:
        elapsed = time.perf_counter() - started
        print(
            f"[{_timestamp()}] END {name} "
            f"elapsed_s={elapsed:.2f} status={status}",
            flush=True,
        )
    return result, elapsed


def _read_api_key():
    secrets_path = ROOT / ".streamlit" / "secrets.toml"
    try:
        secrets = tomllib.loads(secrets_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise SystemExit(
            "GOOGLE_API_KEY is missing: add it to .streamlit/secrets.toml."
        ) from None
    except (OSError, tomllib.TOMLDecodeError):
        raise SystemExit(
            "Could not read .streamlit/secrets.toml; check its TOML syntax."
        ) from None

    api_key = secrets.get("GOOGLE_API_KEY")
    if not isinstance(api_key, str) or not api_key.strip():
        raise SystemExit(
            "GOOGLE_API_KEY is missing: add it to .streamlit/secrets.toml."
        )

    api_key = api_key.strip()
    lowered_key = api_key.lower()
    placeholders = (
        "paste_your_key_here",
        "your_api_key",
        "your_google_api_key",
        "your-key",
        "placeholder",
        "changeme",
        "replace",
        "example",
    )
    if (
        any(placeholder in lowered_key for placeholder in placeholders)
        or (api_key.startswith("<") and api_key.endswith(">"))
    ):
        raise SystemExit(
            "GOOGLE_API_KEY is a placeholder; replace it in .streamlit/secrets.toml."
        )
    return api_key


def _safe_error(error, api_key):
    message = f"{type(error).__name__}: {error}"
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    return message.replace("\n", " ").strip()


def _status_code(error):
    candidates = (
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
        getattr(error, "code", None),
    )
    for candidate in candidates:
        if callable(candidate):
            try:
                candidate = candidate()
            except Exception:
                continue
        if candidate == 429 or str(candidate) == "429":
            return 429
    if "429" in str(error):
        return 429
    return None


def _append_row(filename, fields, row):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / filename
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        output.flush()
        os.fsync(output.fileno())


def _initialize_csv(filename, fields):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / filename).open("w", newline="", encoding="utf-8") as output:
        csv.DictWriter(output, fieldnames=fields, extrasaction="ignore").writeheader()
        output.flush()
        os.fsync(output.fileno())


def _split_documents(documents, splitter_type):
    splitter = splitter_type(chunk_size=800, chunk_overlap=100)
    return [
        document
        for document in splitter.split_documents(documents)
        if document.page_content.strip()
    ]


def _retrieve(vectorstore, query):
    results = vectorstore.similarity_search_with_score(query, k=RETRIEVAL_K)
    return [
        (document, score)
        for document, score in results
        if document.page_content.strip()
    ]


def _run_answer_timing(vectorstore, chain, api_key):
    selected_questions = [
        (number, QUESTIONS[number - 1][0])
        for number in SELECTED_QUESTION_NUMBERS
    ]
    _initialize_csv("gemini_timing.csv", ANSWER_FIELDS)
    total_planned_calls = len(selected_questions) * RUNS_PER_QUESTION
    gemini_calls = 0
    total_times = []
    cold_run_total = ""

    for question_number, question in selected_questions:
        for run_number in range(1, RUNS_PER_QUESTION + 1):
            row = {
                "row_type": "run",
                "question_number": question_number,
                "question": question,
                "run": run_number,
                "run_type": "NOT_CALLED",
                "gemini_time_s": "",
                "status": "PASS",
            }
            total_started = time.perf_counter()
            try:
                retrieved, retrieval_seconds = _step(
                    f"retrieve question {question_number} run {run_number}",
                    lambda: _retrieve(vectorstore, question),
                )
                row["retrieval_time_ms"] = retrieval_seconds * 1000
                context = "\n\n".join(
                    document.page_content for document, _score in retrieved
                )
                values = {
                    "context": context,
                    "question": question,
                    "language": "English",
                }
                row["run_type"] = "COLD" if gemini_calls == 0 else "WARM"
                gemini_started = time.perf_counter()
                try:
                    _response, row["gemini_time_s"] = _step(
                        f"Gemini question {question_number} run {run_number}",
                        lambda: chain.invoke(values),
                    )
                except Exception as error:
                    row["gemini_time_s"] = time.perf_counter() - gemini_started
                    row["status"] = (
                        "RATE_LIMIT" if _status_code(error) == 429 else "FAIL"
                    )
                    row["error"] = _safe_error(error, api_key)
                gemini_calls += 1
            except Exception as error:
                row["status"] = "FAIL"
                row["error"] = _safe_error(error, api_key)

            row["total_time_s"] = time.perf_counter() - total_started
            if row["gemini_time_s"] != "":
                total_times.append(float(row["total_time_s"]))
            if row["run_type"] == "COLD":
                cold_run_total = row["total_time_s"]
            _append_row("gemini_timing.csv", ANSWER_FIELDS, row)
            if (
                row["run_type"] in ("COLD", "WARM")
                and gemini_calls < total_planned_calls
            ):
                _step(
                    f"wait {GEMINI_DELAY_SECONDS}s before next Gemini call",
                    lambda: time.sleep(GEMINI_DELAY_SECONDS),
                )

    median_total = median(total_times) if total_times else ""
    max_total = max(total_times) if total_times else ""
    summary = {
        "row_type": "summary",
        "question": "Summary of Gemini calls",
        "median_total_time_s": median_total,
        "max_total_time_s": max_total,
        "cold_run_total_time_s": cold_run_total,
        "status": "PASS" if gemini_calls == total_planned_calls else "PARTIAL",
    }
    _append_row("gemini_timing.csv", ANSWER_FIELDS, summary)
    print(
        f"[{_timestamp()}] COLD RUN total_s={cold_run_total}",
        flush=True,
    )
    print(
        f"[{_timestamp()}] TOTAL median_s={median_total} max_s={max_total}",
        flush=True,
    )


def main():
    api_key = _read_api_key()
    import faiss  # noqa: F401
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    embeddings, _model_load_time = _step(
        "load embeddings model",
        lambda: HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"local_files_only": True},
        ),
    )
    _warmup_vectors, _cold_embedding_time = _step(
        "cold embedding warm-up",
        lambda: embeddings.embed_documents(["Warm-up embedding for benchmark timing."]),
    )
    documents, _load_time = _step(
        f"load {PDF_PATH.name}", lambda: PyPDFLoader(str(PDF_PATH)).load()
    )
    chunks, _split_time = _step(
        f"split {PDF_PATH.name}",
        lambda: _split_documents(documents, RecursiveCharacterTextSplitter),
    )
    if not chunks:
        raise SystemExit(f"No text chunks were extracted from {PDF_PATH}.")
    vectorstore, _index_time = _step(
        f"embed+FAISS {PDF_PATH.name}",
        lambda: FAISS.from_documents(chunks, embeddings),
    )

    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)
    parser = StrOutputParser()
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.2,
        )
    except Exception as error:
        raise SystemExit(_safe_error(error, api_key)) from None
    chain = prompt | llm | parser

    _step("answer-time tests", lambda: _run_answer_timing(vectorstore, chain, api_key))


if __name__ == "__main__":
    main()
