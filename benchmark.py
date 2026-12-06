import csv
import argparse
import faulthandler
import json
import math
import os
import statistics
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import psutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model_config import EMBEDDING_MODEL_NAME
from model_cache import missing_model_files

try:
    import tomllib
except ImportError:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parent
CAPACITY_DIR = ROOT / "test_pdfs"
VOLUME_DIR = ROOT / "test_pdfs_long"
RESULTS_DIR = ROOT / "results"
CAPACITY_NAMES = (
    "AI_Notes_1MB.pdf",
    "AI_Notes_5MB.pdf",
    "AI_Notes_10MB.pdf",
    "AI_Notes_20MB.pdf",
    "AI_Notes_50MB.pdf",
    "AI_Notes_100MB.pdf",
)
OLD_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
CURRENT_MODEL = EMBEDDING_MODEL_NAME
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
RETRIEVAL_K = 8
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_DELAY_SECONDS = 5
STAGE_TIMEOUT_SECONDS = 180

QUESTIONS = (
    (
        "What is the difference between AI, Machine Learning and Deep Learning?",
        ("subset of AI", "multi-layer neural networks", "Deep Learning"),
    ),
    (
        "What are the three types of machine learning, and how does each learn?",
        ("Reinforcement Learning", "Supervised Learning", "Unsupervised Learning"),
    ),
    (
        "Give two examples each of classification and regression problems.",
        ("Classification", "Regression", "spam", "house price"),
    ),
    (
        "What are the steps in the machine learning workflow?",
        ("Define the problem", "Collect and clean data", "Deploy"),
    ),
    (
        "What is the difference between overfitting and underfitting, and how do you fix each?",
        ("Underfitting", "Overfitting", "Regularisation"),
    ),
    (
        "Explain the bias-variance trade-off.",
        ("Bias-variance", "high bias", "high variance"),
    ),
    (
        "Define precision, recall and F1-score. When is accuracy a misleading metric?",
        ("Precision", "Recall", "F1"),
    ),
    (
        "How does a neural network learn? Describe the forward pass, loss, backpropagation and the gradient descent update.",
        ("backpropagation", "gradient descent", "forward pass"),
    ),
    (
        "Which architecture is best for images, for sequences and for language, and why?",
        ("CNN", "Transformer", "RNN"),
    ),
    (
        "What ethical issues and challenges does the document list for AI?",
        ("Ethics", "bias and fairness", "hallucination"),
    ),
)

CAPACITY_FIELDS = (
    "file",
    "file_size_mb",
    "pages",
    "characters",
    "chunks",
    "load_time_s",
    "split_time_s",
    "embedding_faiss_time_s",
    "total_indexing_time_s",
    "peak_memory_mb",
    "status",
    "error",
)
VOLUME_FIELDS = CAPACITY_FIELDS
RESPONSE_FIELDS = (
    "row_type",
    "file",
    "question",
    "run",
    "retrieval_time_ms",
    "gemini_answer_time_s",
    "total_time_s",
    "status",
    "error",
    "median_retrieval_time_ms",
    "p95_retrieval_time_ms",
    "median_gemini_answer_time_s",
    "p95_gemini_answer_time_s",
    "median_total_time_s",
    "p95_total_time_s",
)
ACCURACY_FIELDS = (
    "row_type",
    "question_number",
    "question",
    "expected_keywords",
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "hit_rate_at_1",
    "hit_rate_at_3",
    "hit_rate_at_5",
    "status",
    "error",
)
MODEL_FIELDS = (
    "model",
    "model_load_time_s",
    "indexing_time_s",
    "peak_memory_mb",
    "hit_rate_at_1",
    "hit_rate_at_3",
    "hit_rate_at_5",
    "status",
    "error",
)


def _toml_module():
    try:
        return tomllib
    except NameError:
        import tomli

        return tomli


def read_api_key():
    secrets_path = ROOT / ".streamlit" / "secrets.toml"
    if not secrets_path.is_file():
        return "missing", None

    try:
        secrets = _toml_module().loads(secrets_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "missing", None

    value = secrets.get("GOOGLE_API_KEY")
    if not isinstance(value, str) or not value.strip():
        return "missing", None

    value = value.strip()
    lowered = value.lower()
    placeholders = (
        "paste_your_key_here",
        "your_api_key",
        "your-key",
        "placeholder",
        "changeme",
        "replace",
        "example",
    )
    if any(token in lowered for token in placeholders) or (
        value.startswith("<") and value.endswith(">")
    ):
        return "placeholder", None
    return "configured", value


def _safe_error(error, api_key=None):
    message = f"{type(error).__name__}: {error}"
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    return message.replace("\n", " ").strip()


class StageTimeout(TimeoutError):
    pass


def _model_is_cached(model_name):
    return not missing_model_files(model_name)


def _load_local_embeddings(model_name):
    if not _model_is_cached(model_name):
        raise FileNotFoundError("model not downloaded")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"local_files_only": True},
    )


def _error_status(error):
    return "TIMEOUT" if isinstance(error, StageTimeout) else "FAIL"


def _run_stage(name, operation):
    started = time.perf_counter()
    print(
        f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
        f"stage={name} start",
        flush=True,
    )
    is_main_thread = threading.current_thread() is threading.main_thread()
    status = "PASS"
    alarm_started = False
    try:
        if is_main_thread:
            faulthandler.cancel_dump_traceback_later()

            def timeout_handler(_signum, _frame):
                elapsed = time.perf_counter() - started
                remaining = STAGE_TIMEOUT_SECONDS - elapsed
                if remaining <= 0:
                    faulthandler.dump_traceback(file=sys.stderr)
                    raise StageTimeout(
                        f"TIMEOUT: {name} exceeded "
                        f"{STAGE_TIMEOUT_SECONDS} seconds"
                    )
                faulthandler.dump_traceback(file=sys.stderr)
                signal.setitimer(signal.ITIMER_REAL, min(60, remaining))

            signal.signal(signal.SIGALRM, timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, min(60, STAGE_TIMEOUT_SECONDS))
            alarm_started = True
        return operation()
    except StageTimeout:
        status = "TIMEOUT"
        raise
    except BaseException:
        status = "FAIL"
        raise
    finally:
        if alarm_started:
            signal.setitimer(signal.ITIMER_REAL, 0)
            faulthandler.dump_traceback_later(60, repeat=True, file=sys.stderr)
        elapsed = time.perf_counter() - started
        print(
            f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] "
            f"stage={name} end elapsed_s={elapsed:.2f} status={status}",
            flush=True,
        )


def _initialize_csv(name, fields):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / name).open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()


def _append_csv(name, fields, row):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        output.flush()
        os.fsync(output.fileno())


def _write_csv(name, fields, rows):
    _initialize_csv(name, fields)
    for row in rows:
        _append_csv(name, fields, row)


class PeakMemory:
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.peak = 0
        self.running = False
        self.thread = None

    def _sample(self):
        while self.running:
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                pass
            time.sleep(0.05)

    def __enter__(self):
        self.running = True
        self._sample()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.running = False
        self.thread.join()
        self.peak = max(self.peak, self.process.memory_info().rss)

    @property
    def megabytes(self):
        return self.peak / (1024 * 1024)


def _split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return [
        chunk
        for chunk in splitter.split_documents(documents)
        if chunk.page_content.strip()
    ]


def _retrieve(vectorstore, question, k=RETRIEVAL_K):
    return [
        doc
        for doc in vectorstore.similarity_search(question, k=k)
        if doc.page_content.strip()
    ]


def _gemini_prompt(question, documents):
    context = "\n\n".join(doc.page_content for doc in documents)
    return (
        "Answer ONLY using the provided context. Do not invent facts.\n\n"
        f"Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    )


def _hit_rates(vectorstore, output_file=None):
    hits = {1: 0, 3: 0, 5: 0}
    details = []
    for question_number, (question, keywords) in enumerate(QUESTIONS, start=1):
        row = {
            "row_type": "question",
            "question_number": question_number,
            "question": question,
            "expected_keywords": " | ".join(keywords),
            "status": "PASS",
        }
        try:
            retrieved = _run_stage(
                "retrieve",
                lambda: _retrieve(vectorstore, question, k=RETRIEVAL_K),
            )
            for k in (1, 3, 5):
                combined = "\n".join(
                    doc.page_content for doc in retrieved[:k]
                ).lower()
                hit = any(keyword.lower() in combined for keyword in keywords)
                row[f"hit_at_{k}"] = int(hit)
                hits[k] += int(hit)
        except Exception as error:
            row["status"] = _error_status(error)
            row["error"] = _safe_error(error)
        details.append(row)
        if output_file:
            _append_csv(output_file, ACCURACY_FIELDS, row)

    totals = {
        "row_type": "total",
        "question_number": "",
        "question": "Hit rate across 10 questions",
        "expected_keywords": "",
        "status": (
            "PASS" if all(row["status"] == "PASS" for row in details) else "PARTIAL"
        ),
    }
    for k in (1, 3, 5):
        totals[f"hit_at_{k}"] = ""
        totals[f"hit_rate_at_{k}"] = hits[k] / len(QUESTIONS)
    if output_file:
        _append_csv(output_file, ACCURACY_FIELDS, totals)
    return details, totals


def _capacity_row(path, embeddings):
    memory = PeakMemory()
    row = {field: "" for field in CAPACITY_FIELDS}
    row["file"] = path.name
    if path.is_file():
        row["file_size_mb"] = path.stat().st_size / (1024 * 1024)
    stage = "load"
    with memory:
        try:
            if not path.is_file():
                raise FileNotFoundError(f"PDF not found: {path}")

            started = time.perf_counter()
            documents = _run_stage(
                "load",
                lambda: PyPDFLoader(str(path)).load(),
            )
            row["load_time_s"] = time.perf_counter() - started
            row["pages"] = len(documents)
            row["characters"] = sum(
                len(doc.page_content.strip()) for doc in documents
            )

            stage = "split"
            started = time.perf_counter()
            chunks = _run_stage("split", lambda: _split_documents(documents))
            row["split_time_s"] = time.perf_counter() - started
            row["chunks"] = len(chunks)
            if not chunks:
                raise ValueError("No text chunks were extracted from the PDF")

            stage = "embed"
            started = time.perf_counter()
            vectors = _run_stage(
                "embed",
                lambda: embeddings.embed_documents(
                    [chunk.page_content for chunk in chunks]
                ),
            )
            embedding_time = time.perf_counter() - started

            stage = "FAISS"
            started = time.perf_counter()
            vectorstore = _run_stage(
                "FAISS",
                lambda: FAISS.from_embeddings(
                    list(zip(
                        [chunk.page_content for chunk in chunks],
                        vectors,
                    )),
                    embeddings,
                    metadatas=[chunk.metadata for chunk in chunks],
                ),
            )
            row["embedding_faiss_time_s"] = (
                embedding_time + time.perf_counter() - started
            )
            row["total_indexing_time_s"] = (
                float(row["load_time_s"])
                + float(row["split_time_s"])
                + float(row["embedding_faiss_time_s"])
            )
            row["status"] = "PASS"
            return row, vectorstore
        except Exception as error:
            row["status"] = _error_status(error)
            row["error"] = f"{stage}: {_safe_error(error)}"
            return row, None
        finally:
            row["peak_memory_mb"] = memory.megabytes


def _write_capacity_table(paths, embeddings, filename):
    rows = []
    saved_indexes = {}
    _initialize_csv(filename, CAPACITY_FIELDS)
    for path in paths:
        row, vectorstore = _capacity_row(path, embeddings)
        rows.append(row)
        _append_csv(filename, CAPACITY_FIELDS, row)
        if vectorstore is not None and path.name in (
            "AI_Notes_1MB.pdf",
            "AI_Notes_100MB.pdf",
        ):
            saved_indexes[path.name] = vectorstore
    return rows, saved_indexes


def _response_rows(
    file_name,
    vectorstore,
    api_key,
    rate_limiter,
    filename,
    runs_per_question=5,
):
    rows = []
    retrieval_times = []
    gemini_times = []
    total_times = []
    file_path = CAPACITY_DIR / file_name

    for question, _keywords in QUESTIONS:
        for run_number in range(1, runs_per_question + 1):
            row = {
                "row_type": "run",
                "file": file_name,
                "question": question,
                "run": run_number,
                "status": "PASS",
            }
            started = time.perf_counter()
            try:
                retrieval_started = time.perf_counter()
                retrieved = _run_stage(
                    "retrieve",
                    lambda: _retrieve(vectorstore, question),
                )
                retrieval_time = time.perf_counter() - retrieval_started
                row["retrieval_time_ms"] = retrieval_time * 1000
                retrieval_times.append(retrieval_time * 1000)

                if api_key:
                    answer_started = time.perf_counter()
                    try:
                        _run_stage(
                            "Gemini",
                            lambda: rate_limiter.invoke(
                                _gemini_prompt(question, retrieved)
                            ),
                        )
                        answer_time = time.perf_counter() - answer_started
                        row["gemini_answer_time_s"] = answer_time
                        gemini_times.append(answer_time)
                    except Exception as error:
                        row["status"] = _error_status(error)
                        row["error"] = _safe_error(error, api_key)
                    row["total_time_s"] = time.perf_counter() - started
                    total_times.append(float(row["total_time_s"]))
                else:
                    row["total_time_s"] = time.perf_counter() - started
                    total_times.append(float(row["total_time_s"]))
            except Exception as error:
                row["status"] = _error_status(error)
                row["error"] = _safe_error(error, api_key)
            rows.append(row)
            _append_csv(filename, RESPONSE_FIELDS, row)

    summary = {
        "row_type": "summary",
        "file": file_name,
        "question": "Median and p95 across recorded runs",
        "status": (
            "PASS"
            if len(
                [
                    row for row in rows
                    if row["row_type"] == "run" and row["status"] == "PASS"
                ]
            ) == len(QUESTIONS) * runs_per_question
            else "PARTIAL" if retrieval_times else "FAIL"
        ),
    }
    summary["median_retrieval_time_ms"] = _median(retrieval_times)
    summary["p95_retrieval_time_ms"] = _p95(retrieval_times)
    summary["median_gemini_answer_time_s"] = _median(gemini_times)
    summary["p95_gemini_answer_time_s"] = _p95(gemini_times)
    summary["median_total_time_s"] = _median(total_times)
    summary["p95_total_time_s"] = _p95(total_times)
    rows.append(summary)
    _append_csv(filename, RESPONSE_FIELDS, summary)
    return rows


def _median(values):
    return statistics.median(values) if values else ""


def _p95(values):
    if not values:
        return ""
    ordered = sorted(values)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


class GeminiRateLimiter:
    def __init__(self, api_key):
        self.api_key = api_key
        self.llm = None
        self.lock = threading.Lock()
        self.last_completed = 0.0
        self.initialization_error = ""
        if api_key:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                self.llm = ChatGoogleGenerativeAI(
                    model=GEMINI_MODEL,
                    google_api_key=api_key,
                    temperature=0.2,
                    max_retries=0,
                )
            except Exception as error:
                self.initialization_error = _safe_error(error, api_key)

    def wait(self):
        with self.lock:
            remaining = (
                GEMINI_DELAY_SECONDS - (time.monotonic() - self.last_completed)
            )
            if self.last_completed and remaining > 0:
                time.sleep(remaining)

    def invoke(self, question):
        with self.lock:
            remaining = (
                GEMINI_DELAY_SECONDS - (time.monotonic() - self.last_completed)
            )
            if self.last_completed and remaining > 0:
                time.sleep(remaining)
            if self.llm is None:
                raise RuntimeError(
                    self.initialization_error or "Gemini client is unavailable"
                )
            try:
                return self.llm.invoke(question)
            finally:
                self.last_completed = time.monotonic()


def _run_model_worker(model_name, pdf_path):
    result = {
        "model": model_name,
        "model_load_time_s": "",
        "indexing_time_s": "",
        "peak_memory_mb": "",
        "hit_rate_at_1": "",
        "hit_rate_at_3": "",
        "hit_rate_at_5": "",
        "status": "FAIL",
        "error": "",
    }
    memory = PeakMemory()
    with memory:
        try:
            documents = _run_stage(
                "load",
                lambda: PyPDFLoader(str(pdf_path)).load(),
            )
            chunks = _run_stage("split", lambda: _split_documents(documents))
            if not chunks:
                raise ValueError("No text chunks were extracted from the PDF")

            model_load_started = time.perf_counter()
            embeddings = _run_stage(
                "embed",
                lambda: _load_local_embeddings(model_name),
            )
            result["model_load_time_s"] = (
                time.perf_counter() - model_load_started
            )

            started = time.perf_counter()
            vectors = _run_stage(
                "embed",
                lambda: embeddings.embed_documents(
                    [chunk.page_content for chunk in chunks]
                ),
            )
            embedding_time = time.perf_counter() - started

            started = time.perf_counter()
            vectorstore = _run_stage(
                "FAISS",
                lambda: FAISS.from_embeddings(
                    list(zip(
                        [chunk.page_content for chunk in chunks],
                        vectors,
                    )),
                    embeddings,
                    metadatas=[chunk.metadata for chunk in chunks],
                ),
            )
            result["indexing_time_s"] = (
                embedding_time + time.perf_counter() - started
            )

            _details, totals = _hit_rates(vectorstore)
            for k in (1, 3, 5):
                result[f"hit_rate_at_{k}"] = totals[f"hit_rate_at_{k}"]
            result["status"] = "PASS"
        except Exception as error:
            result["status"] = _error_status(error)
            result["error"] = _safe_error(error)
        finally:
            result["peak_memory_mb"] = memory.megabytes
    return result


def _model_comparison():
    rows = []
    for model_name in (OLD_MODEL, CURRENT_MODEL):
        if not _model_is_cached(model_name):
            result = {
                "model": model_name,
                "status": "SKIPPED",
                "error": "model not downloaded",
            }
            rows.append(result)
            _append_csv("model_comparison.csv", MODEL_FIELDS, result)
            continue
        with tempfile.NamedTemporaryFile(prefix="chatdocai-benchmark-", suffix=".json", delete=False) as handle:
            result_path = Path(handle.name)
        try:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--model-worker",
                    model_name,
                    str(CAPACITY_DIR / "AI_Notes_1MB.pdf"),
                    str(result_path),
                ],
                check=False,
                timeout=STAGE_TIMEOUT_SECONDS * 5,
            )
            if result_path.is_file() and result_path.stat().st_size:
                result = json.loads(result_path.read_text(encoding="utf-8"))
            else:
                result = {
                    "model": model_name,
                    "status": "FAIL",
                    "error": (
                        f"Model worker exited with code {completed.returncode}"
                    ),
                }
                if completed.returncode < 0:
                    result["error"] = (
                        "Model worker terminated by signal "
                        f"{-completed.returncode}"
                    )
            rows.append(result)
            _append_csv("model_comparison.csv", MODEL_FIELDS, result)
        except subprocess.TimeoutExpired:
            result = {
                "model": model_name,
                "status": "TIMEOUT",
                "error": (
                    "TIMEOUT: model worker exceeded "
                    f"{STAGE_TIMEOUT_SECONDS * 5} seconds"
                ),
            }
            rows.append(result)
            _append_csv("model_comparison.csv", MODEL_FIELDS, result)
        except Exception as error:
            result = {
                "model": model_name,
                "status": "FAIL",
                "error": _safe_error(error),
            }
            rows.append(result)
            _append_csv("model_comparison.csv", MODEL_FIELDS, result)
        finally:
            result_path.unlink(missing_ok=True)
    _write_csv("model_comparison.csv", MODEL_FIELDS, rows)
    return rows


def _run_concurrency(vectorstore, rate_limiter, api_key, filename="concurrency.csv"):
    from concurrent.futures import ThreadPoolExecutor, as_completed

    rows = []
    for user_count in (1, 3, 5, 10):
        barrier = threading.Barrier(user_count)

        def ask(question):
            started = time.perf_counter()
            try:
                barrier.wait()
                retrieved = _run_stage(
                    "retrieve",
                    lambda: _retrieve(vectorstore, question),
                )
                _run_stage(
                    "Gemini",
                    lambda: rate_limiter.invoke(
                        _gemini_prompt(question, retrieved)
                    ),
                )
                return time.perf_counter() - started, ""
            except Exception as error:
                return time.perf_counter() - started, _safe_error(error, api_key)

        timings = []
        error_messages = []
        with ThreadPoolExecutor(max_workers=user_count) as executor:
            futures = [
                executor.submit(ask, QUESTIONS[index % len(QUESTIONS)][0])
                for index in range(user_count)
            ]
            for future in as_completed(futures):
                elapsed, error = future.result()
                timings.append(elapsed)
                if error:
                    error_messages.append(error)
        errors = len(error_messages)
        rows.append(
            row := {
                "concurrent_users": user_count,
                "median_response_time_s": _median(timings),
                "errors": errors,
                "status": (
                    "PASS"
                    if errors == 0
                    else "TIMEOUT"
                    if any("TIMEOUT" in error for error in error_messages)
                    else "FAIL"
                ),
            }
        )
        _append_csv(
            filename,
            ("concurrent_users", "median_response_time_s", "errors", "status"),
            row,
        )
    return rows


def _format(value, digits=2):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "n/a"


def _print_report(
    key_status,
    selected_tests,
    capacity_rows,
    volume_rows,
    response_rows,
    accuracy_totals,
    model_rows,
    concurrency_rows,
):
    print(f"API key status: {key_status}")
    print(f"Selected test(s): {', '.join(map(str, sorted(selected_tests)))}")
    print("\n| Test | Result | Status |")
    print("|---|---|---|")

    passed_sizes = [
        row["file_size_mb"]
        for row in capacity_rows
        if row.get("status") == "PASS"
    ]
    largest = max(passed_sizes) if passed_sizes else None
    capacity_summary = (
        f"{len(passed_sizes)}/{len(capacity_rows)} passed; largest "
        f"{_format(largest)} MB"
        if capacity_rows
        else "No capacity files found"
    )
    if 1 in selected_tests:
        print(f"| File-size capacity | {capacity_summary} | {'PASS' if passed_sizes else 'FAIL'} |")
    response_files = tuple(
        dict.fromkeys(
            row["file"]
            for row in response_rows
            if row.get("row_type") == "summary" and row.get("file")
        )
    )

    if 2 in selected_tests:
        if volume_rows and all(row.get("status") == "SKIPPED" for row in volume_rows):
            volume_summary = "Skipped; add PDFs of roughly 50, 200 and 500 pages"
            volume_status = "SKIPPED"
        elif volume_rows:
            passed_volume = sum(row.get("status") == "PASS" for row in volume_rows)
            volume_summary = f"{passed_volume}/{len(volume_rows)} PDFs passed"
            volume_status = "PASS" if passed_volume == len(volume_rows) else "PARTIAL" if passed_volume else "FAIL"
        else:
            volume_summary = "Skipped; add PDFs of roughly 50, 200 and 500 pages"
            volume_status = "SKIPPED"
        print(f"| Text-volume capacity | {volume_summary} | {volume_status} |")

    for file_name in response_files:
        summary = next(
            (
                row
                for row in response_rows
                if row.get("row_type") == "summary" and row.get("file") == file_name
            ),
            None,
        )
        if summary:
            if summary.get("median_retrieval_time_ms") != "":
                stats = (
                    f"retrieval median/p95 "
                    f"{_format(summary['median_retrieval_time_ms'])}/"
                    f"{_format(summary['p95_retrieval_time_ms'])} ms"
                )
                if key_status == "configured":
                    stats += (
                        f"; Gemini median/p95 "
                        f"{_format(summary['median_gemini_answer_time_s'])}/"
                        f"{_format(summary['p95_gemini_answer_time_s'])} s"
                    )
            else:
                stats = summary.get("error", "No measurements")
            print(
                f"| Response time ({file_name}) | {stats} | "
                f"{summary.get('status', 'FAIL')} |"
            )
        else:
            print(f"| Response time ({file_name}) | No measurements | FAIL |")

    if 4 in selected_tests and accuracy_totals:
        acc = " / ".join(
            f"@{k} {_format(accuracy_totals[f'hit_rate_at_{k}'] * 100, 1)}%"
            for k in (1, 3, 5)
        )
        print(f"| Retrieval accuracy | {acc} | RECORDED |")
    elif 4 in selected_tests:
        print("| Retrieval accuracy | No measurements | FAIL |")

    if 5 in selected_tests:
        for row in model_rows:
            print(
                f"| Model comparison ({row.get('model', 'unknown').split('/')[-1]}) | "
                f"load {_format(row.get('model_load_time_s'))} s; index "
                f"{_format(row.get('indexing_time_s'))} s; memory "
                f"{_format(row.get('peak_memory_mb'))} MB | {row.get('status', 'FAIL')} |"
            )
        if not model_rows:
            print("| Model comparison | No measurements | FAIL |")

    if 6 in selected_tests:
        if key_status != "configured":
            print("| Concurrency | Skipped; key is not configured | SKIPPED |")
        elif concurrency_rows:
            summary = ", ".join(
                f"{row['concurrent_users']} users: median "
                f"{_format(row['median_response_time_s'])} s, "
                f"{row['errors']} errors"
                for row in concurrency_rows
            )
            print(f"| Concurrency | {summary} | RECORDED |")
        else:
            print("| Concurrency | Not run | SKIPPED |")

    print("\nResume-ready numbers (measured only):")
    if 1 in selected_tests and largest is not None:
        print(f"- Largest file-size test passed: {_format(largest)} MB.")
    for file_name in response_files:
        summary = next(
            (
                row
                for row in response_rows
                if row.get("row_type") == "summary" and row.get("file") == file_name
            ),
            None,
        )
        if summary and summary["median_retrieval_time_ms"] != "":
            print(
                f"- {file_name} retrieval median: "
                f"{_format(summary['median_retrieval_time_ms'])} ms."
            )
    if 4 in selected_tests and accuracy_totals:
        print(
            "- Retrieval hit rate @3: "
            f"{_format(accuracy_totals['hit_rate_at_3'] * 100, 1)}%."
        )
    if 5 in selected_tests and len(model_rows) == 2 and all(row.get("status") == "PASS" for row in model_rows):
        old, current = model_rows
        old_index = old["indexing_time_s"]
        new_index = current["indexing_time_s"]
        old_memory = old["peak_memory_mb"]
        new_memory = current["peak_memory_mb"]
        if old_index:
            print(
                "- Model indexing-time change (MPNet to MiniLM candidate): "
                f"{_format((old_index - new_index) / old_index * 100, 1)}%."
            )
        if old_memory:
            print(
                "- Model peak-memory change (MPNet to MiniLM candidate): "
                f"{_format((old_memory - new_memory) / old_memory * 100, 1)}%."
            )
    if 6 in selected_tests and concurrency_rows:
        print("\nConcurrency measurements simulate concurrent calls; they are not "
              "the same as measuring Streamlit Cloud.")
    print("Usage logging is enabled in app.py; it writes rows when questions are asked.")


def _arguments():
    parser = argparse.ArgumentParser(description="Benchmark the ChatDocAI RAG pipeline.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use only AI_Notes_1MB.pdf, run 3 response samples per question, and skip concurrency.",
    )
    parser.add_argument(
        "--no-gemini",
        action="store_true",
        help="Skip Gemini calls and measure retrieval only.",
    )
    parser.add_argument(
        "--only",
        type=int,
        choices=range(1, 7),
        metavar="N",
        help="Run only test N (1-6).",
    )
    return parser.parse_args()


def main():
    faulthandler.dump_traceback_later(60, repeat=True, file=sys.stderr)
    args = _arguments()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    key_status, api_key = read_api_key()
    if args.no_gemini:
        api_key = None
    print(f"API key status: {key_status}", flush=True)
    rate_limiter = GeminiRateLimiter(api_key)
    selected_tests = {args.only} if args.only else set(range(1, 7))
    csv_outputs = {
        1: ("capacity.csv", CAPACITY_FIELDS),
        2: ("volume.csv", VOLUME_FIELDS),
        3: ("response_time.csv", RESPONSE_FIELDS),
        4: ("retrieval_accuracy.csv", ACCURACY_FIELDS),
        5: ("model_comparison.csv", MODEL_FIELDS),
        6: (
            "concurrency.csv",
            ("concurrent_users", "median_response_time_s", "errors", "status"),
        ),
    }
    for test_number in selected_tests:
        filename, fields = csv_outputs[test_number]
        _initialize_csv(filename, fields)
    capacity_rows = []
    volume_rows = []
    response_rows = []
    accuracy_totals = None
    model_rows = []
    concurrency_rows = []
    capacity_indexes = {}
    index_errors = {}

    capacity_paths = (
        [CAPACITY_DIR / CAPACITY_NAMES[0]]
        if args.quick
        else [CAPACITY_DIR / name for name in CAPACITY_NAMES]
    )
    needs_app_embeddings = bool(
        selected_tests.intersection({1, 3, 4, 6})
        or (2 in selected_tests and not args.quick)
    )
    embeddings = None
    embedding_error = None
    if needs_app_embeddings:
        missing_files = missing_model_files(EMBEDDING_MODEL_NAME)
        if missing_files:
            print(
                "Embedding model cache is incomplete. Missing files:\n"
                + "".join(f"  - {name}\n" for name in missing_files)
                + "Download it first with:\n"
                "  bash scripts/download_model.sh",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(1)
        try:
            embeddings = _run_stage(
                "embed",
                lambda: _load_local_embeddings(EMBEDDING_MODEL_NAME),
            )
        except Exception as error:
            embedding_error = _safe_error(error)

    if 1 in selected_tests:
        if embeddings is None:
            for path in capacity_paths:
                row = {
                    "file": path.name,
                    "file_size_mb": (
                        path.stat().st_size / (1024 * 1024) if path.is_file() else ""
                    ),
                    "status": (
                        "TIMEOUT" if "TIMEOUT" in (embedding_error or "") else "FAIL"
                    ),
                    "error": f"embed: {embedding_error}",
                }
                capacity_rows.append(row)
                _append_csv("capacity.csv", CAPACITY_FIELDS, row)
        else:
            capacity_rows, capacity_indexes = _write_capacity_table(
                capacity_paths, embeddings, "capacity.csv"
            )

    if 2 in selected_tests:
        if args.quick:
            volume_paths = []
            skipped_reason = "SKIPPED: disabled by --quick"
        elif VOLUME_DIR.is_dir():
            volume_paths = sorted(
                path for path in VOLUME_DIR.iterdir()
                if path.is_file() and path.suffix.lower() == ".pdf"
            )
            skipped_reason = (
                "Add PDFs of roughly 50, 200 and 500 pages to test_pdfs_long/"
            )
        else:
            volume_paths = []
            skipped_reason = (
                "Add PDFs of roughly 50, 200 and 500 pages to test_pdfs_long/"
            )
        if not volume_paths:
            row = {
                "file": "",
                "status": "SKIPPED",
                "error": skipped_reason,
            }
            volume_rows.append(row)
            _append_csv("volume.csv", VOLUME_FIELDS, row)
        elif embeddings is None:
            for path in volume_paths:
                row = {
                    "file": path.name,
                    "status": (
                        "TIMEOUT" if "TIMEOUT" in (embedding_error or "") else "FAIL"
                    ),
                    "error": f"embed: {embedding_error}",
                }
                volume_rows.append(row)
                _append_csv("volume.csv", VOLUME_FIELDS, row)
        else:
            volume_rows, _ = _write_capacity_table(
                volume_paths, embeddings, "volume.csv"
            )

    required_indexes = set()
    if 3 in selected_tests:
        required_indexes.add("AI_Notes_1MB.pdf")
        if not args.quick:
            required_indexes.add("AI_Notes_100MB.pdf")
    if selected_tests.intersection({4, 6}):
        required_indexes.add("AI_Notes_1MB.pdf")
    if 1 in selected_tests:
        required_indexes.clear()

    if embeddings is not None:
        for name in sorted(required_indexes):
            path = CAPACITY_DIR / name
            index_row, vectorstore = _capacity_row(path, embeddings)
            if index_row.get("error"):
                index_errors[name] = index_row["error"]
            if vectorstore is not None:
                capacity_indexes[name] = vectorstore
    for row in capacity_rows:
        if row.get("status") != "PASS":
            index_errors[row["file"]] = row.get("error", "")

    if 3 in selected_tests:
        response_names = (
            ("AI_Notes_1MB.pdf",)
            if args.quick
            else ("AI_Notes_1MB.pdf", "AI_Notes_100MB.pdf")
        )
        run_count = 3 if args.quick else 5
        for file_name in response_names:
            vectorstore = capacity_indexes.get(file_name)
            if vectorstore is None:
                error = index_errors.get(file_name) or embedding_error or (
                    f"{file_name} index unavailable; see capacity.csv when test 1 ran"
                )
                for question, _keywords in QUESTIONS:
                    for run_number in range(1, run_count + 1):
                        row = {
                            "row_type": "run",
                            "file": file_name,
                            "question": question,
                            "run": run_number,
                            "status": "TIMEOUT" if "TIMEOUT" in error else "FAIL",
                            "error": error,
                        }
                        response_rows.append(row)
                        _append_csv("response_time.csv", RESPONSE_FIELDS, row)
                summary = {
                    "row_type": "summary",
                    "file": file_name,
                    "question": "No measurements; index unavailable",
                    "status": "TIMEOUT" if "TIMEOUT" in error else "FAIL",
                    "error": error,
                }
                response_rows.append(summary)
                _append_csv("response_time.csv", RESPONSE_FIELDS, summary)
            else:
                response_rows.extend(
                    _response_rows(
                        file_name,
                        vectorstore,
                        api_key,
                        rate_limiter,
                        "response_time.csv",
                        runs_per_question=run_count,
                    )
                )

    if 4 in selected_tests:
        accuracy_index = capacity_indexes.get("AI_Notes_1MB.pdf")
        if accuracy_index is not None:
            _details, accuracy_totals = _hit_rates(
                accuracy_index,
                output_file="retrieval_accuracy.csv",
            )
        else:
            row = {
                "row_type": "skipped",
                "question": "AI_Notes_1MB.pdf index unavailable",
                "status": (
                    "TIMEOUT"
                    if "TIMEOUT"
                    in (
                        index_errors.get("AI_Notes_1MB.pdf")
                        or embedding_error
                        or ""
                    )
                    else "FAIL"
                ),
                "error": (
                    index_errors.get("AI_Notes_1MB.pdf")
                    or embedding_error
                    or "AI_Notes_1MB.pdf index unavailable"
                ),
            }
            _append_csv("retrieval_accuracy.csv", ACCURACY_FIELDS, row)

    if 5 in selected_tests:
        model_rows = _model_comparison()

    if 6 in selected_tests:
        concurrency_fields = (
            "concurrent_users",
            "median_response_time_s",
            "errors",
            "status",
        )
        one_mb_index = capacity_indexes.get("AI_Notes_1MB.pdf")
        if args.quick or args.no_gemini:
            row = {
                "concurrent_users": "",
                "status": "SKIPPED: disabled by --quick or --no-gemini",
            }
            _append_csv("concurrency.csv", concurrency_fields, row)
        elif key_status != "configured":
            row = {
                "concurrent_users": "",
                "status": "SKIPPED: API key is not configured",
            }
            _append_csv("concurrency.csv", concurrency_fields, row)
        elif one_mb_index is None:
            row = {
                "concurrent_users": "",
                "status": "SKIPPED: AI_Notes_1MB.pdf index unavailable",
            }
            _append_csv("concurrency.csv", concurrency_fields, row)
        else:
            concurrency_rows = _run_concurrency(
                one_mb_index, rate_limiter, api_key
            )

    _print_report(
        key_status,
        selected_tests,
        capacity_rows,
        volume_rows,
        response_rows,
        accuracy_totals,
        model_rows,
        concurrency_rows,
    )


def _worker_main(arguments):
    model_name, pdf_path, result_path = arguments
    result = _run_model_worker(model_name, Path(pdf_path))
    Path(result_path).write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--model-worker":
        raise SystemExit(_worker_main(sys.argv[2:]))
    main()
