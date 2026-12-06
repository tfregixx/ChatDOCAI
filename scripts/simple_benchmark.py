import csv
import faulthandler
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_config import EMBEDDING_MODEL_NAME

PDF_DIR = ROOT / "test_pdfs"
RESULTS_DIR = ROOT / "results"
PDF_NAMES = (
    "AI_Notes_1MB.pdf",
    "AI_Notes_5MB.pdf",
    "AI_Notes_10MB.pdf",
    "AI_Notes_20MB.pdf",
    "AI_Notes_50MB.pdf",
    "AI_Notes_100MB.pdf",
)
CAPACITY_FIELDS = (
    "file",
    "file_size_mb",
    "pages",
    "characters",
    "chunks",
    "load_time_s",
    "split_time_s",
    "embed_faiss_time_s",
    "total_time_s",
    "peak_memory_mb",
    "model_load_time_s",
    "cold_embedding_time_s",
    "status",
    "error",
)
ACCURACY_FIELDS = (
    "row_type",
    "question_number",
    "question",
    "expected_keywords",
    "retrieval_median_ms",
    "hit_at_1",
    "hit_at_3",
    "hit_at_5",
    "hit_rate_at_1",
    "hit_rate_at_3",
    "hit_rate_at_5",
    "status",
    "error",
)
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


def _import_faiss():
    import faiss

    return faiss


def _import_pipeline_components():
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return PyPDFLoader, HuggingFaceEmbeddings, FAISS, RecursiveCharacterTextSplitter


def _safe_error(error):
    message = f"{type(error).__name__}: {error}"
    for name in (
        "GOOGLE_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACEHUB_API_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        secret = os.environ.get(name)
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return message.replace("\n", " ").strip()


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


def _peak_memory_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _split_documents(documents, splitter_type):
    splitter = splitter_type(chunk_size=800, chunk_overlap=100)
    return [
        chunk
        for chunk in splitter.split_documents(documents)
        if chunk.page_content.strip()
    ]


def _run_capacity_file(
    path,
    model_load_time,
    cold_embedding_time,
    PyPDFLoader,
    RecursiveCharacterTextSplitter,
    FAISS,
    embeddings,
):
    row = {field: "" for field in CAPACITY_FIELDS}
    row["file"] = path.name
    row["model_load_time_s"] = model_load_time
    row["cold_embedding_time_s"] = cold_embedding_time
    total_started = time.perf_counter()
    stage = "file check"
    try:
        if not path.is_file():
            row["status"] = "SKIPPED"
            row["error"] = "PDF not found"
            return row, None

        row["file_size_mb"] = path.stat().st_size / (1024 * 1024)
        stage = "load"
        documents, row["load_time_s"] = _step(
            f"load {path.name}",
            lambda: PyPDFLoader(str(path)).load(),
        )
        row["pages"] = len(documents)
        row["characters"] = sum(
            len(document.page_content.strip()) for document in documents
        )

        stage = "split"
        chunks, row["split_time_s"] = _step(
            f"split {path.name}",
            lambda: _split_documents(documents, RecursiveCharacterTextSplitter),
        )
        row["chunks"] = len(chunks)
        if not chunks:
            raise ValueError("No text chunks were extracted from the PDF")

        stage = "embed+FAISS"
        vectorstore, row["embed_faiss_time_s"] = _step(
            f"embed+FAISS {path.name}",
            lambda: FAISS.from_documents(chunks, embeddings),
        )
        row["total_time_s"] = time.perf_counter() - total_started
        row["status"] = "PASS"
        return row, vectorstore
    except Exception as error:
        row["total_time_s"] = time.perf_counter() - total_started
        row["status"] = "FAIL"
        row["error"] = f"{stage}: {_safe_error(error)}"
        return row, None
    finally:
        row["peak_memory_mb"] = _peak_memory_mb()


def _run_accuracy(vectorstore, output_file):
    question_rows = []
    for question_number, (question, keywords) in enumerate(QUESTIONS, start=1):
        row = {
            "row_type": "question",
            "question_number": question_number,
            "question": question,
            "expected_keywords": " | ".join(keywords),
            "status": "PASS",
        }
        retrieval_times = []
        hits = None
        try:
            for run_number in range(1, 6):
                retrieved, elapsed = _step(
                    f"retrieve question {question_number} run {run_number}",
                    lambda: vectorstore.similarity_search(question, k=5),
                )
                retrieval_times.append(elapsed * 1000)
                if hits is None:
                    hits = {}
                    for k in (1, 3, 5):
                        combined = "\n".join(
                            document.page_content for document in retrieved[:k]
                        ).casefold()
                        hits[k] = int(
                            any(keyword.casefold() in combined for keyword in keywords)
                        )
            row["retrieval_median_ms"] = median(retrieval_times)
            for k in (1, 3, 5):
                row[f"hit_at_{k}"] = hits[k]
        except Exception as error:
            row["status"] = "FAIL"
            row["error"] = _safe_error(error)
        question_rows.append(row)
        _append_row(output_file, ACCURACY_FIELDS, row)

    completed = [row for row in question_rows if row["status"] == "PASS"]
    totals = {
        "row_type": "total",
        "question_number": "",
        "question": "Hit rate across 10 questions",
        "expected_keywords": "",
        "status": "PASS" if len(completed) == len(QUESTIONS) else "PARTIAL",
    }
    for k in (1, 3, 5):
        totals[f"hit_at_{k}"] = ""
        totals[f"hit_rate_at_{k}"] = (
            sum(row.get(f"hit_at_{k}", 0) for row in question_rows) / len(QUESTIONS)
        )
    _append_row(output_file, ACCURACY_FIELDS, totals)


def main():
    faulthandler.dump_traceback_later(120, repeat=True)

    _step("import faiss", _import_faiss)
    (
        PyPDFLoader,
        HuggingFaceEmbeddings,
        FAISS,
        RecursiveCharacterTextSplitter,
    ), _elapsed = _step("import pipeline components", _import_pipeline_components)
    embeddings, model_load_time = _step(
        "load embeddings model",
        lambda: HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"local_files_only": True},
        ),
    )
    _warmup_vectors, cold_embedding_time = _step(
        "cold embedding warm-up",
        lambda: embeddings.embed_documents(["Warm-up embedding for benchmark timing."]),
    )

    _initialize_csv("simple_capacity.csv", CAPACITY_FIELDS)
    _initialize_csv("simple_accuracy.csv", ACCURACY_FIELDS)

    # These PDFs hold identical text plus a hidden binary attachment, so this tests file-size handling and not text volume.
    one_mb_vectorstore = None
    for name in PDF_NAMES:
        path = PDF_DIR / name
        (row, vectorstore), _elapsed = _step(
            f"capacity file {name}",
            lambda: _run_capacity_file(
                path,
                model_load_time,
                cold_embedding_time,
                PyPDFLoader,
                RecursiveCharacterTextSplitter,
                FAISS,
                embeddings,
            ),
        )
        _append_row("simple_capacity.csv", CAPACITY_FIELDS, row)
        if name == "AI_Notes_1MB.pdf":
            one_mb_vectorstore = vectorstore

    if one_mb_vectorstore is None:
        def record_skipped_accuracy():
            for question_number, (question, keywords) in enumerate(QUESTIONS, start=1):
                _append_row(
                    "simple_accuracy.csv",
                    ACCURACY_FIELDS,
                    {
                        "row_type": "question",
                        "question_number": question_number,
                        "question": question,
                        "expected_keywords": " | ".join(keywords),
                        "status": "SKIPPED",
                        "error": "AI_Notes_1MB.pdf could not be indexed",
                    },
                )
            _append_row(
                "simple_accuracy.csv",
                ACCURACY_FIELDS,
                {
                    "row_type": "total",
                    "question": "Hit rate across 10 questions",
                    "status": "SKIPPED",
                    "error": "AI_Notes_1MB.pdf could not be indexed",
                },
            )

        _step("record skipped retrieval accuracy", record_skipped_accuracy)
        return

    _step(
        "retrieval accuracy",
        lambda: _run_accuracy(one_mb_vectorstore, "simple_accuracy.csv"),
    )


if __name__ == "__main__":
    main()
