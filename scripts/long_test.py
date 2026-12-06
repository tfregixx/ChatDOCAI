import os, sys, csv, glob, time, statistics, resource, faulthandler
faulthandler.dump_traceback_later(300, repeat=True)
t0 = time.time()
def p(s): print(f"[{time.time()-t0:7.1f}s] {s}", flush=True)

import faiss  # import once, in the main thread
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
QUESTION = "What is the difference between precision and recall?"
OUT = "results/long_capacity.csv"
FIELDS = ["file", "pages", "characters", "chunks", "load_s", "split_s", "embed_faiss_s",
          "total_index_s", "chunks_per_s", "retrieval_median_ms", "process_peak_mb", "status", "error"]

os.makedirs("results", exist_ok=True)
emb = HuggingFaceEmbeddings(model_name=MODEL)
emb.embed_documents(["warm up"])  # warm-up so timings are not cold-start
p("model ready")

files = sorted(glob.glob("test_pdfs_long/*.pdf"), key=os.path.getsize)
if not files:
    sys.exit("No PDFs found in test_pdfs_long/")
new = not os.path.exists(OUT)
with open(OUT, "a", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new:
        w.writeheader()
    for f in files:
        row = {k: "" for k in FIELDS}; row["file"] = os.path.basename(f)
        try:
            p(f"START {row['file']}")
            a = time.perf_counter(); docs = PyPDFLoader(f).load(); row["load_s"] = round(time.perf_counter() - a, 3)
            a = time.perf_counter()
            chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100).split_documents(docs)
            chunks = [c for c in chunks if c.page_content.strip()]
            row["split_s"] = round(time.perf_counter() - a, 3)
            row["pages"] = len(docs); row["characters"] = sum(len(d.page_content) for d in docs); row["chunks"] = len(chunks)
            a = time.perf_counter(); db = FAISS.from_documents(chunks, emb); row["embed_faiss_s"] = round(time.perf_counter() - a, 3)
            row["total_index_s"] = round(row["load_s"] + row["split_s"] + row["embed_faiss_s"], 3)
            row["chunks_per_s"] = round(len(chunks) / row["embed_faiss_s"], 1)
            times = []
            for _ in range(5):
                a = time.perf_counter(); db.similarity_search(QUESTION, k=3); times.append((time.perf_counter() - a) * 1000)
            row["retrieval_median_ms"] = round(statistics.median(times), 1)
            row["process_peak_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
            row["status"] = "PASS"
            del db
            p(f"END {row['file']} pages={row['pages']} chunks={row['chunks']} index_s={row['total_index_s']}")
        except Exception as e:
            row["status"] = "FAIL"; row["error"] = f"{type(e).__name__}: {e}"[:200]
            p(f"FAIL {row['file']}: {row['error']}")
        w.writerow(row); fh.flush()
p("DONE")
