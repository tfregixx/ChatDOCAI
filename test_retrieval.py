import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


PDF_DIRECTORY = Path(__file__).parent / "test_pdfs"
PDF_NAMES = (
    "AI_Notes_1MB.pdf",
    "AI_Notes_5MB.pdf",
    "AI_Notes_10MB.pdf",
    "AI_Notes_20MB.pdf",
    "AI_Notes_50MB.pdf",
    "AI_Notes_100MB.pdf",
)
QUESTION = (
    "What is the difference between AI, Machine Learning and Deep Learning?"
)


def main():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
    )
    existing_pdfs = [
        PDF_DIRECTORY / name
        for name in PDF_NAMES
        if (PDF_DIRECTORY / name).is_file()
    ]
    if not existing_pdfs:
        print(
            "| File | Pages | Characters | Chunks | Indexing time (s) | "
            "Top retrieved chunk (first 150 chars) |"
        )
        print("|---|---:|---:|---:|---:|---|")
        for name in PDF_NAMES:
            print(f"| {name} | missing | — | — | — | — |")
        print("\nNo PDFs were available to compare extracted text.")
        return 1

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    )
    extracted_text_by_name = {}
    missing_files = []
    results = []

    for name in PDF_NAMES:
        pdf_path = PDF_DIRECTORY / name
        if not pdf_path.is_file():
            missing_files.append(name)
            continue

        pages = PyPDFLoader(str(pdf_path)).load()
        extracted_text = "\n".join(page.page_content for page in pages)
        extracted_text_by_name[name] = extracted_text
        chunks = [
            chunk
            for chunk in splitter.split_documents(pages)
            if chunk.page_content.strip()
        ]

        started = time.perf_counter()
        if not chunks:
            results.append((name, len(pages), len(extracted_text), 0, 0.0, ""))
            continue

        vectorstore = FAISS.from_documents(chunks, embeddings)
        indexing_seconds = time.perf_counter() - started
        retrieved_docs = vectorstore.similarity_search(QUESTION, k=8)
        top_chunk = retrieved_docs[0].page_content if retrieved_docs else ""

        results.append(
            (
                name,
                len(pages),
                sum(len(page.page_content) for page in pages),
                len(chunks),
                indexing_seconds,
                top_chunk[:150].replace("\n", " "),
            )
        )

    print(
        "| File | Pages | Characters | Chunks | Indexing time (s) | "
        "Top retrieved chunk (first 150 chars) |"
    )
    print("|---|---:|---:|---:|---:|---|")
    for name, page_count, char_count, chunk_count, seconds, top_chunk in results:
        print(
            f"| {name} | {page_count} | {char_count} | {chunk_count} | "
            f"{seconds:.2f} | {top_chunk} |"
        )

    if missing_files:
        print("\nMissing files:")
        for name in missing_files:
            print(f"- {name}")

    if extracted_text_by_name:
        reference_name = next(iter(extracted_text_by_name))
        reference_text = extracted_text_by_name[reference_name]
        differing_files = [
            name
            for name, text in extracted_text_by_name.items()
            if text != reference_text
        ]
        if differing_files:
            print(
                f"\nExtracted text differs from {reference_name}: "
                + ", ".join(differing_files)
            )
        else:
            print(
                f"\nExtracted text is identical across all present PDFs "
                f"({len(reference_text)} characters)."
            )
    else:
        print("\nNo PDFs were available to compare extracted text.")

    return 1 if missing_files or not results else 0


if __name__ == "__main__":
    raise SystemExit(main())
