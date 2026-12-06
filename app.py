import csv
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone

import streamlit as st

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader
)

from langchain_core.documents import Document

from langchain_community.embeddings import (
    HuggingFaceEmbeddings
)

from langchain_community.vectorstores import FAISS

from langchain_google_genai import (
    ChatGoogleGenerativeAI
)

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)
from model_config import EMBEDDING_MODEL_NAME

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="ChatDocAI",
    page_icon="🤖",
    layout="wide"
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🤖 ChatDocAI – AI Document Assistant")
st.caption("RAG + Gemini + FAISS")

st.info(
    "📂 Upload Documents → 💬 Ask Questions → 🤖 Get AI-Powered Answers"
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("📂 Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF or TXT Files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

language = st.sidebar.selectbox(
    "🌐 Language",
    [
        "English",
        "Tamil",
        "Hindi",
        "Spanish",
        "French"
    ]
)

generate_quiz = st.sidebar.button(
    "🎯 Generate Quiz"
)

if st.sidebar.button("🗑 Clear Chat"):
    st.session_state.chat = []

# --------------------------------------------------
# LANGUAGE MAP
# --------------------------------------------------

LANG_MAP = {
    "English": "English",
    "Tamil": "Tamil",
    "Hindi": "Hindi",
    "Spanish": "Spanish",
    "French": "French"
}

# --------------------------------------------------
# SESSION
# --------------------------------------------------

if "chat" not in st.session_state:
    st.session_state.chat = []

if "usage_session_id" not in st.session_state:
    st.session_state.usage_session_id = str(uuid.uuid4())


def log_usage(file_size_bytes, response_time_seconds):
    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)
    log_path = os.path.join(results_dir, "usage_log.csv")
    write_header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0

    with open(log_path, "a", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        if write_header:
            writer.writerow(
                ["timestamp_utc", "session_id", "file_size_bytes", "response_time_seconds"]
            )
        writer.writerow(
            [
                datetime.now(timezone.utc).isoformat(),
                st.session_state.usage_session_id,
                file_size_bytes,
                round(response_time_seconds, 6),
            ]
        )

# --------------------------------------------------
# GEMINI
# --------------------------------------------------

@st.cache_resource
def get_llm():
    try:
        api_key = st.secrets["GOOGLE_API_KEY"]
    except (KeyError, FileNotFoundError):
        st.error(
            "Google API key is missing. Add GOOGLE_API_KEY to "
            ".streamlit/secrets.toml."
        )
        st.stop()

    if not api_key or api_key == "PASTE_YOUR_KEY_HERE":
        st.error(
            "Google API key is not configured. Replace "
            "PASTE_YOUR_KEY_HERE in .streamlit/secrets.toml."
        )
        st.stop()

    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.2
    )


def gemini_error_message(error):
    status_code = getattr(error, "status_code", None)
    if status_code is None:
        status_code = getattr(
            getattr(error, "response", None),
            "status_code",
            None
        )
    if status_code is None:
        status_code = getattr(error, "code", None)

    if status_code == 401:
        return "Invalid Google API key. Check GOOGLE_API_KEY in .streamlit/secrets.toml."
    if status_code == 400:
        return "Gemini rejected the request. Check the model name and request settings."
    if status_code == 429:
        return "Gemini rate limit reached. Please wait a moment and try again."
    return "Gemini could not complete the request. Please try again."


# --------------------------------------------------
# EMBEDDINGS
# --------------------------------------------------

@st.cache_resource
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME
    )

# --------------------------------------------------
# LOAD DOCUMENTS
# --------------------------------------------------

def load_documents(files):

    all_docs = []

    for file in files:

        path = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=os.path.splitext(file.name)[1]
            ) as tmp:
                tmp.write(file.getvalue())
                path = tmp.name

            if file.name.lower().endswith(".pdf"):
                loader = PyPDFLoader(path)

            else:
                loader = TextLoader(
                    path,
                    encoding="utf-8"
                )

            docs = loader.load()

            for doc in docs:

                doc.metadata["source"] = file.name

            all_docs.extend(docs)

        except Exception as e:

            st.error(
                f"Error loading {file.name}: {e}"
            )

        finally:
            if path is not None:
                os.unlink(path)

    return all_docs

# --------------------------------------------------
# VECTOR STORE
# --------------------------------------------------

def build_vectorstore(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    split_docs = [
        doc
        for doc in splitter.split_documents(documents)
        if doc.page_content.strip()
    ]

    embeddings = get_embeddings()

    vectorstore = FAISS.from_documents(
        split_docs,
        embeddings
    )

    return vectorstore, len(split_docs)

# --------------------------------------------------
# RETRIEVAL
# --------------------------------------------------

def retrieve_docs(query, vectorstore):

    results = vectorstore.similarity_search_with_score(
        query,
        k=8
    )
    return [
        (doc, score)
        for doc, score in results
        if doc.page_content.strip()
    ]

# --------------------------------------------------
# PROMPT
# --------------------------------------------------

prompt = PromptTemplate.from_template(
"""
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
)

parser = StrOutputParser()

# --------------------------------------------------
# MAIN
# --------------------------------------------------

if uploaded_files:

    documents = load_documents(
        uploaded_files
    )

    total_extracted_characters = sum(
        len(doc.page_content.strip())
        for doc in documents
    )
    if total_extracted_characters == 0:
        st.error("No text could be extracted from this file")
        st.stop()

    vectorstore, chunk_count = build_vectorstore(
        documents
    )
    page_count = len(documents)

    query = st.chat_input(
        "💬 Ask your question..."
    )

    # ----------------------------------------------
    # CHAT
    # ----------------------------------------------

    if query:
        response_started = time.perf_counter()

        st.session_state.chat.append(
            ("user", query)
        )

        with st.spinner(
            "🤖 Thinking..."
        ):

            retrieved_docs = retrieve_docs(
                query,
                vectorstore
            )

            context = "\n\n".join(
                [
                    doc.page_content
                    for doc, score in retrieved_docs
                ]
            )

            try:
                chain = (
                    prompt
                    | get_llm()
                    | parser
                )

                answer = chain.invoke(
                    {
                        "context": context,
                        "question": query,
                        "language": LANG_MAP[
                            language
                        ]
                    }
                )

            except Exception as e:

                answer = (
                    f"⚠️ {gemini_error_message(e)}"
                )

        try:
            log_usage(
                sum(uploaded_file.size for uploaded_file in uploaded_files),
                time.perf_counter() - response_started,
            )
        except OSError as e:
            st.warning(f"Usage logging failed: {e}")

        st.session_state.chat.append(
            (
                "ai",
                answer,
                retrieved_docs,
                page_count,
                chunk_count
            )
        )

    # ----------------------------------------------
    # QUIZ GENERATOR
    # ----------------------------------------------

    if generate_quiz:

        with st.spinner(
            "🎯 Generating Quiz..."
        ):

            docs = retrieve_docs(
                "important concepts",
                vectorstore
            )

            context = "\n\n".join(
                [
                    doc.page_content
                    for doc, score in docs
                ]
            )

            quiz_prompt = PromptTemplate.from_template(
"""
Create 5 multiple-choice questions
from the context.

Context:
{context}

Format:

Question 1

A)
B)
C)
D)

Answer:

Question 2
...
"""
            )

            try:
                chain = (
                    quiz_prompt
                    | get_llm()
                    | parser
                )

                quiz = chain.invoke(
                    {
                        "context": context
                    }
                )

            except Exception as e:

                quiz = (
                    f"⚠️ Quiz generation failed: {gemini_error_message(e)}"
                )

        st.session_state.chat.append(
            (
                "ai",
                quiz,
                docs,
                page_count,
                chunk_count
            )
        )

    # ----------------------------------------------
    # DISPLAY CHAT
    # ----------------------------------------------

    for msg in st.session_state.chat:

        if msg[0] == "user":

            st.chat_message(
                "user"
            ).write(msg[1])

        else:

            with st.chat_message(
                "assistant"
            ):

                st.write(msg[1])

                if len(msg) > 2:

                    with st.expander(
                        "📄 Source Context"
                    ):

                        if not msg[2]:
                            st.warning("No relevant context found")

                        for i, (doc, score) in enumerate(msg[2], 1):
                            source = doc.metadata.get("source")
                            page = doc.metadata.get("page")
                            details = []

                            if source:
                                details.append(f"Source: {source}")

                            if page is not None:
                                if isinstance(page, int):
                                    page += 1
                                details.append(f"Page: {page}")

                            if details:
                                st.caption(" · ".join(details))

                            st.markdown(f"**{i}.** {doc.page_content[:500]}")
                            st.caption(f"Similarity Score: {score:.4f}")
                            st.divider()

                        if len(msg) > 4:
                            pages, chunks = msg[3], msg[4]
                        else:
                            pages, chunks = page_count, chunk_count
                        st.caption(
                            f"Pages: {pages} · Chunks: {chunks} · "
                            f"Retrieved docs: {len(msg[2])}"
                        )

# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

else:

    st.info(
        "📂 Upload documents to begin."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.caption(
    "🚀 ChatDocAI – RAG + Gemini + FAISS"
)

st.caption(
    "✨ Made by Preethi Regina S D"
)
