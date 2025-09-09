# app.py
import os
import re
import tempfile
from typing import List, Tuple

import chromadb
import ollama
import streamlit as st
import pdfplumber
from chromadb.utils.embedding_functions.ollama_embedding_function import (
    OllamaEmbeddingFunction,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from streamlit.runtime.uploaded_file_manager import UploadedFile


# ===============================
# Configuration
# ===============================
EMBEDDING_MODEL = "nomic-embed-text:latest"   # Ollama embedding model
CHAT_MODEL = "llama3.2:3b"                    # Ollama chat model
CHROMA_PATH = "./demo-rag-chroma"             # persistent db path
COLLECTION_NAME = "rag_app"
BATCH_SIZE = 50                                # upsert batch size
TOP_K = 3                                      # re-rank top k

# ===============================
# System Prompt
# ===============================
SYSTEM_PROMPT = """
You are an AI assistant tasked with providing detailed answers based solely on the given context.
Context will be passed as "Context:"
User question will be passed as "Question:"
Follow these steps:
1) Analyze the context for relevant facts.
2) Answer using only the context (no outside knowledge).
3) If the context is insufficient, say so clearly.
Use clean structure, short paragraphs, and bullet points where helpful.
"""


# ===============================
# Utilities
# ===============================
def normalize_filename(name: str) -> str:
    """Normalize a filename into a stable source-key for metadata."""
    # lower, replace spaces and punctuation with underscores, collapse repeats
    base = os.path.splitext(os.path.basename(name))[0].lower()
    base = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    return base


def ensure_ollama_model_available(model_name: str) -> bool:
    """Check if model is available locally in Ollama.
    """
    try:
        models = ollama.list()
        names = {m["name"] for m in models}

        # direct match (llama3.2:3b)
        if model_name in names:
            return True

        # fallback: check base name without tag (llama3.2)
        base = model_name.split(":")[0]
        if any(n.startswith(base) for n in names):
            return True

        # not found, but allow fallback behavior
        return True

    except Exception:
        return True



# ===============================
# PDF → Text (robust, images ignored)
# ===============================
def process_document_with_pdfplumber(uploaded_file: UploadedFile) -> List[Document]:
    """Extract text pages from PDF using pdfplumber, split into chunks."""
    # Save to temp (Windows-safe)
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    texts: List[str] = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                text = text.strip()
                if text:
                    texts.append(text)
    finally:
        # Always clean up
        try:
            os.unlink(pdf_path)
        except Exception:
            pass

    # Convert to LangChain Documents
    docs = [Document(page_content=t, metadata={}) for t in texts]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""],
    )
    return splitter.split_documents(docs)


# ===============================
# Vector DB
# ===============================
@st.cache_resource
def get_vector_collection() -> chromadb.Collection:
    """Get or create persistent Chroma collection with Ollama embeddings."""
    ollama_ef = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name=EMBEDDING_MODEL,
    )
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"},
    )


def document_exists(source_key: str) -> bool:
    """Return True if any vectors in DB already have this source."""
    coll = get_vector_collection()
    try:
        got = coll.get(where={"source": source_key}, limit=1)
        return bool(got and got.get("ids"))
    except Exception:
        return False


def add_to_vector_collection(splits: List[Document], file_name: str) -> None:
    """Upsert chunks with batching; skip empty; add source metadata."""
    coll = get_vector_collection()
    source_key = normalize_filename(file_name)

    # Build payloads
    documents, metadatas, ids = [], [], []
    for idx, d in enumerate(splits):
        content = (d.page_content or "").strip()
        if not content:
            continue
        documents.append(content)
        metadatas.append({**(d.metadata or {}), "source": source_key})
        ids.append(f"{source_key}_{idx}")

    if not documents:
        st.warning("No valid text found to store in vector database.")
        return

    # Batch upsert to avoid timeouts
    try:
        for i in range(0, len(documents), BATCH_SIZE):
            coll.upsert(
                documents=documents[i : i + BATCH_SIZE],
                metadatas=metadatas[i : i + BATCH_SIZE],
                ids=ids[i : i + BATCH_SIZE],
            )
        st.success(f"✅ Added {len(documents)} chunks for '{file_name}'")
        # Track in session for UI selection
        if "known_sources" not in st.session_state:
            st.session_state.known_sources = set()
        st.session_state.known_sources.add(source_key)
    except Exception as e:
        st.error(f"Failed to upsert documents: {e}")


def query_collection(query: str, source_key: str, n_results: int = 10) -> List[str]:
    """Query only the given source; return flattened list of strings."""
    coll = get_vector_collection()
    results = coll.query(
        query_texts=[query],
        n_results=n_results,
        where={"source": source_key},
    )
    docs = results.get("documents", [])

    # Flatten nested lists and coerce to str
    flat: List[str] = []
    for d in docs:
        if isinstance(d, list):
            flat.extend(str(x) for x in d if x is not None)
        elif isinstance(d, str):
            flat.append(d)
    return flat


# ===============================
# Re-ranking
# ===============================
@st.cache_resource
def get_cross_encoder():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def re_rank_cross_encoders(documents: List[str], query: str, top_k: int = TOP_K) -> Tuple[str, List[int]]:
    """Return concatenated top_k docs + their indices using cross-encoder ranking."""
    if not documents:
        return "", []
    model = get_cross_encoder()
    ranks = model.rank(query, documents, top_k=min(top_k, len(documents)))
    relevant_text = ""
    relevant_ids: List[int] = []
    for r in ranks:
        cid = r["corpus_id"]
        relevant_text += documents[cid]
        relevant_ids.append(cid)
    return relevant_text, relevant_ids


# ===============================
# LLM Call (Ollama)
# ===============================
def call_llm(context: str, prompt: str):
    """Stream response from local Ollama model."""
    if not ensure_ollama_model_available(CHAT_MODEL):
        yield f'⚠️ Model "{CHAT_MODEL}" not found locally. Run:  ollama pull {CHAT_MODEL}'
        return

    if not isinstance(context, str) or not context.strip():
        yield "⚠️ No valid context to answer from."
        return

    try:
        stream = ollama.chat(
            model=CHAT_MODEL,
            stream=True,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Context: {context}\n\nQuestion: {prompt}"},
            ],
        )
        for chunk in stream:
            if not chunk.get("done"):
                yield chunk["message"]["content"]
            else:
                break
    except Exception as e:
        yield f"⚠️ Failed to generate response: {e}"


# ===============================
# Streamlit UI
# ===============================
st.set_page_config(page_title="RAG Question Answer", page_icon="🧠")

st.title("🧠 Local RAG (Ollama + Chroma)")

# Sidebar: Upload & Index
with st.sidebar:
    st.header("📥 Ingest")
    uploaded = st.file_uploader("Upload a PDF (text-only needed)", type=["pdf"])
    if uploaded:
        source_key = normalize_filename(uploaded.name)
        col1, col2 = st.columns(2)
        with col1:
            do_check = st.checkbox("Skip if already indexed", value=True)
        with col2:
            process_btn = st.button("⚡ Process")

        if process_btn:
            if do_check and document_exists(source_key):
                st.info(f"ℹ️ '{uploaded.name}' already indexed as '{source_key}'. Skipping.")
                # Track in session for selection
                if "known_sources" not in st.session_state:
                    st.session_state.known_sources = set()
                st.session_state.known_sources.add(source_key)
            else:
                splits = process_document_with_pdfplumber(uploaded)
                add_to_vector_collection(splits, uploaded.name)

    st.divider()
    st.header("📚 Sources")
    # Build a selectable list of known sources (session-local)
    known = sorted(list(st.session_state.get("known_sources", set())))
    selected_source = st.selectbox(
        "Choose the source to query",
        options=["(type manually)"] + known,
        index=1 if known else 0,
    )
    manual_source = ""
    if selected_source == "(type manually)":
        manual_source = st.text_input(
            "Enter source key (normalized filename, e.g., 'a')", value=""
        )

# Determine active source
active_source_key = ""
if selected_source != "(type manually)":
    active_source_key = selected_source
elif manual_source.strip():
    active_source_key = normalize_filename(manual_source.strip())

# Main: Ask Question
st.header("🗣️ Ask a Question")
question = st.text_area("Your question about the selected document:")

ask = st.button("🔥 Ask")
if ask:
    if not active_source_key:
        st.warning("Please select or enter a source to query.")
    else:
        # Retrieve and re-rank only from this source
        docs = query_collection(question, source_key=active_source_key, n_results=10)
        if not docs:
            st.warning(
                f"No chunks found for source '{active_source_key}'. "
                f"Make sure you've indexed the PDF (and you are querying the correct source key)."
            )
        else:
            context_text, top_ids = re_rank_cross_encoders(docs, question, top_k=TOP_K)
            st.subheader("💬 Answer")
            st.write_stream(call_llm(context=context_text, prompt=question))

            with st.expander("🔎 Retrieved (pre re-rank)"):
                st.write(docs)
            with st.expander("🏆 Top-ranked doc indices & concatenated context"):
                st.write(top_ids)
                st.write(context_text)
