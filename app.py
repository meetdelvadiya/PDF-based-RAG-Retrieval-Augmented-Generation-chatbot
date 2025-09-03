import os
import tempfile
import chromadb
import ollama
import streamlit as st
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder
from streamlit.runtime.uploaded_file_manager import UploadedFile

# ---------------------------
# System Prompt
# ---------------------------
system_prompt = """
You are an AI assistant tasked with providing detailed answers based solely on the given context.
Context will be passed as "Context:"
User question will be passed as "Question:"
...
Important: Base your entire response solely on the information provided in the context.
"""

# ---------------------------
# Document Processing
# ---------------------------
def process_document(uploaded_file: UploadedFile) -> list[Document]:
    """Process uploaded PDF into text chunks safely."""
    with tempfile.NamedTemporaryFile("wb", suffix=".pdf", delete=False) as temp_file:
        temp_file.write(uploaded_file.read())
        temp_file_path = temp_file.name

    loader = PyMuPDFLoader(temp_file_path)
    docs = loader.load()
    os.unlink(temp_file_path)  # Safe deletion

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""],
    )
    return text_splitter.split_documents(docs)

# ---------------------------
# Vector Store Setup
# ---------------------------
def get_vector_collection() -> chromadb.Collection:
    """Initialize or get ChromaDB collection with Ollama embeddings."""
    try:
        ollama_ef = OllamaEmbeddingFunction(
            url="http://localhost:11434/api/embeddings",
            model_name="nomic-embed-text:latest",
        )
    except Exception as e:
        st.error(f"Failed to initialize Ollama embeddings: {e}")
        st.stop()

    chroma_client = chromadb.PersistentClient(path="./demo-rag-chroma")
    return chroma_client.get_or_create_collection(
        name="rag_app",
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"},
    )

def add_to_vector_collection(all_splits: list[Document], file_name: str):
    """Add document chunks to ChromaDB vector store, skipping empty text."""
    collection = get_vector_collection()
    documents, metadatas, ids = [], [], []

    for idx, split in enumerate(all_splits):
        content = split.page_content.strip()
        if not content:
            continue  # skip empty pages/chunks (like images)
        documents.append(content)
        metadatas.append(split.metadata)
        ids.append(f"{file_name}_{idx}")

    if not documents:
        st.warning("No valid text found in the document to store in vector database.")
        return

    try:
        collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
        st.success("✅ Document added to vector store!")
    except Exception as e:
        st.error(f"Failed to upsert documents: {e}")


# ---------------------------
# Query & Re-Ranking
# ---------------------------
def query_collection(prompt: str, n_results: int = 10) -> list[str]:
    """Query ChromaDB vector store and return flattened documents."""
    collection = get_vector_collection()
    results = collection.query(query_texts=[prompt], n_results=n_results)
    docs = results.get("documents", [])

    # Flatten nested lists and ensure strings
    flat_docs = []
    for d in docs:
        if isinstance(d, list):
            flat_docs.extend([str(x) for x in d])
        elif isinstance(d, str):
            flat_docs.append(d)
    return flat_docs

def re_rank_cross_encoders(documents: list[str], query: str) -> tuple[str, list[int]]:
    """Re-rank retrieved documents using a cross-encoder."""
    if not documents:
        return "", []

    encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    ranks = encoder_model.rank(query, documents, top_k=3)

    relevant_text, relevant_ids = "", []
    for rank in ranks:
        relevant_text += documents[rank["corpus_id"]]
        relevant_ids.append(rank["corpus_id"])
    return relevant_text, relevant_ids

# ---------------------------
# LLM Call
# ---------------------------
def call_llm(context: str, prompt: str):
    """Call Ollama LLM with context and prompt."""
    if not context or not isinstance(context, str):
        yield "⚠️ No valid context to generate an answer."
        return

    try:
        response = ollama.chat(
            model="llama3.2:3b",
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context: {context}, Question: {prompt}"},
            ],
        )
        for chunk in response:
            if not chunk["done"]:
                yield chunk["message"]["content"]
            else:
                break
    except Exception as e:
        yield f"⚠️ Failed to generate response: {e}"

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="RAG Question Answer")

# Sidebar: Upload PDF
with st.sidebar:
    uploaded_file = st.file_uploader("📑 Upload PDF file", type=["pdf"])
    process_btn = st.button("⚡️ Process Document")

    if uploaded_file and process_btn:
        file_name_safe = uploaded_file.name.translate(str.maketrans({"-": "_", ".": "_", " ": "_"}))
        splits = process_document(uploaded_file)
        add_to_vector_collection(splits, file_name_safe)

# Main: Ask Question
st.header("🗣️ Ask Questions from Your Document")
prompt = st.text_area("Enter your question:")
ask_btn = st.button("🔥 Ask")

if ask_btn and prompt:
    docs = query_collection(prompt)
    if docs:
        context_text, relevant_ids = re_rank_cross_encoders(docs, prompt)
        context_text = str(context_text)  # ensure string
        llm_response = call_llm(context=context_text, prompt=prompt)
        st.write_stream(llm_response)

        with st.expander("Retrieved Documents"):
            st.write(docs)
        with st.expander("Most Relevant Document IDs"):
            st.write(relevant_ids)
            st.write(context_text)
    else:
        st.warning("No documents found. Please upload and process a PDF first.")
