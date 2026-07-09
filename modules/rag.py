"""
rag.py
Lightweight RAG pipeline: chunk text, embed with Hugging Face,
retrieve top-k relevant chunks via cosine similarity (pure numpy, no vector DB needed).
"""

import numpy as np
from pypdf import PdfReader
from modules.hf_tools import embed_texts


def extract_text_from_pdf(file) -> str:
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
        text += "\n"
    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Splits text into overlapping word-based chunks."""
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def build_index(text: str) -> dict:
    """Chunks the document and embeds each chunk. Returns an index dict."""
    chunks = chunk_text(text)
    if not chunks:
        return {"chunks": [], "embeddings": None}
    embeddings = embed_texts(chunks)
    return {"chunks": chunks, "embeddings": embeddings}


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
    matrix_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    return matrix_norm @ query_norm


def retrieve(query: str, index: dict, top_k: int = 3) -> str:
    """Returns concatenated top-k most relevant chunks for the query."""
    if not index.get("chunks"):
        return ""
    query_vec = embed_texts([query])[0]
    scores = cosine_similarity(query_vec, index["embeddings"])
    top_indices = np.argsort(scores)[::-1][:top_k]
    relevant_chunks = [index["chunks"][i] for i in top_indices]
    return "\n\n---\n\n".join(relevant_chunks)
