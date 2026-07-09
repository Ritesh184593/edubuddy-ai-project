"""
hf_tools.py

Utility functions for EduBuddy AI.

Uses:
- SentenceTransformers (local) for embeddings (RAG)
- Simple rule-based sentiment detection
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# Load embedding model once
_embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed_texts(texts: list[str]) -> np.ndarray:
    """
    Generate embeddings for a list of texts.

    Returns:
        numpy.ndarray of shape (n_texts, embedding_dim)
    """
    embeddings = _embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings


def summarize_text(text: str, max_length: int = 150, min_length: int = 40) -> str:
    """
    Placeholder summarizer.

    Summarization should now be handled by Gemini.
    """
    raise NotImplementedError(
        "Summarization is now handled by Gemini. "
        "Call your Gemini client instead."
    )


def check_sentiment(text: str) -> dict:
    """
    Simple sentiment detector.

    Returns:
        {
            "label": "POSITIVE" or "NEGATIVE",
            "score": float
        }
    """

    text = text.lower()

    negative_words = [
        "sad",
        "angry",
        "hate",
        "frustrated",
        "confused",
        "difficult",
        "hard",
        "stress",
        "depressed",
        "upset",
        "can't",
        "cannot",
    ]

    positive_words = [
        "happy",
        "great",
        "good",
        "love",
        "awesome",
        "excellent",
        "understood",
        "easy",
        "thanks",
    ]

    negative_score = sum(word in text for word in negative_words)
    positive_score = sum(word in text for word in positive_words)

    if negative_score > positive_score:
        return {
            "label": "NEGATIVE",
            "score": round(
                negative_score / (negative_score + positive_score + 1),
                2,
            ),
        }

    return {
        "label": "POSITIVE",
        "score": round(
            positive_score / (negative_score + positive_score + 1),
            2,
        ),
    }