"""
evaluator/similarity.py

Computes TF-IDF cosine similarity between the generated reply and the gold_reply.
Promoted to core (no longer stretch) because the brief specifically emphasizes
grounding the metric in the dataset.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def evaluate_similarity(
    vectorizer: TfidfVectorizer,
    generated_reply: str,
    gold_reply: str
) -> dict:
    """
    Returns a score (0-1) representing semantic similarity to the actual reply sent.
    We reuse the same TfidfVectorizer fitted on the corpus.
    """
    # Transform both replies
    vecs = vectorizer.transform([generated_reply, gold_reply])
    
    # Compute similarity between them
    sim = cosine_similarity(vecs[0], vecs[1])[0][0]
    
    return {
        "normalized_score": float(sim)
    }
