"""
retrieval/retriever.py

Retrieves the top-k most similar (incoming_email, gold_reply) pairs from the dataset
using TF-IDF cosine similarity. 

Why TF-IDF instead of embeddings (SentenceTransformers/OpenAI)?
- Zero network calls during evaluation
- No GPU requirement
- Extremely fast for a ~30-50 record dataset
- Deterministic behavior
(Note this trade-off explicitly in the README!)
"""
from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class Retriever:
    def __init__(self, dataset_path: Path):
        self.dataset_path = dataset_path
        self.vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
        self.records: list[dict] = []
        self.tfidf_matrix = None
        self._fit()

    def _fit(self):
        """Load dataset and fit the TF-IDF vectorizer on the incoming_email fields."""
        if not self.dataset_path.exists():
            return

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                self.records.append(json.loads(line))

        if not self.records:
            return

        corpus = [r["incoming_email"] for r in self.records]
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query_email: str, k: int = 3, exclude_id: str | None = None) -> list[dict]:
        """
        Return the top-k most similar historical records.
        exclude_id prevents returning the exact same email if running eval on the dataset itself.
        """
        if self.tfidf_matrix is None or not self.records:
            return []

        query_vec = self.vectorizer.transform([query_email])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        # Sort descending
        ranked_indices = similarities.argsort()[::-1]

        results = []
        for idx in ranked_indices:
            if len(results) >= k:
                break
            record = self.records[idx]
            if exclude_id and record.get("id") == exclude_id:
                continue
            results.append(record)

        return results
