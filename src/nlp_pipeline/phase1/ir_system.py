from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class IRResult:
    avg_precision_at_k: float
    details: list[dict]


class BasicIRSystem:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        self.doc_matrix = None
        self.docs: pd.DataFrame | None = None

    def index(self, docs_df: pd.DataFrame) -> None:
        self.docs = docs_df.reset_index(drop=True)
        self.doc_matrix = self.vectorizer.fit_transform(self.docs["text"])

    def search(self, query: str, top_k: int = 5) -> pd.DataFrame:
        if self.docs is None or self.doc_matrix is None:
            raise RuntimeError("Index not built.")

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
        ranked_idx = scores.argsort()[::-1][:top_k]

        results = self.docs.iloc[ranked_idx].copy()
        results["score"] = scores[ranked_idx]
        return results


def evaluate_ir_precision_at_k(ir: BasicIRSystem, query_rows: pd.DataFrame, k: int = 5) -> IRResult:
    precisions = []
    details = []

    for _, row in query_rows.iterrows():
        query = row["text"]
        expected_label = row["label"]

        retrieved = ir.search(query=query, top_k=k)
        if len(retrieved) == 0:
            precision = 0.0
        else:
            hits = (retrieved["label"] == expected_label).sum()
            precision = float(hits) / float(k)

        precisions.append(precision)
        details.append(
            {
                "query_id": int(row["id"]),
                "query_label": expected_label,
                "precision_at_k": precision,
            }
        )

    avg = sum(precisions) / len(precisions) if precisions else 0.0
    return IRResult(avg_precision_at_k=avg, details=details)
