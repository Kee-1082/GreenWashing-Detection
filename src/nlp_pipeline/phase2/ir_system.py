"""
C4: Information Retrieval System
IR system for querying greenwashing indicators across corporate reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib

from nlp_pipeline.config import (
    TF_IDF_VECTORIZER_FILE,
    DOCUMENT_INDEX_FILE,
    LABELS,
    SEARCH_RESULT_LIMIT,
    MIN_SIMILARITY_THRESHOLD
)


@dataclass
class SearchResult:
    """Single search result."""
    rank: int
    sentence: str
    company: str
    year: int
    label: str
    confidence: float
    risk_score: float
    source_file: str
    similarity_score: float


class GreenwashingIRSystem:
    """
    Information Retrieval System for greenwashing detection.
    
    Supports:
    - Keyword-based search
    - Company comparison
    - Cross-company leaderboards
    """
    
    def __init__(self, min_similarity: float = MIN_SIMILARITY_THRESHOLD):
        self.vectorizer = None
        self.tfidf_matrix = None
        self.document_index = []
        self.min_similarity = min_similarity
    
    def build_index(
        self,
        feature_df: pd.DataFrame,
        metadata_df: pd.DataFrame
    ) -> dict:
        """
        Build TF-IDF index from sentences.
        
        Args:
            feature_df: Feature vectors with text and predictions
            metadata_df: Document metadata (company, year, source, etc.)
            
        Returns:
            Index statistics
        """
        # Build TF-IDF vectorizer
        self.vectorizer = TfidfVectorizer(
            max_features=1000,
            stop_words='english',
            ngram_range=(1, 2)
        )
        
        # Fit on all sentences
        self.tfidf_matrix = self.vectorizer.fit_transform(feature_df["text"].values)
        
        # Build document index
        self.document_index = []
        for idx, (_, feat_row) in enumerate(feature_df.iterrows()):
            doc_entry = {
                "idx": idx,
                "sentence_id": feat_row.get("sentence_id", idx),
                "text": feat_row["text"],
                "label": feat_row.get("label", "unknown"),
                "confidence": feat_row.get("confidence", 0.5),
                "company": metadata_df.iloc[idx].get("company", "Unknown") if idx < len(metadata_df) else "Unknown",
                "year": metadata_df.iloc[idx].get("year", 0) if idx < len(metadata_df) else 0,
                "sector": metadata_df.iloc[idx].get("sector", "Unknown") if idx < len(metadata_df) else "Unknown",
                "source_file": metadata_df.iloc[idx].get("source_file", "unknown") if idx < len(metadata_df) else "unknown",
            }
            self.document_index.append(doc_entry)
        
        stats = {
            "total_documents": len(self.document_index),
            "vocabulary_size": len(self.vectorizer.get_feature_names_out()),
            "matrix_shape": self.tfidf_matrix.shape
        }
        
        return stats
    
    def search(self, query: str, limit: int = SEARCH_RESULT_LIMIT) -> List[SearchResult]:
        """
        Search for sentences related to query.
        
        Args:
            query: Search query
            limit: Max number of results
            
        Returns:
            List of SearchResult objects
        """
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Vectorize query
        query_vector = self.vectorizer.transform([query])
        
        # Compute similarities
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Filter by minimum threshold
        valid_indices = np.where(similarities >= self.min_similarity)[0]
        
        # Sort by similarity descending
        sorted_indices = valid_indices[np.argsort(-similarities[valid_indices])]
        
        # Build results
        results = []
        for rank, idx in enumerate(sorted_indices[:limit], 1):
            doc = self.document_index[idx]
            
            # Compute greenwashing risk score
            label = doc["label"]
            confidence = doc["confidence"]
            similarity = float(similarities[idx])
            
            risk_score = self._compute_risk_score(label, confidence, similarity)
            
            result = SearchResult(
                rank=rank,
                sentence=doc["text"],
                company=doc["company"],
                year=doc["year"],
                label=label,
                confidence=confidence,
                risk_score=risk_score,
                source_file=doc["source_file"],
                similarity_score=similarity
            )
            results.append(result)
        
        return results
    
    def _compute_risk_score(
        self,
        label: str,
        confidence: float,
        similarity: float
    ) -> float:
        """
        Compute greenwashing risk score.
        
        Higher score = higher risk of greenwashing.
        Weights: 40% text similarity, 60% model confidence * label weight
        """
        label_weights = {
            "vague_marketing": 0.8,
            "substantive_claim": 0.2,
            "financial_data": 0.1
        }
        
        label_weight = label_weights.get(label, 0.5)
        risk = (0.4 * similarity) + (0.6 * confidence * label_weight)
        
        return round(risk, 4)
    
    def company_greenwashing_score(
        self,
        company: str,
        year: Optional[int] = None
    ) -> dict:
        """
        Compute greenwashing risk score for a company.
        
        Args:
            company: Company name
            year: Optional specific year
            
        Returns:
            Company statistics and greenwashing score
        """
        # Filter documents
        relevant_docs = [
            doc for doc in self.document_index
            if doc["company"].lower() == company.lower()
        ]
        
        if year:
            relevant_docs = [doc for doc in relevant_docs if doc["year"] == year]
        
        if not relevant_docs:
            return {"error": f"No documents found for {company}"}
        
        # Count labels
        label_counts = {}
        total_risk = 0
        for label in LABELS:
            count = sum(1 for doc in relevant_docs if doc["label"] == label)
            label_counts[label] = count
            # Weight by risk
            label_weight = {"vague_marketing": 0.8, "substantive_claim": 0.2, "financial_data": 0.1}.get(label, 0.5)
            total_risk += count * label_weight
        
        total = len(relevant_docs)
        
        return {
            "company": company,
            "year": year,
            "total_sentences": total,
            "label_distribution": label_counts,
            "substantive_claim_ratio": round(label_counts.get("substantive_claim", 0) / total, 3),
            "vague_marketing_ratio": round(label_counts.get("vague_marketing", 0) / total, 3),
            "financial_data_ratio": round(label_counts.get("financial_data", 0) / total, 3),
            "greenwashing_risk": round(total_risk / total, 3)
        }
    
    def leaderboard(
        self,
        sector: Optional[str] = None,
        year: Optional[int] = None,
        metric: str = "greenwashing_risk"
    ) -> dict:
        """
        Generate cross-company leaderboard.
        
        Args:
            sector: Filter by sector
            year: Filter by year
            metric: Ranking metric (greenwashing_risk or substantive_claim_ratio)
            
        Returns:
            Ranked list of companies
        """
        # Get unique companies
        companies = set(doc["company"] for doc in self.document_index)
        
        scores = []
        for company in companies:
            score_dict = self.company_greenwashing_score(company, year)
            
            if "error" not in score_dict:
                if sector and score_dict.get("sector") != sector:
                    continue
                
                scores.append(score_dict)
        
        # Sort by metric
        metric_key = metric
        scores.sort(key=lambda x: x[metric_key])
        
        # Rank
        ranked = []
        for rank, score in enumerate(scores, 1):
            score["rank"] = rank
            ranked.append(score)
        
        return {
            "metric": metric,
            "sector": sector,
            "year": year,
            "companies": ranked
        }
    
    def save(self, vectorizer_path: Path = TF_IDF_VECTORIZER_FILE):
        """Save TF-IDF vectorizer."""
        vectorizer_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectorizer, vectorizer_path)
        print(f"✓ Vectorizer saved to {vectorizer_path}")
    
    def load(self, vectorizer_path: Path = TF_IDF_VECTORIZER_FILE):
        """Load TF-IDF vectorizer."""
        if not vectorizer_path.exists():
            raise FileNotFoundError(f"Vectorizer not found at {vectorizer_path}")
        
        self.vectorizer = joblib.load(vectorizer_path)
        print(f"✓ Vectorizer loaded from {vectorizer_path}")


def generate_ir_report(search_results: List[SearchResult]) -> str:
    """Generate IR search results report."""
    report = "\n" + "="*80 + "\n"
    report += "SEARCH RESULTS REPORT (C4)\n"
    report += "="*80 + "\n\n"
    
    if not search_results:
        report += "No results found.\n"
        return report
    
    for result in search_results:
        report += f"┌─ Rank #{result.rank}\n"
        report += f"│  Sentence: {result.sentence[:100]}...\n"
        report += f"│  Company: {result.company} ({result.year})\n"
        report += f"│  Label: {result.label}\n"
        report += f"│  Model Confidence: {result.confidence}\n"
        report += f"│  Text Similarity: {result.similarity_score:.4f}\n"
        report += f"│  Greenwashing Risk: {result.risk_score:.4f}\n"
        report += f"└─\n\n"
    
    report += "="*80 + "\n\n"
    
    return report


if __name__ == "__main__":
    print("IR System module loaded. Use GreenwashingIRSystem for search operations.")
