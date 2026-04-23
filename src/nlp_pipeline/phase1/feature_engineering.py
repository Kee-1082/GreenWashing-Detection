"""
C2: Word Analysis & Feature Engineering
Extracts linguistic features from sentences to identify vague vs. concrete language.

Features extracted:
- Vague adjective count and ratio
- Concrete noun count and ratio
- Quantifier detection
- Action verb analysis (strong vs. weak)
- Sentence length
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Optional

import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

from nlp_pipeline.config import (
    VAGUE_ADJECTIVES,
    CONCRETE_ENVIRONMENTAL_NOUNS,
    STRONG_ACTION_VERBS,
    WEAK_ACTION_VERBS,
    LABELS
)


@dataclass
class FeatureVector:
    """Feature vector for a single sentence."""
    sentence_id: int
    text: str
    label: str
    source: str
    
    # Vague language features
    vague_adj_count: int
    vague_adj_ratio: float
    
    # Concrete language features
    concrete_noun_count: int
    concrete_noun_ratio: float
    
    # Quantifier features
    has_quantifier: int  # Binary: 0 or 1
    quantifier_count: int
    
    # Action verb features
    strong_verb_count: int
    weak_verb_count: int
    strong_verb_ratio: float
    
    # General features
    sentence_length: int
    unique_word_count: int
    avg_word_length: float


class FeatureExtractor:
    """
    Extracts linguistic features from sentences using spaCy.
    
    Note: Requires spaCy model: python -m spacy download en_core_web_sm
    """
    
    # Quantifier regex pattern
    QUANTIFIER_PATTERN = r'\d+(?:\.\d+)?[\s]?(?:%|metric\s+tons?|kg|tons?|kW|MW|gallons?|liters?)?'
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """Initialize spaCy NLP pipeline and TF-IDF vectorizer."""
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            print(f"⚠️  Model '{model_name}' not found.")
            print(f"Download it with: python -m spacy download {model_name}")
            self.nlp = None
        
        # Initialize TF-IDF vectorizer for text conversion
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            min_df=1,
            max_df=1.0,
            ngram_range=(1, 2),
            lowercase=True,
            stop_words='english'
        )
    
    def extract_features(self, sentence: str, sentence_id: int, label: str, source: str) -> Optional[FeatureVector]:
        """
        Extract all features from a sentence.
        
        Args:
            sentence: Text to analyze
            sentence_id: Unique identifier
            label: Ground truth label
            source: Source of the sentence
            
        Returns:
            FeatureVector or None if extraction fails
        """
        if self.nlp is None:
            return None
        
        doc = self.nlp(sentence)
        
        # Initialize counters
        vague_adj_count = 0
        concrete_noun_count = 0
        strong_verb_count = 0
        weak_verb_count = 0
        quantifier_count = 0
        
        total_adj = 0
        total_noun = 0
        
        # POS tagging and feature extraction
        for token in doc:
            # Adjectives
            if token.pos_ == "ADJ":
                total_adj += 1
                if token.text.lower() in VAGUE_ADJECTIVES:
                    vague_adj_count += 1
            
            # Nouns
            if token.pos_ == "NOUN":
                total_noun += 1
                if token.text.lower() in CONCRETE_ENVIRONMENTAL_NOUNS:
                    concrete_noun_count += 1
            
            # Verbs
            if token.pos_ == "VERB":
                if token.text.lower() in STRONG_ACTION_VERBS:
                    strong_verb_count += 1
                elif token.text.lower() in WEAK_ACTION_VERBS:
                    weak_verb_count += 1
        
        # Quantifier detection
        quantifiers = re.findall(self.QUANTIFIER_PATTERN, sentence)
        quantifier_count = len(quantifiers)
        has_quantifier = 1 if quantifier_count > 0 else 0
        
        # Ratios with safe division
        vague_adj_ratio = vague_adj_count / max(total_adj, 1)
        concrete_noun_ratio = concrete_noun_count / max(total_noun, 1)
        strong_verb_ratio = strong_verb_count / max(strong_verb_count + weak_verb_count, 1)
        
        # General features
        sentence_length = len(doc)
        unique_word_count = len(set(token.text.lower() for token in doc))
        avg_word_length = sum(len(token.text) for token in doc) / max(sentence_length, 1)
        
        return FeatureVector(
            sentence_id=sentence_id,
            text=sentence,
            label=label,
            source=source,
            vague_adj_count=vague_adj_count,
            vague_adj_ratio=round(vague_adj_ratio, 3),
            concrete_noun_count=concrete_noun_count,
            concrete_noun_ratio=round(concrete_noun_ratio, 3),
            has_quantifier=has_quantifier,
            quantifier_count=quantifier_count,
            strong_verb_count=strong_verb_count,
            weak_verb_count=weak_verb_count,
            strong_verb_ratio=round(strong_verb_ratio, 3),
            sentence_length=sentence_length,
            unique_word_count=unique_word_count,
            avg_word_length=round(avg_word_length, 2)
        )
    
    def extract_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract features from all sentences in DataFrame.
        
        Args:
            df: DataFrame with columns: sentence_id, text, label, source
            
        Returns:
            DataFrame with extracted feature vectors
        """
        features_list = []
        
        for idx, row in df.iterrows():
            features = self.extract_features(
                sentence=row["text"],
                sentence_id=row.get("sentence_id", idx),
                label=row.get("label", "unknown"),
                source=row.get("source", "unknown")
            )
            
            if features:
                features_list.append(asdict(features))
        
        return pd.DataFrame(features_list)


class FeatureAnalyzer:
    """Analyze feature importance and distribution."""
    
    @staticmethod
    def analyze_by_label(feature_df: pd.DataFrame) -> dict:
        """
        Analyze feature distributions by label.
        
        Returns statistics about how different labels correlate with features.
        """
        analysis = {}
        
        for label in LABELS:
            label_data = feature_df[feature_df["label"] == label]
            
            if len(label_data) == 0:
                continue
            
            analysis[label] = {
                "count": len(label_data),
                "avg_vague_adj_count": round(label_data["vague_adj_count"].mean(), 2),
                "avg_vague_adj_ratio": round(label_data["vague_adj_ratio"].mean(), 3),
                "avg_concrete_noun_count": round(label_data["concrete_noun_count"].mean(), 2),
                "avg_concrete_noun_ratio": round(label_data["concrete_noun_ratio"].mean(), 3),
                "pct_with_quantifier": round(
                    100 * label_data["has_quantifier"].sum() / len(label_data), 1
                ),
                "avg_strong_verb_ratio": round(label_data["strong_verb_ratio"].mean(), 3),
                "avg_sentence_length": round(label_data["sentence_length"].mean(), 1),
            }
        
        return analysis
    
    @staticmethod
    def identify_important_features(feature_df: pd.DataFrame) -> dict:
        """
        Identify which features best distinguish between labels.
        
        Uses statistical measures to rank feature importance.
        """
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier
        
        # Prepare data
        feature_cols = [
            "vague_adj_count", "vague_adj_ratio",
            "concrete_noun_count", "concrete_noun_ratio",
            "has_quantifier", "quantifier_count",
            "strong_verb_count", "weak_verb_count", "strong_verb_ratio",
            "sentence_length", "unique_word_count", "avg_word_length"
        ]
        
        X = feature_df[feature_cols].fillna(0)
        y = feature_df["label"]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train simple classifier to get feature importance
        clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
        clf.fit(X_scaled, y)
        
        # Get importances
        importance_dict = {
            feature: round(importance, 4)
            for feature, importance in zip(feature_cols, clf.feature_importances_)
        }
        
        # Sort by importance
        sorted_importance = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "feature_importance": dict(sorted_importance),
            "top_5_features": [feat for feat, _ in sorted_importance[:5]]
        }


def generate_feature_report(feature_df: pd.DataFrame) -> str:
    """Generate comprehensive feature analysis report."""
    analyzer = FeatureAnalyzer()
    analysis = analyzer.analyze_by_label(feature_df)
    importance = analyzer.identify_important_features(feature_df)
    
    report = "\n" + "="*80 + "\n"
    report += "FEATURE ENGINEERING REPORT (C2)\n"
    report += "="*80 + "\n\n"
    
    report += "📊 FEATURE STATISTICS BY LABEL:\n\n"
    for label, stats in analysis.items():
        report += f"┌─ {label.upper()}\n"
        report += f"│  Count: {stats['count']}\n"
        report += f"│  Avg Vague Adjectives: {stats['avg_vague_adj_count']} (ratio: {stats['avg_vague_adj_ratio']})\n"
        report += f"│  Avg Concrete Nouns: {stats['avg_concrete_noun_count']} (ratio: {stats['avg_concrete_noun_ratio']})\n"
        report += f"│  With Quantifier: {stats['pct_with_quantifier']}%\n"
        report += f"│  Avg Strong Verb Ratio: {stats['avg_strong_verb_ratio']}\n"
        report += f"│  Avg Sentence Length: {stats['avg_sentence_length']} words\n"
        report += f"└─\n\n"
    
    report += "🎯 FEATURE IMPORTANCE (Top 5):\n"
    for i, feature in enumerate(importance["top_5_features"], 1):
        importance_val = importance["feature_importance"][feature]
        report += f"  {i}. {feature}: {importance_val}\n"
    
    report += "\n" + "="*80 + "\n\n"
    
    return report


if __name__ == "__main__":
    # Test feature extraction
    extractor = FeatureExtractor()
    
    test_sentences = [
        {
            "text": "Reduced CO₂ emissions by 15% in 2022",
            "label": "substantive_claim",
            "source": "test"
        },
        {
            "text": "Committed to sustainability and eco-friendly practices",
            "label": "vague_marketing",
            "source": "test"
        },
        {
            "text": "Total revenue increased to $2.5 billion",
            "label": "financial_data",
            "source": "test"
        }
    ]
    
    test_df = pd.DataFrame(test_sentences)
    features_df = extractor.extract_batch(test_df)
    
    print("Sample Feature Extraction:")
    print(features_df)
    print(generate_feature_report(features_df))
