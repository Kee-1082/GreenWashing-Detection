"""
Data collection and validation utilities for C1.

This module handles:
- Dataset structure validation
- CSV import/export
- Data quality checks
- Inter-rater agreement calculation (Cohen's kappa)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd
import numpy as np
from sklearn.metrics import cohen_kappa_score

from nlp_pipeline.config import LABELS, MIN_SENTENCES, RAW_DATA_FILE


@dataclass
class DataCheckResult:
    """Result of data validation check."""
    count: int
    labels: List[str]
    valid: bool
    message: str
    label_distribution: dict = None
    inter_rater_agreement: float = None


class DatasetValidator:
    """Validates annotated dataset structure and quality."""
    
    REQUIRED_COLUMNS = {"sentence_id", "text", "label", "source", "sentence_index"}
    VALID_LABELS = set(LABELS)
    
    @staticmethod
    def validate_structure(df: pd.DataFrame) -> dict:
        """
        Validate CSV structure.
        
        Expected columns: sentence_id, text, label, source, sentence_index
        """
        if df.empty:
            return {"valid": False, "message": "DataFrame is empty"}
        
        missing_cols = DatasetValidator.REQUIRED_COLUMNS - set(df.columns)
        if missing_cols:
            return {
                "valid": False,
                "message": f"Missing required columns: {missing_cols}",
                "required_columns": list(DatasetValidator.REQUIRED_COLUMNS)
            }
        
        return {"valid": True}
    
    @staticmethod
    def validate_labels(df: pd.DataFrame) -> dict:
        """Validate that all labels are from valid label set."""
        invalid_labels = set(df["label"].unique()) - DatasetValidator.VALID_LABELS
        
        if invalid_labels:
            return {
                "valid": False,
                "message": f"Invalid labels found: {invalid_labels}",
                "valid_labels": list(DatasetValidator.VALID_LABELS)
            }
        
        return {"valid": True}
    
    @staticmethod
    def validate_text_quality(df: pd.DataFrame) -> dict:
        """Check text quality (non-empty, reasonable length)."""
        # Check for empty texts
        empty_texts = df[df["text"].isna() | (df["text"].str.len() == 0)]
        
        if len(empty_texts) > 0:
            return {
                "valid": False,
                "message": f"Found {len(empty_texts)} empty or null text values"
            }
        
        # Check for very short texts (probably errors)
        short_texts = df[df["text"].str.split().str.len() < 3]
        
        if len(short_texts) > 0:
            print(f"⚠️  Warning: {len(short_texts)} sentences with < 3 words")
        
        return {"valid": True, "short_text_warnings": len(short_texts)}
    
    @staticmethod
    def compute_label_distribution(df: pd.DataFrame) -> dict:
        """Compute label distribution."""
        label_counts = df["label"].value_counts().to_dict()
        total = len(df)
        
        return {
            label: {
                "count": count,
                "percentage": round(100 * count / total, 2)
            }
            for label, count in label_counts.items()
        }
    
    @staticmethod
    def validate_balance(df: pd.DataFrame, tolerance: float = 0.05) -> dict:
        """
        Check if label distribution is reasonably balanced.
        
        Args:
            df: Annotated dataset
            tolerance: Allow ±tolerance from ideal 33.3%
        """
        distribution = DatasetValidator.compute_label_distribution(df)
        ideal = 100.0 / len(LABELS)
        
        imbalanced_labels = []
        for label, stats in distribution.items():
            percentage = stats["percentage"]
            if abs(percentage - ideal) > tolerance * 100:
                imbalanced_labels.append({
                    "label": label,
                    "percentage": percentage,
                    "ideal": ideal,
                    "deviation": abs(percentage - ideal)
                })
        
        return {
            "balanced": len(imbalanced_labels) == 0,
            "imbalanced_labels": imbalanced_labels,
            "distribution": distribution
        }


class InterRaterAgreement:
    """Compute inter-rater agreement metrics."""
    
    @staticmethod
    def compute_cohens_kappa(annotations1: pd.Series, annotations2: pd.Series) -> float:
        """
        Compute Cohen's kappa between two annotators.
        
        Args:
            annotations1: First annotator's labels
            annotations2: Second annotator's labels
            
        Returns:
            Cohen's kappa score (0-1, where 0.80+ is good agreement)
        """
        # Convert labels to numeric codes
        label_mapping = {label: i for i, label in enumerate(LABELS)}
        codes1 = annotations1.map(label_mapping)
        codes2 = annotations2.map(label_mapping)
        
        return cohen_kappa_score(codes1, codes2)
    
    @staticmethod
    def compute_pairwise_agreement(annotations_df: pd.DataFrame, sample_size: int = None) -> dict:
        """
        Compute pairwise Cohen's kappa between all annotators.
        
        Args:
            annotations_df: DataFrame with columns for each annotator
            sample_size: Optionally compute on sample (for 10% validation set)
        """
        if sample_size:
            annotations_df = annotations_df.sample(n=min(sample_size, len(annotations_df)))
        
        annotators = annotations_df.columns
        pairwise_agreements = {}
        
        for i, ann1 in enumerate(annotators):
            for ann2 in annotators[i+1:]:
                pair_name = f"{ann1} vs {ann2}"
                kappa = InterRaterAgreement.compute_cohens_kappa(
                    annotations_df[ann1],
                    annotations_df[ann2]
                )
                pairwise_agreements[pair_name] = kappa
        
        return {
            "pairwise_kappas": pairwise_agreements,
            "mean_kappa": np.mean(list(pairwise_agreements.values())),
            "min_kappa": np.min(list(pairwise_agreements.values())),
            "max_kappa": np.max(list(pairwise_agreements.values())),
        }


def load_annotated_dataset(csv_path: Path) -> tuple[pd.DataFrame, DataCheckResult]:
    """
    Load and validate annotated dataset.
    
    Args:
        csv_path: Path to annotated_sentences.csv
        
    Returns:
        Tuple of (DataFrame, validation result)
    """
    if not csv_path.exists():
        result = DataCheckResult(
            count=0,
            labels=[],
            valid=False,
            message=f"File not found: {csv_path}"
        )
        return pd.DataFrame(), result
    
    try:
        df = pd.read_csv(csv_path)
        
        # Run validation checks
        structure_check = DatasetValidator.validate_structure(df)
        if not structure_check["valid"]:
            result = DataCheckResult(
                count=0,
                labels=[],
                valid=False,
                message=structure_check["message"]
            )
            return df, result
        
        label_check = DatasetValidator.validate_labels(df)
        if not label_check["valid"]:
            result = DataCheckResult(
                count=0,
                labels=[],
                valid=False,
                message=label_check["message"]
            )
            return df, result
        
        text_check = DatasetValidator.validate_text_quality(df)
        if not text_check["valid"]:
            result = DataCheckResult(
                count=len(df),
                labels=list(df["label"].unique()),
                valid=False,
                message=text_check["message"]
            )
            return df, result
        
        distribution = DatasetValidator.compute_label_distribution(df)
        balance_check = DatasetValidator.validate_balance(df)
        
        result = DataCheckResult(
            count=len(df),
            labels=list(df["label"].unique()),
            valid=True,
            message=f"✓ Dataset valid: {len(df)} sentences across {df['source'].nunique()} sources",
            label_distribution=distribution
        )
        
        return df, result
        
    except Exception as e:
        result = DataCheckResult(
            count=0,
            labels=[],
            valid=False,
            message=f"Error loading dataset: {str(e)}"
        )
        return pd.DataFrame(), result


def print_dataset_report(csv_path: Path = RAW_DATA_FILE):
    """Print comprehensive dataset validation report."""
    print("\n" + "="*80)
    print("DATASET VALIDATION REPORT (C1)")
    print("="*80 + "\n")
    
    df, result = load_annotated_dataset(csv_path)
    
    print(f"File: {csv_path}")
    print(f"Status: {'✓ VALID' if result.valid else '✗ INVALID'}")
    print(f"Message: {result.message}\n")
    
    if result.valid:
        print(f"Total Sentences: {result.count}")
        print(f"Unique Sources: {df['source'].nunique()}")
        print(f"\nLabel Distribution:")
        for label, stats in result.label_distribution.items():
            print(f"  • {label}: {stats['count']} ({stats['percentage']}%)")
        
        print(f"\nBalance Check:")
        balance = DatasetValidator.validate_balance(df)
        if balance["balanced"]:
            print("  ✓ Dataset is well-balanced")
        else:
            print("  ⚠️  Imbalanced labels detected:")
            for item in balance["imbalanced_labels"]:
                print(f"     - {item['label']}: {item['percentage']}% (ideal: {item['ideal']}%)")
    
    print("\n" + "="*80 + "\n")


def load_and_validate_dataset(path: Path = RAW_DATA_FILE) -> tuple[pd.DataFrame, DataCheckResult]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    required = {"id", "text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].str.lower().str.strip()

    unknown = sorted(set(df["label"]) - set(LABELS))
    if unknown:
        raise ValueError(f"Unknown labels detected: {unknown}")

    if len(df) < MIN_SENTENCES:
        raise ValueError(
            f"Need at least {MIN_SENTENCES} sentences, found {len(df)}."
        )

    result = DataCheckResult(count=len(df), labels=sorted(df["label"].unique().tolist()))
    return df, result
