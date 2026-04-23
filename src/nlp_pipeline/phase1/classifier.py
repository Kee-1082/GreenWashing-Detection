"""
C3: Classification Model (Naive Bayes)
Trains and evaluates a Naive Bayes classifier for greenwashing detection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    accuracy_score
)
import joblib

from nlp_pipeline.config import LABELS, CLASSIFIER_MODEL_FILE, SCALER_FILE, METRICS_FILE


class ClassifierTrainer:
    """Train and evaluate Naive Bayes classifier."""
    
    FEATURE_COLUMNS = [
        "vague_adj_count", "vague_adj_ratio",
        "concrete_noun_count", "concrete_noun_ratio",
        "has_quantifier", "quantifier_count",
        "strong_verb_count", "weak_verb_count", "strong_verb_ratio",
        "sentence_length", "unique_word_count", "avg_word_length"
    ]
    
    def __init__(self):
        self.model = GaussianNB()
        self.scaler = StandardScaler()
        self.is_trained = False
        self.label_to_idx = {label: i for i, label in enumerate(LABELS)}
        self.idx_to_label = {i: label for label, i in self.label_to_idx.items()}
    
    def prepare_data(
        self,
        feature_df: pd.DataFrame,
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_state: int = 42
    ) -> Tuple[dict, dict]:
        """
        Prepare train/validation/test splits.
        
        Args:
            feature_df: Feature vector DataFrame
            test_size: Fraction for test set
            val_size: Fraction for validation set
            random_state: Random seed
            
        Returns:
            Tuple of (data_splits, info)
        """
        # Remove rows with missing values
        df_clean = feature_df.dropna(subset=self.FEATURE_COLUMNS + ["label"])
        
        X = df_clean[self.FEATURE_COLUMNS].values
        y = df_clean["label"].values
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=random_state
        )
        
        # Second split: separate validation from training
        val_test_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_test_ratio,
            stratify=y_temp,
            random_state=random_state
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        data_splits = {
            "train": {"X": X_train_scaled, "y": y_train},
            "val": {"X": X_val_scaled, "y": y_val},
            "test": {"X": X_test_scaled, "y": y_test},
        }
        
        info = {
            "total_samples": len(df_clean),
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test),
            "train_ratio": round(len(X_train) / len(df_clean), 3),
            "val_ratio": round(len(X_val) / len(df_clean), 3),
            "test_ratio": round(len(X_test) / len(df_clean), 3),
        }
        
        return data_splits, info
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> dict:
        """
        Train Naive Bayes model.
        
        Args:
            X_train: Training feature vectors (scaled)
            y_train: Training labels
            
        Returns:
            Training metrics
        """
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        y_pred = self.model.predict(X_train)
        accuracy = accuracy_score(y_train, y_pred)
        
        return {
            "model": "GaussianNB",
            "train_accuracy": round(accuracy, 4),
            "training_complete": True
        }
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test set.
        
        Args:
            X_test: Test feature vectors (scaled)
            y_test: Test labels
            
        Returns:
            Comprehensive evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        y_pred = self.model.predict(X_test)
        
        # Compute metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, average=None, labels=LABELS
        )
        
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_test, y_pred, average="weighted"
        )
        
        accuracy = accuracy_score(y_test, y_pred)
        conf_matrix = confusion_matrix(y_test, y_pred, labels=LABELS)
        
        metrics = {
            "accuracy": round(accuracy, 4),
            "weighted_precision": round(precision_weighted, 4),
            "weighted_recall": round(recall_weighted, 4),
            "weighted_f1": round(f1_weighted, 4),
            "by_label": {}
        }
        
        for label, p, r, f in zip(LABELS, precision, recall, f1):
            metrics["by_label"][label] = {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f), 4),
                "support": int(support[LABELS.index(label)])
            }
        
        metrics["confusion_matrix"] = conf_matrix.tolist()
        
        return metrics
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions on new data.
        
        Args:
            X: Feature vectors (must be scaled with self.scaler)
            
        Returns:
            Tuple of (predictions, probabilities)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        return predictions, probabilities
    
    def save(self, model_path: Path = CLASSIFIER_MODEL_FILE, scaler_path: Path = SCALER_FILE):
        """Save trained model and scaler."""
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        joblib.dump(self.model, model_path)
        joblib.dump(self.scaler, scaler_path)
        
        print(f"✓ Model saved to {model_path}")
        print(f"✓ Scaler saved to {scaler_path}")
    
    def load(self, model_path: Path = CLASSIFIER_MODEL_FILE, scaler_path: Path = SCALER_FILE):
        """Load trained model and scaler."""
        if not model_path.exists() or not scaler_path.exists():
            raise FileNotFoundError(f"Model files not found at {model_path} or {scaler_path}")
        
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.is_trained = True
        
        print(f"✓ Model loaded from {model_path}")
        print(f"✓ Scaler loaded from {scaler_path}")


class GreenwashingClassifier:
    """High-level interface for greenwashing detection."""
    
    def __init__(self, model_path: Path = CLASSIFIER_MODEL_FILE, scaler_path: Path = SCALER_FILE):
        self.trainer = ClassifierTrainer()
        self.model_path = model_path
        self.scaler_path = scaler_path
        
        # Try to load existing model
        if model_path.exists() and scaler_path.exists():
            self.trainer.load(model_path, scaler_path)
    
    def classify(self, text: str, features: dict) -> dict:
        """
        Classify a single sentence.
        
        Args:
            text: Original text
            features: Feature vector dict (from FeatureExtractor)
            
        Returns:
            Classification result with confidence scores
        """
        if not self.trainer.is_trained:
            raise ValueError("Model not trained. Please train or load a model first.")
        
        # Extract feature values in correct order
        feature_values = np.array([
            features.get(col, 0) for col in ClassifierTrainer.FEATURE_COLUMNS
        ]).reshape(1, -1)
        
        # Scale features
        X_scaled = self.trainer.scaler.transform(feature_values)
        
        # Predict
        pred = self.trainer.model.predict(X_scaled)[0]
        proba = self.trainer.model.predict_proba(X_scaled)[0]
        
        # Handle both string and integer predictions
        if isinstance(pred, str):
            predicted_label = pred
            # Find the index of this label in the classes array
            pred_idx = list(self.trainer.model.classes_).index(pred)
        else:
            pred_idx = pred
            predicted_label = self.trainer.idx_to_label.get(pred_idx, "unknown")
        
        result = {
            "text": text,
            "predicted_label": predicted_label,
            "confidence": round(float(proba[pred_idx]), 4),
            "probabilities": {
                label: round(float(prob), 4)
                for label, prob in zip(self.trainer.model.classes_, proba)
            }
        }
        
        return result
    
    def batch_classify(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        Classify multiple sentences.
        
        Args:
            feature_df: DataFrame with feature vectors
            
        Returns:
            DataFrame with predictions and probabilities
        """
        if not self.trainer.is_trained:
            raise ValueError("Model not trained.")
        
        results = []
        for _, row in feature_df.iterrows():
            feature_dict = row.to_dict()
            pred_result = self.classify(row["text"], feature_dict)
            results.append(pred_result)
        
        return pd.DataFrame(results)


def generate_training_report(metrics: dict, data_info: dict) -> str:
    """Generate comprehensive training report."""
    report = "\n" + "="*80 + "\n"
    report += "MODEL TRAINING REPORT (C3)\n"
    report += "="*80 + "\n\n"
    
    report += "📊 DATA SPLITS:\n"
    report += f"  Total samples: {data_info['total_samples']}\n"
    report += f"  Train: {data_info['train_samples']} ({data_info['train_ratio']})\n"
    report += f"  Validation: {data_info['val_samples']} ({data_info['val_ratio']})\n"
    report += f"  Test: {data_info['test_samples']} ({data_info['test_ratio']})\n\n"
    
    report += "📈 OVERALL METRICS:\n"
    report += f"  Accuracy: {metrics['accuracy']}\n"
    report += f"  Precision (weighted): {metrics['weighted_precision']}\n"
    report += f"  Recall (weighted): {metrics['weighted_recall']}\n"
    report += f"  F1-Score (weighted): {metrics['weighted_f1']}\n\n"
    
    report += "🎯 PER-LABEL METRICS:\n"
    for label, label_metrics in metrics["by_label"].items():
        report += f"\n  {label.upper()}:\n"
        report += f"    Precision: {label_metrics['precision']}\n"
        report += f"    Recall: {label_metrics['recall']}\n"
        report += f"    F1-Score: {label_metrics['f1']}\n"
        report += f"    Support: {label_metrics['support']}\n"
    
    report += "\n" + "="*80 + "\n\n"
    
    return report


if __name__ == "__main__":
    print("Classifier module loaded. Use GreenwashingClassifier for inference.")

