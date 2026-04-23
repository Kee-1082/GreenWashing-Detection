"""
Integration Tests & System Validation
Tests all components work together correctly.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from nlp_pipeline.config import (
    LABELS,
    VAGUE_ADJECTIVES,
    CONCRETE_ENVIRONMENTAL_NOUNS,
    STRONG_ACTION_VERBS,
    WEAK_ACTION_VERBS
)
from nlp_pipeline.phase1.data_collection import (
    DatasetValidator,
    load_annotated_dataset
)
from nlp_pipeline.phase1.feature_engineering import (
    FeatureExtractor,
    FeatureAnalyzer
)
from nlp_pipeline.phase1.classifier import (
    ClassifierTrainer,
    GreenwashingClassifier
)
from nlp_pipeline.phase2.ir_system import GreenwashingIRSystem


class TestDataValidation:
    """Test data validation functions."""
    
    def test_required_columns_present(self):
        """Verify dataset has all required columns."""
        df = pd.DataFrame({
            "sentence_id": [1, 2],
            "text": ["Test 1", "Test 2"],
            "label": ["substantive_claim", "vague_marketing"],
            "source": ["test.pdf", "test.pdf"],
            "sentence_index": [0, 1]
        })
        
        result = DatasetValidator.validate_structure(df)
        assert result["valid"] == True
    
    def test_missing_columns_detected(self):
        """Verify missing columns are detected."""
        df = pd.DataFrame({
            "sentence_id": [1, 2],
            "text": ["Test 1", "Test 2"]
        })
        
        result = DatasetValidator.validate_structure(df)
        assert result["valid"] == False
        assert "Missing required columns" in result["message"]
    
    def test_invalid_labels_detected(self):
        """Verify invalid labels are caught."""
        df = pd.DataFrame({
            "sentence_id": [1, 2],
            "text": ["Test 1", "Test 2"],
            "label": ["invalid_label", "substantive_claim"],
            "source": ["test.pdf", "test.pdf"],
            "sentence_index": [0, 1]
        })
        
        result = DatasetValidator.validate_labels(df)
        assert result["valid"] == False
    
    def test_label_distribution_computed(self):
        """Verify label distribution is calculated correctly."""
        df = pd.DataFrame({
            "label": ["substantive_claim"] * 3 + ["vague_marketing"] * 2 + ["financial_data"] * 1
        })
        
        dist = DatasetValidator.compute_label_distribution(df)
        
        assert dist["substantive_claim"]["count"] == 3
        assert dist["vague_marketing"]["count"] == 2
        assert dist["financial_data"]["count"] == 1
        assert dist["substantive_claim"]["percentage"] == 50.0


class TestFeatureExtraction:
    """Test feature engineering pipeline."""
    
    def test_feature_extractor_initialization(self):
        """Verify feature extractor loads spaCy model."""
        extractor = FeatureExtractor()
        assert extractor.nlp is not None
        assert extractor.vectorizer is not None
    
    def test_single_feature_extraction(self):
        """Test extracting features from single sentence."""
        extractor = FeatureExtractor()
        
        text = "Reduced carbon emissions by 25 metric tons"
        features = extractor.extract_features(
            text, 
            sentence_id=1,
            label="substantive_claim",
            source="test"
        )
        
        assert features is not None
        assert features.text == text
        assert features.label == "substantive_claim"
        assert features.sentence_length > 0
        assert hasattr(features, 'vague_adj_count')
        assert hasattr(features, 'concrete_noun_count')
        assert hasattr(features, 'has_quantifier')
    
    def test_quantifier_detection(self):
        """Test quantifier regex pattern."""
        extractor = FeatureExtractor()
        
        # With quantifier
        features1 = extractor.extract_features(
            "Reduced by 25%",
            sentence_id=1,
            label="substantive_claim",
            source="test"
        )
        assert features1.has_quantifier == 1
        
        # Without quantifier
        features2 = extractor.extract_features(
            "Committed to reduction",
            sentence_id=2,
            label="vague_marketing",
            source="test"
        )
        assert features2.has_quantifier == 0
    
    def test_batch_extraction(self):
        """Test extracting features from multiple sentences."""
        extractor = FeatureExtractor()
        
        df = pd.DataFrame({
            "sentence_id": [1, 2, 3],
            "text": [
                "Reduced carbon by 30%",
                "Committed to sustainability",
                "Revenue: $5B"
            ],
            "label": ["substantive_claim", "vague_marketing", "financial_data"],
            "source": ["test.pdf", "test.pdf", "test.pdf"]
        })
        
        features_df = extractor.extract_batch(df)
        
        assert len(features_df) == 3
        assert "vague_adj_count" in features_df.columns
        assert "sentence_length" in features_df.columns


class TestClassifier:
    """Test classification model."""
    
    def test_classifier_initialization(self):
        """Verify classifier initializes correctly."""
        trainer = ClassifierTrainer()
        assert trainer.model is not None
        assert trainer.scaler is not None
        assert trainer.is_trained == False
    
    def test_data_preparation(self):
        """Test train/val/test split."""
        trainer = ClassifierTrainer()
        
        # Create dummy feature data
        X = np.random.randn(100, 12)
        y = np.random.choice(LABELS, 100)
        
        df = pd.DataFrame(X, columns=trainer.FEATURE_COLUMNS)
        df["label"] = y
        
        splits, info = trainer.prepare_data(df)
        
        assert "train" in splits
        assert "val" in splits
        assert "test" in splits
        assert info["total_samples"] == 100
        assert 0.6 < info["train_ratio"] < 0.8  # ~70% train
    
    def test_model_training(self):
        """Test model training process."""
        trainer = ClassifierTrainer()
        
        # Create dummy data
        X_train = np.random.randn(50, 12)
        y_train = np.random.choice(LABELS, 50)
        
        result = trainer.train(X_train, y_train)
        
        assert trainer.is_trained == True
        assert "train_accuracy" in result
        assert 0 <= result["train_accuracy"] <= 1
    
    def test_model_prediction(self):
        """Test model prediction."""
        trainer = ClassifierTrainer()
        
        # Train on dummy data
        X_train = np.random.randn(50, 12)
        y_train = np.random.choice(LABELS, 50)
        trainer.train(X_train, y_train)
        
        # Predict
        X_test = np.random.randn(10, 12)
        predictions, probabilities = trainer.predict(X_test)
        
        assert len(predictions) == 10
        assert probabilities.shape == (10, 3)  # 3 labels
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)


class TestIRSystem:
    """Test Information Retrieval system."""
    
    def test_ir_initialization(self):
        """Verify IR system initializes."""
        ir = GreenwashingIRSystem()
        assert ir.vectorizer is None
        assert ir.document_index == []
    
    def test_index_building(self):
        """Test building TF-IDF index."""
        ir = GreenwashingIRSystem()
        
        # Create dummy data
        feature_df = pd.DataFrame({
            "text": [
                "Reduced carbon emissions",
                "Committed to sustainability",
                "Revenue increased"
            ],
            "label": ["substantive_claim", "vague_marketing", "financial_data"],
            "confidence": [0.9, 0.7, 0.8]
        })
        
        metadata_df = pd.DataFrame({
            "company": ["CompA", "CompB", "CompC"],
            "year": [2023, 2023, 2023],
            "sector": ["Energy", "Tech", "Utilities"],
            "source_file": ["a.pdf", "b.pdf", "c.pdf"]
        })
        
        stats = ir.build_index(feature_df, metadata_df)
        
        assert stats["total_documents"] == 3
        assert stats["vocabulary_size"] > 0
        assert len(ir.document_index) == 3
    
    def test_similarity_search(self):
        """Test searching with similarity."""
        ir = GreenwashingIRSystem()
        
        feature_df = pd.DataFrame({
            "text": [
                "Reduced carbon emissions by 25%",
                "Eco-friendly commitment",
                "Total assets: $1B"
            ],
            "label": ["substantive_claim", "vague_marketing", "financial_data"],
            "confidence": [0.9, 0.7, 0.8]
        })
        
        metadata_df = pd.DataFrame({
            "company": ["CompA", "CompB", "CompC"],
            "year": [2023, 2023, 2023],
            "sector": ["Energy", "Tech", "Utilities"],
            "source_file": ["a.pdf", "b.pdf", "c.pdf"]
        })
        
        ir.build_index(feature_df, metadata_df)
        results = ir.search("carbon reduction", limit=3)
        
        assert len(results) <= 3
        assert all(hasattr(r, 'risk_score') for r in results)
        assert all(0 <= r.similarity_score <= 1 for r in results)
    
    def test_company_scoring(self):
        """Test company risk scoring."""
        ir = GreenwashingIRSystem()
        
        feature_df = pd.DataFrame({
            "text": [
                "Reduced by 25%",
                "Committed to reduction",
                "Revenue: $1B"
            ] * 4,  # Repeat for 12 sentences
            "label": ["substantive_claim", "vague_marketing", "financial_data"] * 4,
            "confidence": [0.9, 0.7, 0.8] * 4
        })
        
        metadata_df = pd.DataFrame({
            "company": ["TestCorp"] * 12,
            "year": [2023] * 12,
            "sector": ["Energy"] * 12,
            "source_file": ["test.pdf"] * 12
        })
        
        ir.build_index(feature_df, metadata_df)
        score = ir.company_greenwashing_score("TestCorp", 2023)
        
        assert "total_sentences" in score
        assert "greenwashing_risk" in score
        assert score["total_sentences"] == 12


class TestEndToEnd:
    """End-to-end integration tests."""
    
    def test_full_pipeline_with_dummy_data(self):
        """Test complete pipeline with synthetic data."""
        
        # 1. Create dataset
        df = pd.DataFrame({
            "sentence_id": range(1, 21),
            "text": [
                "Reduced CO2 by 25%",
                "Committed to sustainability",
                "Revenue: $5B",
                "Achieved zero waste",
                "Eco-friendly initiative",
                "Employee count: 1000",
                "Eliminated plastic use",
                "Supporting green projects",
                "Assets: $10B",
                "Renewable energy transition",
                "Progressive policies",
                "Operating profit: $500M",
                "Reduced water consumption",
                "Exploring sustainability",
                "Market share: 30%",
                "Carbon neutral by 2030",
                "Building green buildings",
                "Net income: $2B",
                "Enhanced environmental programs",
                "Financial data: costs down"
            ] * 1,  # Make sure we have enough
            "label": (
                ["substantive_claim"] * 6 +
                ["vague_marketing"] * 7 +
                ["financial_data"] * 7
            ),
            "source": ["test.pdf"] * 20,
            "sentence_index": range(20)
        })
        
        # 2. Validate
        validator_result = DatasetValidator.validate_structure(df)
        assert validator_result["valid"] == True
        
        # 3. Extract features
        extractor = FeatureExtractor()
        if extractor.nlp:
            features_df = extractor.extract_batch(df)
            assert len(features_df) == 20
            
            # 4. Train classifier
            trainer = ClassifierTrainer()
            splits, info = trainer.prepare_data(features_df)
            assert info["train_samples"] > 0
            
            # 5. Build IR index
            metadata_df = pd.DataFrame({
                "company": ["TestCorp"] * 20,
                "year": [2023] * 20,
                "sector": ["Energy"] * 20,
                "source_file": ["test.pdf"] * 20
            })
            
            ir = GreenwashingIRSystem()
            stats = ir.build_index(features_df, metadata_df)
            assert stats["total_documents"] == 20


class TestConfiguration:
    """Test configuration and vocabulary."""
    
    def test_labels_defined(self):
        """Verify all required labels are defined."""
        assert len(LABELS) == 3
        assert "substantive_claim" in LABELS
        assert "vague_marketing" in LABELS
        assert "financial_data" in LABELS
    
    def test_vocabulary_defined(self):
        """Verify vocabulary lists are populated."""
        assert len(VAGUE_ADJECTIVES) > 0
        assert len(CONCRETE_ENVIRONMENTAL_NOUNS) > 0
        assert len(STRONG_ACTION_VERBS) > 0
        assert len(WEAK_ACTION_VERBS) > 0
        
        # Check for expected terms
        assert "sustainable" in VAGUE_ADJECTIVES
        assert "carbon" in CONCRETE_ENVIRONMENTAL_NOUNS
        assert "reduce" in STRONG_ACTION_VERBS
        assert "support" in WEAK_ACTION_VERBS


def test_system_status():
    """Print system status and readiness."""
    print("\n" + "="*80)
    print("SYSTEM STATUS & VALIDATION REPORT")
    print("="*80 + "\n")
    
    components = {
        "Feature Extractor": FeatureExtractor().nlp is not None,
        "Classifier": ClassifierTrainer().model is not None,
        "IR System": GreenwashingIRSystem().min_similarity is not None,
    }
    
    print("✅ Component Status:")
    for component, ready in components.items():
        status = "✓ Ready" if ready else "✗ Not Ready"
        print(f"  {component}: {status}")
    
    print("\n✅ Configuration:")
    print(f"  Labels: {len(LABELS)} ({', '.join(LABELS)})")
    print(f"  Vague Adjectives: {len(VAGUE_ADJECTIVES)}")
    print(f"  Environmental Nouns: {len(CONCRETE_ENVIRONMENTAL_NOUNS)}")
    print(f"  Strong Verbs: {len(STRONG_ACTION_VERBS)}")
    print(f"  Weak Verbs: {len(WEAK_ACTION_VERBS)}")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
