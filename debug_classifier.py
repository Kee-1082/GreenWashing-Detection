#!/usr/bin/env python
"""Debug the classifier."""

from nlp_pipeline.phase1.feature_engineering import FeatureExtractor
from nlp_pipeline.phase1.classifier import GreenwashingClassifier

# Create instances
feature_extractor = FeatureExtractor()
classifier = GreenwashingClassifier()

# Test classification
text = "We reduced carbon emissions by 500 metric tons"
print(f"Text: {text}")

# Extract features
features = feature_extractor.extract_features(text, 0, "unknown", "test")
print(f"\nFeatures extracted:")
print(f"  Type: {type(features)}")
print(f"  Features: {features}")

# Convert to dict
features_dict = vars(features)
print(f"\nFeatures as dict: {features_dict}")

# Check if model is trained
print(f"\nClassifier trained: {classifier.trainer.is_trained}")

if classifier.trainer.is_trained:
    try:
        # Classify
        result = classifier.classify(text, features_dict)
        print(f"\nClassification result:")
        print(f"  {result}")
    except Exception as e:
        import traceback
        print(f"\nError during classification:")
        print(f"  Type: {type(e)}")
        print(f"  Message: {e}")
        traceback.print_exc()
else:
    print("\nModel not trained!")
