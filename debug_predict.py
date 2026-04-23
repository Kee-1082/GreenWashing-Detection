#!/usr/bin/env python
"""Debug the classifier prediction."""

import numpy as np
from nlp_pipeline.phase1.classifier import ClassifierTrainer
from nlp_pipeline.config import CLASSIFIER_MODEL_FILE, SCALER_FILE

# Load the trainer
trainer = ClassifierTrainer()
trainer.load(CLASSIFIER_MODEL_FILE, SCALER_FILE)

print(f"Model type: {type(trainer.model)}")
print(f"Model classes: {trainer.model.classes_}")
print(f"Label to idx: {trainer.label_to_idx}")
print(f"Idx to label: {trainer.idx_to_label}")

# Create some test features
test_features = np.array([[0, 0.0, 3, 1.0, 1, 1, 0, 0, 0.0, 8, 8, 4.88]])

print(f"\nTest features shape: {test_features.shape}")
print(f"Test features: {test_features}")

# Scale
X_scaled = trainer.scaler.transform(test_features)
print(f"\nScaled features: {X_scaled}")

# Predict
pred = trainer.model.predict(X_scaled)
print(f"\nRaw predict output: {pred}")
print(f"Predict output type: {type(pred[0])}")
print(f"Predict output[0]: {pred[0]}")

# Get probability
proba = trainer.model.predict_proba(X_scaled)
print(f"\nPredict proba output: {proba}")
