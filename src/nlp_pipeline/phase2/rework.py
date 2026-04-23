from __future__ import annotations

from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


@dataclass
class ReworkResult:
    model: Pipeline
    report: dict


def train_reworked_classifier(features_df: pd.DataFrame, model_path: str) -> ReworkResult:
    x = features_df["adj_noun_tokens"]
    y = features_df["label"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    # Phase 2 replacement: swap MultinomialNB for linear model with TF-IDF.
    model = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(max_iter=500, multi_class="auto")),
        ]
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    joblib.dump(model, model_path)
    return ReworkResult(model=model, report=report)


def improvement_summary(v1_report: dict, v2_report: dict) -> dict:
    weighted_v1 = v1_report.get("weighted avg", {})
    weighted_v2 = v2_report.get("weighted avg", {})
    keys = ["precision", "recall", "f1-score"]

    delta = {}
    for key in keys:
        delta[key] = round(float(weighted_v2.get(key, 0.0)) - float(weighted_v1.get(key, 0.0)), 6)

    return {
        "v1_weighted": {k: weighted_v1.get(k, 0.0) for k in keys},
        "v2_weighted": {k: weighted_v2.get(k, 0.0) for k in keys},
        "delta": delta,
    }
