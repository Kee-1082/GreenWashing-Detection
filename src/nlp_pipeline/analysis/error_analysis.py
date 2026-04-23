from __future__ import annotations

import pandas as pd


def build_error_analysis(x_test: pd.Series, y_true: pd.Series, y_pred: list[str]) -> pd.DataFrame:
    rows = []
    for text, actual, pred in zip(x_test.tolist(), y_true.tolist(), y_pred):
        if actual != pred:
            rows.append(
                {
                    "text_features": text,
                    "actual": actual,
                    "predicted": pred,
                    "error_type": f"{actual}_as_{pred}",
                }
            )
    return pd.DataFrame(rows)


def summarize_error_patterns(error_df: pd.DataFrame) -> dict[str, int]:
    if error_df.empty:
        return {}
    return error_df["error_type"].value_counts().to_dict()


def human_validation_sample(x_test: pd.Series, y_true: pd.Series, y_pred: list[str], sample_size: int = 25) -> pd.DataFrame:
    sample_df = pd.DataFrame(
        {
            "text_features": x_test.tolist(),
            "actual": y_true.tolist(),
            "predicted": y_pred,
        }
    ).sample(n=min(sample_size, len(x_test)), random_state=42)
    sample_df["human_label"] = ""
    sample_df["notes"] = ""
    return sample_df.reset_index(drop=True)
