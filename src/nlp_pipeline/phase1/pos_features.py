from __future__ import annotations

from collections import Counter
from typing import Iterable

import nltk
import pandas as pd


def ensure_nltk_resources() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ]
    for lookup, resource in resources:
        try:
            nltk.data.find(lookup)
        except LookupError:
            nltk.download(resource, quiet=True)


def extract_adj_noun_tokens(text: str) -> list[str]:
    tokens = nltk.word_tokenize(str(text))
    tagged = nltk.pos_tag(tokens)
    selected = [token.lower() for token, tag in tagged if tag.startswith("JJ") or tag.startswith("NN")]
    return selected


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    ensure_nltk_resources()
    rows = []
    for _, row in df.iterrows():
        tokens = extract_adj_noun_tokens(row["text"])
        token_counts = Counter(tokens)
        rows.append(
            {
                "id": int(row["id"]),
                "text": row["text"],
                "label": row["label"],
                "adj_noun_tokens": " ".join(tokens),
                "adj_noun_unique": len(set(tokens)),
                "adj_noun_total": sum(token_counts.values()),
            }
        )
    return pd.DataFrame(rows)


def top_tokens_by_label(df: pd.DataFrame, top_k: int = 10) -> dict[str, list[tuple[str, int]]]:
    per_label: dict[str, Counter] = {}
    for label, group in df.groupby("label"):
        counter: Counter = Counter()
        for token_str in group["adj_noun_tokens"]:
            counter.update(token_str.split())
        per_label[label] = counter
    return {label: counter.most_common(top_k) for label, counter in per_label.items()}
