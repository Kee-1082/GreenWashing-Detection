from nlp_pipeline.phase1.pos_features import extract_adj_noun_tokens


def test_extract_adj_noun_tokens_returns_list() -> None:
    out = extract_adj_noun_tokens("The quick brown fox jumps over a lazy dog")
    assert isinstance(out, list)
