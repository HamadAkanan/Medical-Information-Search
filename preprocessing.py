import re
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Use NLTK English stopwords when downloaded; otherwise fall back cleanly to scikit-learn
try:
    from nltk.corpus import stopwords
    _BASE_STOPWORDS = set(stopwords.words("english"))
except LookupError:
    _BASE_STOPWORDS = set(ENGLISH_STOP_WORDS)

_STEMMER = PorterStemmer()


def get_stopwords(custom_stopwords: set[str] | None = None) -> set[str]:
    """Return the active lowercase stopword set."""
    active = set(_BASE_STOPWORDS)
    if custom_stopwords:
        active.update(w.lower() for w in custom_stopwords)
    return active


def tokenize(text: str) -> list[str]:
    """Lowercase text and extract alphabetic word tokens."""
    if not isinstance(text, str) or not text.strip():
        return []
    return re.findall(r"\b[a-z]+\b", text.lower())


def tokenize_with_positions(text: str) -> list[tuple[str, int]]:
    """
    Lowercase text and return (token, zero_based_position) pairs.
    Preserving original token positions ensures exact phrase and proximity matching
    remains accurate even if stopwords are removed downstream.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    return [
        (token, idx)
        for idx, token in enumerate(re.findall(r"\b[a-z]+\b", text.lower()))
    ]


def stem_token(token: str) -> str:
    """Apply Porter stemming to a single lowercase token."""
    return _STEMMER.stem(token)


def preprocess_text(
    text: str,
    remove_stopwords: bool = True,
    custom_stopwords: set[str] | None = None,
    apply_stemming: bool = True,
) -> list[str]:
    """
    Standardized preprocessing pipeline applied consistently to documents and queries:
    1. Lowercasing and regex tokenization
    2. Configurable stopword filtering
    3. Porter stemming
    """
    tokens = tokenize(text)
    if not tokens:
        return []

    active_stopwords = get_stopwords(custom_stopwords)
    processed_terms = []
    for token in tokens:
        if remove_stopwords and token in active_stopwords:
            continue
        term = _STEMMER.stem(token) if apply_stemming else token
        processed_terms.append(term)
    return processed_terms


def preprocess_with_positions(
    text: str,
    remove_stopwords: bool = False,
    custom_stopwords: set[str] | None = None,
    apply_stemming: bool = True,
) -> list[tuple[str, int]]:
    """
    Preprocess text while preserving original zero-based token positions.
    For exact phrase indexing, remove_stopwords=False is recommended so phrases
    containing function words (e.g., "symptoms of diabetes") match literally.
    """
    active_stopwords = get_stopwords(custom_stopwords)
    results = []
    for token, pos in tokenize_with_positions(text):
        if remove_stopwords and token in active_stopwords:
            continue
        term = _STEMMER.stem(token) if apply_stemming else token
        results.append((term, pos))
    return results


def preprocess_to_string(
    text: str,
    remove_stopwords: bool = True,
    custom_stopwords: set[str] | None = None,
    apply_stemming: bool = True,
) -> str:
    """Join preprocessed tokens into a single string for TF-IDF vectorization."""
    return " ".join(
        preprocess_text(
            text,
            remove_stopwords=remove_stopwords,
            custom_stopwords=custom_stopwords,
            apply_stemming=apply_stemming,
        )
    )


def compare_stopword_settings(
    text: str,
    query: str = "symptoms of diabetes",
    apply_stemming: bool = True,
    preview_limit: int = 24,
) -> dict:
    """
    Controlled preprocessing comparison (Phase 2, Chapter 6):
    Compare retaining vs. removing stopwords on both a document and a query,
    preserving original positions to show exact matching effects.
    """
    doc_kept = preprocess_with_positions(text, remove_stopwords=False, apply_stemming=apply_stemming)
    doc_removed = preprocess_with_positions(text, remove_stopwords=True, apply_stemming=apply_stemming)

    q_kept = preprocess_with_positions(query, remove_stopwords=False, apply_stemming=apply_stemming)
    q_removed = preprocess_with_positions(query, remove_stopwords=True, apply_stemming=apply_stemming)

    raw_doc_tokens = tokenize(text)
    raw_q_tokens = tokenize(query)

    def _seq_match(doc_terms: list[str], q_terms: list[str]) -> bool:
        if not q_terms or len(q_terms) > len(doc_terms):
            return False
        n = len(q_terms)
        return any(doc_terms[i:i + n] == q_terms for i in range(len(doc_terms) - n + 1))

    match_kept = _seq_match([t for t, _ in doc_kept], [t for t, _ in q_kept])
    match_removed = _seq_match([t for t, _ in doc_removed], [t for t, _ in q_removed])

    removed_doc_count = len(doc_kept) - len(doc_removed)
    pct_reduced = round((removed_doc_count / len(doc_kept) * 100), 1) if doc_kept else 0.0

    # Check if phrase spans a gap in original positions after stopword removal
    q_kept_set = [t for t, _ in q_kept]
    q_rem_set = [t for t, _ in q_removed]
    dropped_in_query = [tok for tok in raw_q_tokens if tok in _BASE_STOPWORDS]

    if dropped_in_query:
        explanation = (
            f"Removing stopwords drops {len(dropped_in_query)} function word(s) "
            f"({', '.join(dropped_in_query)}) from the query and {removed_doc_count} tokens "
            f"({pct_reduced}%) from the document. Keeping stopwords in the positional index "
            f"preserves exact adjacent phrases like '{query}' (match={match_kept}), while "
            f"removing stopwords shrinks the index and focuses TF-IDF ranking on medical terms "
            f"(compact sequence match={match_removed})."
        )
    else:
        explanation = (
            f"This query contains no English stopwords, so its tokens stay identical. "
            f"On the document, removing stopwords drops {removed_doc_count} tokens "
            f"({pct_reduced}%), reducing index size while keeping medical content terms intact."
        )

    return {
        "query": query,
        "apply_stemming": apply_stemming,
        "doc_raw_tokens_count": len(raw_doc_tokens),
        "doc_kept_count": len(doc_kept),
        "doc_removed_count": len(doc_removed),
        "doc_tokens_removed": removed_doc_count,
        "doc_reduction_pct": pct_reduced,
        "doc_raw_preview": raw_doc_tokens[:preview_limit],
        "doc_kept_preview": [{"term": t, "pos": p} for t, p in doc_kept[:preview_limit]],
        "doc_removed_preview": [{"term": t, "pos": p} for t, p in doc_removed[:preview_limit]],
        "query_kept": [{"term": t, "pos": p} for t, p in q_kept],
        "query_removed": [{"term": t, "pos": p} for t, p in q_removed],
        "dropped_query_stopwords": dropped_in_query,
        "exact_match_kept": match_kept,
        "exact_match_removed": match_removed,
        "explanation": explanation,
        "kept_terms_str": " ".join(q_kept_set),
        "removed_terms_str": " ".join(q_rem_set),
    }


def demonstrate_preprocessing(csv_path: str = "dataset/documents.csv", doc_id: str = "D36") -> None:
    """Display original text, initial tokens, and final processed terms for a sample record."""
    df = pd.read_csv(csv_path)
    match = df[df["doc_id"] == doc_id]
    record = match.iloc[0] if not match.empty else df.iloc[0]

    raw_text = record["text"]
    initial_tokens = tokenize(raw_text)
    final_terms = preprocess_text(raw_text, remove_stopwords=True, apply_stemming=True)

    print("=== PREPROCESSING BEFORE / AFTER EXAMPLE ===")
    print(f"Document ID : {record['doc_id']} (Category: {record['category']})")
    print(f"Title       : {record['title']}\n")
    print(f"1. Original Text (snippet):\n{raw_text[:280]}...\n")
    print(f"2. Initial Tokens (first 20):\n{initial_tokens[:20]}\n")
    print(f"3. Final Processed Terms (first 20):\n{final_terms[:20]}\n")
    print(f"Summary: Reduced {len(initial_tokens)} raw tokens -> {len(final_terms)} indexed terms.")


if __name__ == "__main__":
    demonstrate_preprocessing()
