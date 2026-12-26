import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import preprocess_to_string, tokenize


def build_snippet(text: str, query_terms: list[str] | None = None, max_len: int = 210) -> str:
    """
    Extract a short, readable snippet centered near the first matched term.
    Returns plain text (the web UI safely escapes and highlights matches).
    """
    clean = re.sub(r"\s+", " ", str(text)).strip()
    if len(clean) <= max_len:
        return clean

    lower = clean.lower()
    hit_pos = -1
    if query_terms:
        for term in query_terms:
            t = term.lower().strip()
            if len(t) < 2:
                continue
            idx = lower.find(t)
            if idx != -1 and (hit_pos == -1 or idx < hit_pos):
                hit_pos = idx

    if hit_pos == -1:
        cut = clean.rfind(" ", 0, max_len)
        return (clean[:cut] if cut > 0 else clean[:max_len]).rstrip() + "..."

    start = max(0, hit_pos - 65)
    if start > 0:
        next_space = clean.find(" ", start)
        if next_space != -1 and next_space < hit_pos:
            start = next_space + 1

    end = min(len(clean), start + max_len)
    if end < len(clean):
        prev_space = clean.rfind(" ", start, end)
        if prev_space > start + 80:
            end = prev_space

    snippet = clean[start:end].strip()
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{snippet}{suffix}"


class TFIDFRankedRetriever:
    """
    Vector Space Model retriever using TF-IDF weighting and cosine similarity.
    Fits the vectorizer once on the corpus and transforms incoming queries without refitting.
    """

    def __init__(self, remove_stopwords: bool = True):
        self.remove_stopwords = remove_stopwords
        self.vectorizer = TfidfVectorizer()
        self.doc_vectors = None
        self.df = None

    def fit(self, df: pd.DataFrame) -> None:
        """Fit TF-IDF vectorizer on preprocessed corpus documents."""
        self.df = df.reset_index(drop=True).copy()
        processed_corpus = [
            preprocess_to_string(text, remove_stopwords=self.remove_stopwords)
            for text in self.df["text"]
        ]
        self.doc_vectors = self.vectorizer.fit_transform(processed_corpus)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Transform query using the already-fitted vectorizer, compute cosine similarity,
        and return the top-k highest-scoring documents with readable snippets.
        """
        if self.doc_vectors is None or self.df is None:
            raise RuntimeError("Retriever must be fitted with .fit(df) before searching.")

        if not isinstance(query, str) or not query.strip():
            return []

        processed_query = preprocess_to_string(query, remove_stopwords=self.remove_stopwords)
        if not processed_query:
            return []

        query_vector = self.vectorizer.transform([processed_query])
        scores = cosine_similarity(query_vector, self.doc_vectors).flatten()
        ranked_indices = scores.argsort()[::-1]

        highlight_terms = tokenize(query)
        results = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            full_text = str(self.df.loc[idx, "text"])
            title = str(self.df.loc[idx, "title"])
            body = full_text[len(title):].strip() if full_text.startswith(title) else full_text
            results.append({
                "rank": len(results) + 1,
                "doc_id": str(self.df.loc[idx, "doc_id"]),
                "title": title,
                "category": str(self.df.loc[idx, "category"]),
                "score": round(score, 4),
                "snippet": build_snippet(body or full_text, highlight_terms),
            })
            if len(results) >= top_k:
                break

        return results
