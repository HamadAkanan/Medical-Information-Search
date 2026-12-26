from collections import defaultdict
import gzip
import json
import os
import pandas as pd
from preprocessing import preprocess_text, preprocess_with_positions, tokenize, stem_token


def sort_doc_ids(doc_ids) -> list[str]:
    """Sort document IDs like 'D1', 'D2', 'D10' numerically."""
    return sorted(doc_ids, key=lambda d: int(d[1:]) if d.startswith("D") and d[1:].isdigit() else d)


def build_inverted_index(
    df: pd.DataFrame,
    remove_stopwords: bool = True,
) -> tuple[dict[str, set[str]], set[str], dict[str, str]]:
    """
    Phase 1 inverted index: term -> set(doc_id) using Python dicts and sets.
    Preserved intact for baseline Boolean retrieval.
    """
    inverted_index: dict[str, set[str]] = defaultdict(set)
    all_doc_ids: set[str] = set()
    doc_titles: dict[str, str] = {}

    for _, row in df.iterrows():
        doc_id = str(row["doc_id"])
        title = str(row["title"])
        text = str(row["text"])

        all_doc_ids.add(doc_id)
        doc_titles[doc_id] = title

        terms = preprocess_text(text, remove_stopwords=remove_stopwords)
        for term in set(terms):
            inverted_index[term].add(doc_id)

    return dict(inverted_index), all_doc_ids, doc_titles


class PositionalIndex:
    """
    Phase 2 Positional Inverted Index (Chapter 7):
    Maps each stemmed term -> {doc_id: [sorted zero-based token positions]}.
    Supports exact ordered phrase queries, proximity queries (NEAR/k),
    candidate intersection tracing, and JSON / gzip save & reload.
    """

    def __init__(self, remove_stopwords: bool = False, apply_stemming: bool = True):
        self.remove_stopwords = remove_stopwords
        self.apply_stemming = apply_stemming
        self.index: dict[str, dict[str, list[int]]] = {}
        self.doc_ids: list[str] = []

    def build(self, df: pd.DataFrame) -> None:
        """Build the positional index from the standardized corpus DataFrame."""
        raw_index: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        seen_ids: set[str] = set()

        for _, row in df.iterrows():
            doc_id = str(row["doc_id"])
            text = str(row["text"])
            seen_ids.add(doc_id)

            term_positions = preprocess_with_positions(
                text,
                remove_stopwords=self.remove_stopwords,
                apply_stemming=self.apply_stemming,
            )
            for term, pos in term_positions:
                raw_index[term][doc_id].append(pos)

        # Normalize to plain sorted JSON-friendly dicts for exact round-trip equality
        sorted_index: dict[str, dict[str, list[int]]] = {}
        for term in sorted(raw_index.keys()):
            postings = raw_index[term]
            sorted_index[term] = {
                doc_id: sorted(postings[doc_id])
                for doc_id in sort_doc_ids(postings.keys())
            }

        self.index = sorted_index
        self.doc_ids = sort_doc_ids(seen_ids)

    def get_postings(self, term: str) -> dict[str, list[int]]:
        """Look up positional postings for a raw or already-stemmed term."""
        tokens = tokenize(term)
        if not tokens:
            return {}
        key = stem_token(tokens[0]) if self.apply_stemming else tokens[0]
        return self.index.get(key, {})

    def normalized_key(self, term: str) -> str:
        """Return the normalized index key for a raw word."""
        tokens = tokenize(term)
        if not tokens:
            return ""
        return stem_token(tokens[0]) if self.apply_stemming else tokens[0]

    def save_json(self, path: str = "index/positional_index.json") -> int:
        """Save positional index to compact UTF-8 JSON and return byte size S."""
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        payload = json.dumps(self.index, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        with open(path, "wb") as fp:
            fp.write(payload)
        return len(payload)

    def load_json(self, path: str = "index/positional_index.json") -> None:
        """Load positional index from a JSON file."""
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        self.index = data
        all_ids = set()
        for postings in self.index.values():
            all_ids.update(postings.keys())
        self.doc_ids = sort_doc_ids(all_ids)

    def save_gzip(self, path: str = "index/positional_index.json.gz") -> int:
        """Save positional index as lossless gzip-compressed JSON and return byte size C."""
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        payload = json.dumps(self.index, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        compressed = gzip.compress(payload)
        with open(path, "wb") as fp:
            fp.write(compressed)
        return len(compressed)

    def load_gzip(self, path: str = "index/positional_index.json.gz") -> None:
        """Load positional index from a gzip-compressed JSON file."""
        with gzip.open(path, "rb") as fp:
            data = json.loads(fp.read().decode("utf-8"))
        self.index = data
        all_ids = set()
        for postings in self.index.values():
            all_ids.update(postings.keys())
        self.doc_ids = sort_doc_ids(all_ids)

    def trace_phrase_query(self, phrase: str) -> dict:
        """
        Execute an ordered exact phrase query with a full step-by-step trace:
        1. Normalize phrase terms
        2. Fetch postings list per term
        3. Intersect candidate doc IDs before checking positions
        4. Verify consecutive positions (pos, pos+1, ..., pos+m-1) in each candidate
        """
        raw_tokens = tokenize(phrase)
        if not raw_tokens:
            return {
                "phrase": phrase,
                "terms": [],
                "term_postings_counts": {},
                "candidate_docs": [],
                "matches": [],
                "match_details": [],
            }

        terms = [stem_token(t) if self.apply_stemming else t for t in raw_tokens]
        term_counts = {t: len(self.index.get(t, {})) for t in terms}

        if any(t not in self.index for t in terms):
            return {
                "phrase": phrase,
                "terms": terms,
                "term_postings_counts": term_counts,
                "candidate_docs": [],
                "matches": [],
                "match_details": [],
            }

        # Intersect doc IDs starting with the smallest postings list for efficiency
        ordered_terms = sorted(terms, key=lambda t: len(self.index[t]))
        candidates = set(self.index[ordered_terms[0]].keys())
        for term in ordered_terms[1:]:
            candidates &= set(self.index[term].keys())
        sorted_candidates = sort_doc_ids(candidates)

        match_details = []
        for doc_id in sorted_candidates:
            pos_sets = [set(self.index[term][doc_id]) for term in terms]
            start_positions = sorted(
                p for p in pos_sets[0]
                if all((p + offset) in pos_sets[offset] for offset in range(1, len(terms)))
            )
            if start_positions:
                match_details.append({
                    "doc_id": doc_id,
                    "start_positions": start_positions,
                    "phrase_span": [start_positions[0], start_positions[0] + len(terms) - 1],
                })

        return {
            "phrase": phrase,
            "terms": terms,
            "term_postings_counts": term_counts,
            "candidate_docs": sorted_candidates,
            "matches": [m["doc_id"] for m in match_details],
            "match_details": match_details,
        }

    def proximity_search(self, term1: str, term2: str, max_distance: int) -> dict:
        """
        Return documents where term1 and term2 occur within max_distance token positions
        in either order (0 < |pos1 - pos2| <= max_distance).
        For example, NEAR/1 matches adjacent words; NEAR/3 allows up to 2 intervening words.
        """
        if max_distance < 1:
            raise ValueError("Proximity distance k in NEAR/k must be an integer >= 1.")

        k1 = self.normalized_key(term1)
        k2 = self.normalized_key(term2)
        if not k1 or not k2:
            raise ValueError("Both proximity terms must contain alphabetic characters.")

        p1 = self.index.get(k1, {})
        p2 = self.index.get(k2, {})
        candidates = sort_doc_ids(set(p1.keys()) & set(p2.keys()))

        match_details = []
        for doc_id in candidates:
            list1, list2 = p1[doc_id], p2[doc_id]
            i = j = 0
            best_dist = None
            best_pair = None
            while i < len(list1) and j < len(list2):
                dist = abs(list1[i] - list2[j])
                if 0 < dist <= max_distance:
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_pair = [list1[i], list2[j]]
                if list1[i] < list2[j]:
                    i += 1
                else:
                    j += 1
            if best_pair is not None:
                match_details.append({
                    "doc_id": doc_id,
                    "min_distance": best_dist,
                    "positions": best_pair,
                })

        # Sort by closest proximity first, then numeric doc_id
        match_details.sort(key=lambda m: (m["min_distance"], int(m["doc_id"][1:]) if m["doc_id"][1:].isdigit() else 0))

        return {
            "term1": term1,
            "term2": term2,
            "normalized_terms": [k1, k2],
            "max_distance": max_distance,
            "candidate_docs": candidates,
            "matches": [m["doc_id"] for m in match_details],
            "match_details": match_details,
        }

    def verify_save_and_reload(
        self,
        phrase: str = "symptoms of diabetes",
        json_path: str = "index/positional_index.json",
    ) -> dict:
        """
        Save the positional index to JSON, reload it into a fresh instance,
        verify index equality, and confirm identical phrase-query output before and after.
        """
        before = self.trace_phrase_query(phrase)
        size_bytes = self.save_json(json_path)

        reloaded = PositionalIndex(
            remove_stopwords=self.remove_stopwords,
            apply_stemming=self.apply_stemming,
        )
        reloaded.load_json(json_path)
        after = reloaded.trace_phrase_query(phrase)

        return {
            "phrase": phrase,
            "json_path": json_path,
            "json_size_bytes": size_bytes,
            "index_equal": (reloaded.index == self.index),
            "matches_before": before["matches"],
            "matches_after": after["matches"],
            "candidates_count": len(before["candidate_docs"]),
            "identical_results": (before["matches"] == after["matches"]),
        }
