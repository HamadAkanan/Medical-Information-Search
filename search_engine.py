import os
import pandas as pd
from prepare_dataset import build_medquad_dataset
from preprocessing import compare_stopword_settings, tokenize
from inverted_index import PositionalIndex, build_inverted_index, sort_doc_ids
from boolean_search import evaluate_boolean_query
from ranked_search import TFIDFRankedRetriever, build_snippet
from query_parser import QuerySyntaxError, parse_query
from reformulation import expand_query
from compression import ensure_compressed_files, measure_index_compression
from evaluation import run_evaluation


class MedicalSearchEngine:
    """
    Unified Phase 1 + Phase 2 Medical Information Retrieval Engine.
    Loads documents.csv, preserves Phase 1 Boolean & TF-IDF baselines,
    reloads the saved positional index on startup (building if missing),
    and exposes clean structured methods for both the CLI and web interface.
    """

    def __init__(self, base_dir: str | None = None, force_rebuild_index: bool = False):
        self.base_dir = os.path.abspath(base_dir or os.path.dirname(__file__))
        self.dataset_path = os.path.join(self.base_dir, "dataset", "documents.csv")
        self.index_dir = os.path.join(self.base_dir, "index")
        self.json_index_path = os.path.join(self.index_dir, "positional_index.json")
        self.gz_index_path = os.path.join(self.index_dir, "positional_index.json.gz")
        self.eval_dir = os.path.join(self.base_dir, "evaluation")

        os.makedirs(self.index_dir, exist_ok=True)
        os.makedirs(self.eval_dir, exist_ok=True)

        if not os.path.exists(self.dataset_path):
            build_medquad_dataset(output_path=self.dataset_path, sample_size=500, random_state=42)

        self.df = pd.read_csv(self.dataset_path)
        self.df["doc_id"] = self.df["doc_id"].astype(str)
        self.doc_lookup = {
            row["doc_id"]: {
                "doc_id": str(row["doc_id"]),
                "title": str(row["title"]),
                "text": str(row["text"]),
                "category": str(row["category"]),
            }
            for _, row in self.df.iterrows()
        }

        # Phase 1: Inverted Index (Boolean branch)
        self.inverted_index, self.all_doc_ids, self.doc_titles = build_inverted_index(
            self.df, remove_stopwords=True
        )

        # Phase 1: Fitted TF-IDF Vectorizer (Ranked branch)
        self.ranker = TFIDFRankedRetriever(remove_stopwords=True)
        self.ranker.fit(self.df)

        # Phase 2: Positional Index (auto-reload from disk if already saved)
        self.pos_index = PositionalIndex(remove_stopwords=False, apply_stemming=True)
        self.index_loaded_from_disk = False
        if not force_rebuild_index and os.path.exists(self.json_index_path):
            self.pos_index.load_json(self.json_index_path)
            self.index_loaded_from_disk = True
        else:
            self.pos_index.build(self.df)
            measure_index_compression(
                self.pos_index,
                json_path=self.json_index_path,
                gz_path=self.gz_index_path,
            )

        # Ensure gzip file also exists & stays synchronized
        if not os.path.exists(self.gz_index_path):
            self.pos_index.save_gzip(self.gz_index_path)

    def _doc_card(self, doc_id: str, highlight_terms: list[str], extra: dict | None = None) -> dict:
        rec = self.doc_lookup[doc_id]
        title = rec["title"]
        full_text = rec["text"]
        body = full_text[len(title):].strip() if full_text.startswith(title) else full_text
        card = {
            "doc_id": doc_id,
            "title": title,
            "category": rec["category"],
            "snippet": build_snippet(body or full_text, highlight_terms),
        }
        if extra:
            card.update(extra)
        return card

    def summary(self) -> dict:
        """Compact stats for the Home tab and CLI banner."""
        return {
            "documents": len(self.df),
            "boolean_terms": len(self.inverted_index),
            "positional_terms": len(self.pos_index.index),
            "loaded_from_disk": self.index_loaded_from_disk,
            "categories": sorted(self.df["category"].astype(str).unique().tolist()),
        }

    def search(
        self,
        query: str,
        mode: str = "keyword",
        top_k: int = 5,
        apply_reformulation: bool = False,
    ) -> dict:
        """
        Execute a search across any supported mode:
        'keyword', 'boolean', 'phrase', or 'proximity'.
        """
        try:
            top_k = max(1, min(int(top_k), 25))
        except (TypeError, ValueError):
            top_k = 5

        parsed = parse_query(query, mode=mode)
        active_mode = parsed["mode"]

        if active_mode == "keyword":
            expansion = expand_query(parsed["raw"]) if apply_reformulation else {
                "original_query": parsed["raw"],
                "added_terms": [],
                "revised_query": parsed["raw"],
                "mappings": [],
                "applied": False,
            }
            effective_query = expansion["revised_query"]
            results = self.ranker.search(effective_query, top_k=top_k)
            return {
                "ok": True,
                "mode": "keyword",
                "query": parsed["raw"],
                "effective_query": effective_query,
                "reformulation": expansion,
                "highlight_terms": tokenize(effective_query),
                "total_matches": len(results),
                "showing": len(results),
                "results": results,
                "message": "" if results else "No matching documents found (TF-IDF cosine score > 0).",
            }

        if active_mode == "boolean":
            try:
                raw_matches = evaluate_boolean_query(
                    parsed["raw"], self.inverted_index, self.all_doc_ids
                )
            except ValueError as err:
                raise QuerySyntaxError(str(err)) from err

            sorted_matches = sort_doc_ids(raw_matches)
            hl_terms = [t for t in tokenize(parsed["raw"]) if t not in {"and", "or", "not"}]
            shown_ids = sorted_matches[:top_k]
            results = [self._doc_card(doc_id, hl_terms) for doc_id in shown_ids]
            return {
                "ok": True,
                "mode": "boolean",
                "query": parsed["raw"],
                "highlight_terms": hl_terms,
                "total_matches": len(sorted_matches),
                "showing": len(results),
                "results": results,
                "message": "" if results else "No documents matched that Boolean expression.",
            }

        if active_mode == "phrase":
            trace = self.pos_index.trace_phrase_query(parsed["phrase"])
            shown_details = trace["match_details"][:top_k]
            results = [
                self._doc_card(
                    d["doc_id"],
                    [parsed["phrase"]],
                    extra={"positions": d["start_positions"][:6]},
                )
                for d in shown_details
            ]
            return {
                "ok": True,
                "mode": "phrase",
                "query": parsed["raw"],
                "phrase": parsed["phrase"],
                "highlight_terms": [parsed["phrase"]],
                "trace": {
                    "terms": trace["terms"],
                    "term_postings_counts": trace["term_postings_counts"],
                    "candidate_count": len(trace["candidate_docs"]),
                    "candidate_sample": trace["candidate_docs"][:10],
                },
                "total_matches": len(trace["matches"]),
                "showing": len(results),
                "results": results,
                "message": (
                    ""
                    if results
                    else f'No exact adjacent matches found for "{parsed["phrase"]}". Try Boolean or Proximity (NEAR/k).'
                ),
            }

        # active_mode == "proximity"
        prox = self.pos_index.proximity_search(
            parsed["term1"], parsed["term2"], parsed["distance"]
        )
        shown_details = prox["match_details"][:top_k]
        results = [
            self._doc_card(
                d["doc_id"],
                [parsed["term1"], parsed["term2"]],
                extra={
                    "min_distance": d["min_distance"],
                    "positions": d["positions"],
                },
            )
            for d in shown_details
        ]
        return {
            "ok": True,
            "mode": "proximity",
            "query": parsed["raw"],
            "highlight_terms": [parsed["term1"], parsed["term2"]],
            "trace": {
                "normalized_terms": prox["normalized_terms"],
                "max_distance": prox["max_distance"],
                "candidate_count": len(prox["candidate_docs"]),
            },
            "total_matches": len(prox["matches"]),
            "showing": len(results),
            "results": results,
            "message": (
                ""
                if results
                else f"No documents contain '{parsed['term1']}' and '{parsed['term2']}' within {parsed['distance']} positions."
            ),
        }

    def compare_reformulation(self, query: str, top_k: int = 5) -> dict:
        """Compare baseline vs. synonym-expanded top-k rankings for the Reformulation tab."""
        if not isinstance(query, str) or not query.strip():
            raise QuerySyntaxError("Please enter a query to test reformulation.")
        expansion = expand_query(query)
        baseline = self.ranker.search(expansion["original_query"], top_k=top_k)
        revised = self.ranker.search(expansion["revised_query"], top_k=top_k)
        base_ids = {r["doc_id"] for r in baseline}
        for r in revised:
            r["newly_added"] = r["doc_id"] not in base_ids
        return {
            "ok": True,
            "reformulation": expansion,
            "baseline": baseline,
            "revised": revised,
        }

    def inspect_text_and_index(
        self,
        doc_id: str = "D36",
        query: str = "symptoms of diabetes",
        lookup_term: str = "diabetes",
        phrase: str = "symptoms of diabetes",
        run_reload_check: bool = False,
    ) -> dict:
        """Return controlled stopword comparison, positional postings, and phrase trace/reload."""
        doc_id = (doc_id or "D36").strip().upper()
        if doc_id not in self.doc_lookup:
            doc_id = "D36"
        doc = self.doc_lookup[doc_id]
        stopword_cmp = compare_stopword_settings(doc["text"], query=query or "symptoms of diabetes")

        clean_lookup = (lookup_term or "diabetes").strip()
        norm_key = self.pos_index.normalized_key(clean_lookup)
        postings = self.pos_index.get_postings(clean_lookup)
        postings_preview = [
            {"doc_id": d, "positions": postings[d][:10]}
            for d in sort_doc_ids(postings.keys())[:10]
        ]

        phrase_clean = (phrase or "symptoms of diabetes").strip().strip('"')
        trace = self.pos_index.trace_phrase_query(phrase_clean)
        reload_check = None
        if run_reload_check:
            reload_check = self.pos_index.verify_save_and_reload(
                phrase=phrase_clean,
                json_path=self.json_index_path,
            )

        return {
            "ok": True,
            "sample_docs": ["D36", "D51", "D31", "D355", "D297", "D117", "D170", "D1"],
            "document": {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "category": doc["category"],
                "snippet": doc["text"][:320] + ("..." if len(doc["text"]) > 320 else ""),
            },
            "stopword_comparison": stopword_cmp,
            "postings_lookup": {
                "raw_term": clean_lookup,
                "stemmed_key": norm_key,
                "doc_frequency": len(postings),
                "entries": postings_preview,
            },
            "phrase_trace": {
                "phrase": phrase_clean,
                "terms": trace["terms"],
                "term_postings_counts": trace["term_postings_counts"],
                "candidate_docs": trace["candidate_docs"][:12],
                "candidate_count": len(trace["candidate_docs"]),
                "matches": trace["matches"][:12],
                "match_details": trace["match_details"][:8],
            },
            "reload_verification": reload_check,
        }

    def compression_report(self, rebuild: bool = False) -> dict:
        """Return verified lossless JSON vs. gzip compression metrics."""
        if rebuild:
            return measure_index_compression(
                self.pos_index,
                json_path=self.json_index_path,
                gz_path=self.gz_index_path,
            )
        return ensure_compressed_files(
            self.pos_index,
            json_path=self.json_index_path,
            gz_path=self.gz_index_path,
        )

    def evaluation_report(self) -> dict:
        """Run and return the reproducible 5-query evaluation report."""
        return run_evaluation(self.df, self.ranker, eval_dir=self.eval_dir, k=5, save_results=True)
