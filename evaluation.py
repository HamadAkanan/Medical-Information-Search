import os
import pandas as pd
from ranked_search import TFIDFRankedRetriever
from reformulation import expand_query

RELEVANCE_RULE_NOTE = (
    "Full-corpus objective title-based relevance judgment over all 500 MedQuAD documents (D1-D500). "
    "A document is judged relevant to a query iff its title contains the query's target condition keyword(s). "
    "Precision@5 always uses denominator 5, even if fewer than 5 results are returned."
)

DEFAULT_TEST_QUERIES = [
    {
        "query_id": "Q1",
        "query_text": "diabetes symptoms treatment",
        "information_need": "Find medical Q&A documents specifically addressing diabetes (causes, symptoms, risk, prevention, or treatment).",
        "relevance_rule": "Title contains 'diabetes' or 'diabetic'.",
        "title_keywords": ["diabetes", "diabetic"],
        "notes": "Baseline already returns 5/5 relevant diabetes records. Reformulation adds 'glucose' and 'signs', promoting D355 (Gestational Diabetes) and D31 (Prevent Diabetes Problems) while keeping P@5=1.00, R@5=0.50, F1@5=0.67.",
    },
    {
        "query_id": "Q2",
        "query_text": "kidney disease",
        "information_need": "Find medical Q&A documents focused on kidney/renal diseases, symptoms, diagnosis, or treatments.",
        "relevance_rule": "Title contains 'kidney' or 'renal'.",
        "title_keywords": ["kidney", "renal"],
        "notes": "Controlled expansion adds clinical synonym 'renal', retrieving D374 (renal tubular dysgenesis) and D264 (Renal oncocytoma) into the top 5 and lifting P@5 from 0.80 to 1.00.",
    },
    {
        "query_id": "Q3",
        "query_text": "blood sugar control",
        "information_need": "Find diabetes/blood-glucose management Q&A documents despite informal wording ('blood sugar').",
        "relevance_rule": "Title contains 'diabetes' or 'diabetic'.",
        "title_keywords": ["diabetes", "diabetic"],
        "notes": "Vocabulary mismatch demo: 'blood' dominates baseline TF-IDF (returning Blood Count & Leukemia records). Adding 'glucose' brings D355 and D31 into the top 3, tripling P@5 (0.20 -> 0.60) and R@5 (0.10 -> 0.30).",
    },
    {
        "query_id": "Q4",
        "query_text": "lung cancer",
        "information_need": "Find medical Q&A documents specifically about lung cancer (stages, diagnosis, genetic changes, trials, or overview).",
        "relevance_rule": "Title contains 'lung cancer'.",
        "title_keywords": ["lung cancer"],
        "notes": "Scores remain unchanged (P@5=0.80, R@5=0.80, F1@5=0.80): adding 'pulmonary' and 'tumor' swaps D444 (Lung Cancer overview) in place of D325 (Non-Small Cell Lung Cancer), while D267 (Skin Cancer) stays in the top 5.",
    },
    {
        "query_id": "Q5",
        "query_text": "inherited syndrome",
        "information_need": "Find medical Q&A documents covering inherited medical syndromes.",
        "relevance_rule": "Title contains 'syndrome'.",
        "title_keywords": ["syndrome"],
        "notes": "Mild query drift example: adding 'hereditary' promotes D287 (hereditary fructose intolerance), which does not have 'syndrome' in its title, nudging P@5 from 1.00 to 0.80.",
    },
]


def compute_metrics_at_k(top_doc_ids: list[str], relevant_ids: set[str], k: int = 5) -> dict:
    """
    Compute Precision@k (always dividing by k), Recall@k, and F1@k.
    """
    cutoff_docs = top_doc_ids[:k]
    hits = len(set(cutoff_docs) & relevant_ids)
    precision = hits / float(k)
    recall = hits / float(len(relevant_ids)) if relevant_ids else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "hits": hits,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def generate_evaluation_files(
    df: pd.DataFrame,
    eval_dir: str = "evaluation",
) -> tuple[str, str]:
    """
    Write queries.csv and judgments.csv BEFORE scoring, using the written
    full-corpus title-based relevance rule. Preserves Phase 1 doc IDs (D1-D500).
    """
    os.makedirs(eval_dir, exist_ok=True)
    queries_path = os.path.join(eval_dir, "queries.csv")
    judgments_path = os.path.join(eval_dir, "judgments.csv")

    q_rows = []
    j_rows = []
    titles_lower = df["title"].astype(str).str.lower()

    for spec in DEFAULT_TEST_QUERIES:
        q_rows.append({
            "query_id": spec["query_id"],
            "query_text": spec["query_text"],
            "information_need": spec["information_need"],
            "relevance_rule": spec["relevance_rule"],
            "notes": spec["notes"],
        })

        mask = titles_lower.apply(lambda t, kws=spec["title_keywords"]: any(kw in t for kw in kws))
        rel_ids = df.loc[mask, "doc_id"].astype(str).tolist()
        for doc_id in sorted(rel_ids, key=lambda d: int(d[1:]) if d[1:].isdigit() else d):
            j_rows.append({
                "query_id": spec["query_id"],
                "doc_id": doc_id,
                "relevant": 1,
            })

    pd.DataFrame(q_rows).to_csv(queries_path, index=False, encoding="utf-8")
    pd.DataFrame(j_rows).to_csv(judgments_path, index=False, encoding="utf-8")
    return queries_path, judgments_path


def run_evaluation(
    df: pd.DataFrame,
    ranker: TFIDFRankedRetriever,
    eval_dir: str = "evaluation",
    k: int = 5,
    max_added_terms: int = 2,
    save_results: bool = True,
) -> dict:
    """
    Evaluate baseline vs. reformulated TF-IDF ranking across the fixed 5-query set.
    Reads queries.csv and judgments.csv (creating them first if missing),
    saves evaluation/results.csv, and returns structured data for both CLI and web UI.
    """
    queries_path = os.path.join(eval_dir, "queries.csv")
    judgments_path = os.path.join(eval_dir, "judgments.csv")
    if not (os.path.exists(queries_path) and os.path.exists(judgments_path)):
        generate_evaluation_files(df, eval_dir=eval_dir)

    q_df = pd.read_csv(queries_path)
    j_df = pd.read_csv(judgments_path)
    title_map = dict(zip(df["doc_id"].astype(str), df["title"].astype(str)))

    rows_for_csv = []
    per_query = []

    for _, q_row in q_df.iterrows():
        qid = str(q_row["query_id"])
        qtext = str(q_row["query_text"])
        info_need = str(q_row.get("information_need", ""))
        rule = str(q_row.get("relevance_rule", ""))
        note = str(q_row.get("notes", ""))

        rel_ids = set(
            j_df[(j_df["query_id"] == qid) & (j_df["relevant"] == 1)]["doc_id"].astype(str).tolist()
        )
        rel_sorted = sorted(rel_ids, key=lambda d: int(d[1:]) if d[1:].isdigit() else d)

        base_results = ranker.search(qtext, top_k=k)
        base_ids = [r["doc_id"] for r in base_results]
        base_m = compute_metrics_at_k(base_ids, rel_ids, k=k)

        expansion = expand_query(qtext, max_added_terms=max_added_terms)
        ref_results = ranker.search(expansion["revised_query"], top_k=k)
        ref_ids = [r["doc_id"] for r in ref_results]
        ref_m = compute_metrics_at_k(ref_ids, rel_ids, k=k)

        delta_p = round(ref_m["precision"] - base_m["precision"], 4)
        if delta_p > 0:
            outcome = "Improved"
        elif delta_p < 0:
            outcome = "Query drift"
        else:
            outcome = "Unchanged"

        per_query.append({
            "query_id": qid,
            "query_text": qtext,
            "information_need": info_need,
            "relevance_rule": rule,
            "notes": note,
            "outcome": outcome,
            "relevant_count": len(rel_sorted),
            "relevant_ids": rel_sorted,
            "added_terms": expansion["added_terms"],
            "revised_query": expansion["revised_query"],
            "baseline_top5": [
                {**r, "relevant": r["doc_id"] in rel_ids}
                for r in base_results
            ],
            "reformulated_top5": [
                {**r, "relevant": r["doc_id"] in rel_ids}
                for r in ref_results
            ],
            "baseline": base_m,
            "reformulated": ref_m,
        })

        rows_for_csv.append({
            "query_id": qid,
            "query_text": qtext,
            "relevant_count": len(rel_sorted),
            "relevant_docs": " ".join(rel_sorted),
            "added_terms": " ".join(expansion["added_terms"]),
            "revised_query": expansion["revised_query"],
            "baseline_top5": " ".join(base_ids),
            "baseline_p5": base_m["precision"],
            "baseline_r5": base_m["recall"],
            "baseline_f1_5": base_m["f1"],
            "reformulated_top5": " ".join(ref_ids),
            "reformulated_p5": ref_m["precision"],
            "reformulated_r5": ref_m["recall"],
            "reformulated_f1_5": ref_m["f1"],
            "outcome": outcome,
        })

    n = len(per_query) or 1
    means = {
        "baseline": {
            "precision": round(sum(x["baseline"]["precision"] for x in per_query) / n, 4),
            "recall": round(sum(x["baseline"]["recall"] for x in per_query) / n, 4),
            "f1": round(sum(x["baseline"]["f1"] for x in per_query) / n, 4),
        },
        "reformulated": {
            "precision": round(sum(x["reformulated"]["precision"] for x in per_query) / n, 4),
            "recall": round(sum(x["reformulated"]["recall"] for x in per_query) / n, 4),
            "f1": round(sum(x["reformulated"]["f1"] for x in per_query) / n, 4),
        },
    }

    results_path = os.path.join(eval_dir, "results.csv")
    if save_results:
        os.makedirs(eval_dir, exist_ok=True)
        pd.DataFrame(rows_for_csv).to_csv(results_path, index=False, encoding="utf-8")

    return {
        "cutoff_k": k,
        "corpus_size": len(df),
        "relevance_rule_note": RELEVANCE_RULE_NOTE,
        "results_path": results_path,
        "queries_path": queries_path,
        "judgments_path": judgments_path,
        "query_count": len(per_query),
        "means": means,
        "queries": per_query,
    }
