import os
from preprocessing import demonstrate_preprocessing
from inverted_index import sort_doc_ids
from query_parser import QuerySyntaxError
from search_engine import MedicalSearchEngine


def run_phase1_demo(engine: MedicalSearchEngine) -> None:
    """Run baseline Phase 1 demonstrations (Steps 3, 4, and 5)."""
    print("\n" + "=" * 68)
    demonstrate_preprocessing(engine.dataset_path, doc_id="D36")

    print("\n" + "=" * 68)
    print("=== PHASE 1 STEP 4: INVERTED INDEX & BOOLEAN SEARCH TESTS ===")
    for sample_term in ["diabet", "symptom", "treatment"]:
        postings = sort_doc_ids(engine.inverted_index.get(sample_term, set()))
        print(f"Postings['{sample_term}'] ({len(postings)} docs): {postings[:8]}")

    for bq in [
        "diabetes AND treatment",
        "diabetes OR insulin",
        "diabetes AND NOT gestational",
        "NOT diabetes",
    ]:
        res = engine.search(bq, mode="boolean", top_k=5)
        print(f"\nBoolean Query: '{bq}' -> {res['total_matches']} matches")
        for item in res["results"]:
            print(f"  - [{item['doc_id']}] {item['title']}")

    print("\n" + "=" * 68)
    print("=== PHASE 1 STEP 5: TF-IDF & COSINE SIMILARITY RANKING ===")
    for rq in [
        "diabetes symptoms treatment",
        "prevent heart disease high blood pressure",
        "genetic changes inherited condition",
    ]:
        res = engine.search(rq, mode="keyword", top_k=5)
        print(f"\nRanked Query: '{rq}'")
        for item in res["results"]:
            print(
                f"  Rank {item['rank']} | {item['doc_id']} | "
                f"Score: {item['score']:.4f} | {item['title']}"
            )


def run_phase2_demo(engine: MedicalSearchEngine) -> None:
    """Run all Phase 2 demonstrations (Steps 1-5)."""
    print("\n" + "=" * 68)
    print("=== PHASE 2 STEP 2: EXACT PHRASE & PROXIMITY + EDGE-CASE TESTS ===")
    phrase_tests = ['"symptoms of diabetes"', '"high blood pressure"', '"diabetes treatment"']
    for q in phrase_tests:
        res = engine.search(q, mode="phrase", top_k=5)
        print(f"\nPhrase Query: {q} -> {res['total_matches']} match(es)")
        print(f"  Candidate intersection count: {res['trace']['candidate_count']}")
        for item in res["results"]:
            print(f"  - [{item['doc_id']}] pos={item['positions']} | {item['title']}")

    prox_tests = ["diabetes NEAR/5 treatment", "blood NEAR/2 pressure", "skin NEAR/2 insulin"]
    for q in prox_tests:
        res = engine.search(q, mode="proximity", top_k=5)
        print(f"\nProximity Query: {q} -> {res['total_matches']} match(es)")
        for item in res["results"]:
            print(f"  - [{item['doc_id']}] dist={item['min_distance']} pos={item['positions']} | {item['title']}")

    print("\nEdge-case validation tests:")
    for bad_q, bad_mode in [
        ("", "keyword"),
        ('"high blood pressure', "phrase"),
        ("diabetes NEAR/abc treatment", "proximity"),
    ]:
        try:
            engine.search(bad_q, mode=bad_mode)
        except QuerySyntaxError as err:
            print(f"  Caught expected error for ({bad_mode}, {bad_q!r}): {err}")

    print("\n" + "=" * 68)
    print("=== PHASE 2 STEP 3: QUERY REFORMULATION (CONTROLLED SYNONYMS) ===")
    ref = engine.compare_reformulation("blood sugar control", top_k=5)
    exp = ref["reformulation"]
    print(f"Original : {exp['original_query']}")
    print(f"Added    : {exp['added_terms']}")
    print(f"Revised  : {exp['revised_query']}")
    print(f"Baseline Top 5     : {[r['doc_id'] for r in ref['baseline']]}")
    print(f"Reformulated Top 5 : {[r['doc_id'] for r in ref['revised']]}")

    print("\n" + "=" * 68)
    print("=== PHASE 2 STEP 4: STOPWORD COMPARISON & LOSSLESS COMPRESSION ===")
    inspect = engine.inspect_text_and_index(
        doc_id="D36",
        query="symptoms of diabetes",
        lookup_term="diabetes",
        phrase="symptoms of diabetes",
        run_reload_check=True,
    )
    sw = inspect["stopword_comparison"]
    print(f"Doc D36 tokens: kept={sw['doc_kept_count']}, after removal={sw['doc_removed_count']} ({sw['doc_tokens_removed']} removed, {sw['doc_reduction_pct']}% reduction)")
    print(f"Query kept   : {sw['kept_terms_str']} (exact match={sw['exact_match_kept']})")
    print(f"Query removed: {sw['removed_terms_str']} (exact match={sw['exact_match_removed']})")

    comp = engine.compression_report()
    print(
        f"\nCompression: S={comp['original_bytes']:,} bytes | C={comp['compressed_bytes']:,} bytes | "
        f"Ratio={comp['compression_ratio']}:1 | Saved={comp['space_saving_pct']}% | Equal={comp['verified_equal']}"
    )

    print("\n" + "=" * 68)
    print("=== PHASE 2 STEP 5: POSITIONAL INDEX SAVE/RELOAD CHECK ===")
    rv = inspect["reload_verification"]
    print(f"Phrase       : '{rv['phrase']}'")
    print(f"Before reload: {rv['matches_before']}")
    print(f"After reload : {rv['matches_after']}")
    print(f"Identical    : {rv['identical_results']} | Index dict equal: {rv['index_equal']}")

    print("\n" + "=" * 68)
    print("=== PHASE 2 STEP 1: 5-QUERY EVALUATION (P@5, R@5, F1@5) ===")
    ev = engine.evaluation_report()
    for q in ev["queries"]:
        b, r = q["baseline"], q["reformulated"]
        print(
            f"{q['query_id']} '{q['query_text']}' (+{q['added_terms']}) | "
            f"Base: {b['precision']:.2f}/{b['recall']:.2f}/{b['f1']:.2f} | "
            f"Ref: {r['precision']:.2f}/{r['recall']:.2f}/{r['f1']:.2f} | {q['outcome']}"
        )
    mb, mr = ev["means"]["baseline"], ev["means"]["reformulated"]
    print(
        f"MEAN | Base: {mb['precision']:.3f}/{mb['recall']:.3f}/{mb['f1']:.3f} | "
        f"Ref: {mr['precision']:.3f}/{mr['recall']:.3f}/{mr['f1']:.3f}"
    )
    print(f"Saved evaluation CSVs in: {ev['results_path']}")


def main() -> None:
    engine = MedicalSearchEngine(base_dir=os.path.dirname(os.path.abspath(__file__)))
    s = engine.summary()
    src = "reloaded from disk" if s["loaded_from_disk"] else "built & saved"
    print(
        f"Loaded {s['documents']} documents | Boolean terms: {s['boolean_terms']} | "
        f"Positional terms: {s['positional_terms']} ({src})."
    )

    while True:
        print("\n--- MedQuAD Information Retrieval System (Phase 2) ---")
        print("1. Run Full Phase 1 Demo (Baseline)")
        print("2. Run Full Phase 2 Demo (Phrase, Proximity, Reformulation, Compression, Reload, Eval)")
        print("3. Interactive Search (Keyword / Boolean / Exact Phrase / Proximity)")
        print("4. Run & Export Evaluation CSV (5 Queries)")
        print("5. Exit")
        choice = input("Select an option (1-5): ").strip()

        if choice == "1":
            run_phase1_demo(engine)
        elif choice == "2":
            run_phase2_demo(engine)
        elif choice == "3":
            mode = input("Mode [keyword / boolean / phrase / proximity] (default keyword): ").strip().lower() or "keyword"
            query = input("Enter query: ").strip()
            use_ref = False
            if mode == "keyword":
                use_ref = input("Apply synonym reformulation? (y/n, default n): ").strip().lower() == "y"
            try:
                res = engine.search(query, mode=mode, top_k=5, apply_reformulation=use_ref)
                if mode == "keyword" and res["reformulation"]["applied"]:
                    print(f"Expanded Query: {res['effective_query']} (added: {res['reformulation']['added_terms']})")
                print(f"Matches: {res['total_matches']} (showing {res['showing']})")
                if res["message"]:
                    print(res["message"])
                for idx, item in enumerate(res["results"], 1):
                    score_txt = f" | Score: {item['score']:.4f}" if "score" in item else ""
                    pos_txt = f" | pos={item['positions']}" if "positions" in item else ""
                    dist_txt = f" | dist={item['min_distance']}" if "min_distance" in item else ""
                    print(f"  {idx}. [{item['doc_id']}]{score_txt}{dist_txt}{pos_txt} | {item['title']}")
            except QuerySyntaxError as err:
                print(f"Query Error: {err}")
        elif choice == "4":
            ev = engine.evaluation_report()
            print(f"Saved evaluation results to {ev['results_path']}")
        elif choice == "5":
            print("Exiting MedQuAD IR System.")
            break
        else:
            print("Invalid selection. Please choose 1-5.")


if __name__ == "__main__":
    main()
