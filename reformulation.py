from preprocessing import stem_token, tokenize

# Controlled medical synonym dictionary (Chapter 5 query expansion).
# Maps common user vocabulary to clinically related terms in the MedQuAD corpus.
MEDICAL_SYNONYMS: dict[str, list[str]] = {
    "diabetes": ["diabetic", "glucose"],
    "diabetic": ["diabetes", "glucose"],
    "sugar": ["glucose"],
    "glucose": ["sugar", "diabetes"],
    "kidney": ["renal"],
    "renal": ["kidney"],
    "liver": ["hepatic"],
    "hepatic": ["liver"],
    "heart": ["cardiac", "coronary"],
    "cardiac": ["heart"],
    "pressure": ["hypertension"],
    "lung": ["pulmonary"],
    "pulmonary": ["lung"],
    "cancer": ["tumor"],
    "tumor": ["cancer"],
    "stroke": ["ischemic", "brain"],
    "symptom": ["sign"],
    "symptoms": ["signs"],
    "treatment": ["therapy"],
    "treatments": ["therapy"],
    "diagnosis": ["diagnose"],
    "prevention": ["prevent"],
    "genetic": ["gene", "mutation"],
    "inherited": ["hereditary"],
    "obesity": ["overweight"],
}


def expand_query(query: str, max_added_terms: int = 2) -> dict:
    """
    Apply controlled synonym expansion to a ranked query.
    Returns original_query, added_terms, revised_query, and trigger mappings.
    Avoids adding terms whose stem already appears in the original query.
    """
    if not isinstance(query, str) or not query.strip():
        return {
            "original_query": "",
            "added_terms": [],
            "revised_query": "",
            "mappings": [],
            "applied": False,
        }

    original_query = query.strip()
    tokens = tokenize(original_query)
    present_stems = {stem_token(t) for t in tokens}

    added_terms: list[str] = []
    mappings: list[dict] = []

    for token in tokens:
        for synonym in MEDICAL_SYNONYMS.get(token, []):
            syn_stem = stem_token(synonym)
            if syn_stem not in present_stems and synonym not in added_terms:
                added_terms.append(synonym)
                mappings.append({"from": token, "to": synonym})
                present_stems.add(syn_stem)
            if len(added_terms) >= max_added_terms:
                break
        if len(added_terms) >= max_added_terms:
            break

    revised_query = (
        f"{original_query} {' '.join(added_terms)}".strip()
        if added_terms
        else original_query
    )

    return {
        "original_query": original_query,
        "added_terms": added_terms,
        "revised_query": revised_query,
        "mappings": mappings,
        "applied": bool(added_terms),
    }
