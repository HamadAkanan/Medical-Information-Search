import re


class QuerySyntaxError(ValueError):
    """Raised when a user query is empty or violates supported syntax."""


def parse_phrase_query(query: str) -> str:
    """
    Validate and extract a quoted exact phrase query.
    Accepts either '"high blood pressure"' or plain 'high blood pressure' when
    the user explicitly selects Exact Phrase mode in the interface.
    """
    if not isinstance(query, str) or not query.strip():
        raise QuerySyntaxError('Please enter a phrase query (for example: "symptoms of diabetes").')

    text = query.strip()
    quote_count = text.count('"')

    if quote_count % 2 != 0:
        raise QuerySyntaxError(
            'Unmatched quotation mark. Wrap your exact phrase in matching double quotes, '
            'for example: "high blood pressure".'
        )

    if quote_count >= 2:
        if not (text.startswith('"') and text.endswith('"')) or quote_count > 2:
            raise QuerySyntaxError(
                'Enter one quoted phrase at a time, for example: "symptoms of diabetes".'
            )
        phrase = text[1:-1].strip()
    else:
        phrase = text

    if not phrase:
        raise QuerySyntaxError('Quoted phrase cannot be empty. Example: "heart failure".')

    if not re.search(r"[A-Za-z]+", phrase):
        raise QuerySyntaxError(
            "Phrase must contain alphabetic words (digits/punctuation alone are not indexed)."
        )

    return phrase


def parse_proximity_query(query: str) -> tuple[str, str, int]:
    """
    Parse a Chapter 4 proximity query of the form:
        term1 NEAR/k term2
    where k is a positive integer specifying maximum token distance (|pos1 - pos2| <= k).
    """
    if not isinstance(query, str) or not query.strip():
        raise QuerySyntaxError("Please enter a proximity query (for example: diabetes NEAR/5 treatment).")

    text = query.strip()
    if text.count('"') % 2 != 0:
        raise QuerySyntaxError("Unmatched quotation mark in proximity query.")

    if "NEAR/" not in text.upper():
        raise QuerySyntaxError(
            "Invalid proximity syntax. Use 'term1 NEAR/k term2' (for example: diabetes NEAR/5 treatment)."
        )

    pattern = re.compile(r"^([A-Za-z]+)\s+NEAR/(-?\w+)\s+([A-Za-z]+)$", re.IGNORECASE)
    match = pattern.match(text)
    if not match:
        raise QuerySyntaxError(
            "Invalid proximity syntax. Use exactly two alphabetic words around NEAR/k, "
            "for example: blood NEAR/2 pressure."
        )

    term1, k_raw, term2 = match.group(1), match.group(2), match.group(3)
    if not re.fullmatch(r"\d+", k_raw) or int(k_raw) < 1:
        raise QuerySyntaxError(
            f"Invalid proximity distance '{k_raw}'. k in NEAR/k must be a positive integer (>= 1)."
        )

    return term1.lower(), term2.lower(), int(k_raw)


def parse_query(query: str, mode: str = "keyword") -> dict:
    """
    Validate and parse a user query according to the selected search mode.
    Supported modes: 'keyword', 'boolean', 'phrase', 'proximity'.
    """
    if not isinstance(query, str) or not query.strip():
        raise QuerySyntaxError("Empty query. Enter a search term, Boolean expression, phrase, or NEAR/k query.")

    text = query.strip()
    normalized_mode = (mode or "keyword").strip().lower()

    if normalized_mode == "keyword":
        if text.count('"') % 2 != 0:
            raise QuerySyntaxError(
                "Unmatched quotation mark. Close the quotes or switch to Exact Phrase mode."
            )
        if not re.search(r"[A-Za-z]+", text):
            raise QuerySyntaxError("Please include at least one alphabetic keyword in your search.")
        return {"mode": "keyword", "raw": text}

    if normalized_mode == "boolean":
        if text.count('"') % 2 != 0:
            raise QuerySyntaxError("Unmatched quotation mark in Boolean query.")
        return {"mode": "boolean", "raw": text}

    if normalized_mode == "phrase":
        phrase = parse_phrase_query(text)
        return {"mode": "phrase", "raw": text, "phrase": phrase}

    if normalized_mode == "proximity":
        term1, term2, distance = parse_proximity_query(text)
        return {
            "mode": "proximity",
            "raw": text,
            "term1": term1,
            "term2": term2,
            "distance": distance,
        }

    raise QuerySyntaxError(
        f"Unsupported search mode '{mode}'. Choose Keyword, Boolean, Exact Phrase, or Proximity."
    )
