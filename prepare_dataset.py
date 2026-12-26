import os
import re
import pandas as pd


def normalize_whitespace(text: str) -> str:
    """Collapse repeated whitespace/newlines into single spaces."""
    return re.sub(r"\s+", " ", str(text)).strip()


def resolve_raw_csv_path(raw_csv_path: str | None = None) -> str:
    """Locate the raw MedQuAD CSV across common local and Colab paths."""
    candidates = []
    if raw_csv_path:
        candidates.append(raw_csv_path)
    candidates.extend([
        os.path.join("..", "medquad_original_dataset.csv"),
        "medquad_original_dataset.csv",
        "medquad-cleaned-qa.csv",
    ])
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(
        "Raw MedQuAD CSV not found. Checked: " + ", ".join(candidates)
        + ". Download from https://huggingface.co/datasets/prithvi1029/medquad-medical-qa "
        + "or keep the provided dataset/documents.csv file."
    )


def build_medquad_dataset(
    raw_csv_path: str | None = None,
    output_path: str = "dataset/documents.csv",
    sample_size: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Load MedQuAD CSV, remove missing/empty and duplicate records,
    sample a reproducible subset (500 records, D1-D500), and standardize fields.
    """
    resolved_path = resolve_raw_csv_path(raw_csv_path)
    df = pd.read_csv(resolved_path)

    required_cols = {"Question", "Answer"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Expected columns {required_cols}, got {list(df.columns)}")

    df = df.dropna(subset=["Question", "Answer"]).copy()
    df["Question"] = df["Question"].apply(normalize_whitespace)
    df["Answer"] = df["Answer"].apply(normalize_whitespace)
    df["category"] = (
        df["qtype"].fillna("General").apply(normalize_whitespace)
        if "qtype" in df.columns
        else "Medical QA"
    )

    df = df[(df["Question"] != "") & (df["Answer"] != "")]
    df = df.drop_duplicates(subset=["Question", "Answer"]).reset_index(drop=True)

    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    clean_df = pd.DataFrame({
        "doc_id": [f"D{i + 1}" for i in range(len(df))],
        "title": df["Question"],
        "text": df["Question"] + " " + df["Answer"],
        "category": df["category"],
    })

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    clean_df.to_csv(output_path, index=False, encoding="utf-8")
    return clean_df


if __name__ == "__main__":
    result = build_medquad_dataset()
    print(f"Successfully created 'dataset/documents.csv' with {len(result)} unique documents.")
