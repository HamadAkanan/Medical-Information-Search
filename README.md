# Medical Information Search Engine (MedQuAD IR System — Phase 2)

**Course:** Information Retrieval Systems (902333) — Al al-Bayt University  
**Faculty:** Prince Al Hussein bin Abdullah II Faculty of IT  
**Instructor:** Dr. Manar Mizher  
**Team Members:** Hamad Azzam Aknan, Elias Mohammad Alrefaii  
**Dataset:** MedQuAD (`https://huggingface.co/datasets/prithvi1029/medquad-medical-qa`)

---

## Project Structure

```text
IR_Phase_2_Medical_Search_Hamad_Elias/
├── medquad_original_dataset.csv       # Raw MedQuAD source dataset
└── IR_Project/
    ├── dataset/documents.csv          # Exact Phase 1 corpus (500 records, D1–D500)
    ├── index/
    │   ├── positional_index.json      # Saved positional index (auto-reloaded)
    │   └── positional_index.json.gz   # Lossless gzip-compressed positional index
    ├── evaluation/
    │   ├── queries.csv                # 5 test queries + information needs + rule
    │   ├── judgments.csv              # Pre-scoring relevance judgments
    │   └── results.csv                # Measured Baseline vs. Reformulated metrics
    ├── templates/index.html           # 6-tab responsive web interface
    ├── static/style.css               # Emerald-teal & sage UI theme
    ├── static/app.js                  # Live Flask API client + highlighting
    ├── prepare_dataset.py             # Reproducible corpus builder (default: ../medquad_original_dataset.csv)
    ├── preprocessing.py               # Tokenization, positions, stopword comparison, Porter stemming
    ├── inverted_index.py              # Phase 1 Boolean index + Phase 2 PositionalIndex
    ├── boolean_search.py              # Exact AND / OR / NOT / AND NOT retrieval
    ├── ranked_search.py               # Fitted TF-IDF + cosine similarity + snippets
    ├── query_parser.py                # Phrase ("..."), NEAR/k proximity & syntax validation
    ├── reformulation.py               # Controlled medical synonym expansion (max 2 added terms)
    ├── compression.py                 # Lossless JSON + gzip metrics & verification
    ├── evaluation.py                  # Precision@5 (denom=5), Recall@5, F1@5 & CSV export
    ├── search_engine.py               # Unified engine connecting CLI and Web UI
    ├── main.py                        # Integrated console menu (Phase 1 & Phase 2 demos)
    ├── app.py                         # Flask web server & JSON API
    ├── run_colab.py                   # Google Colab launcher (no ngrok token needed)
    ├── Medical_Search_Colab.ipynb     # Ready-to-run Colab notebook
    ├── requirements.txt               # Python dependencies
    ├── phase2_project_details.pdf     # Phase 2 submission PDF (team, roles, dataset, results)
    └── Medical_Search_Project_Documentation.pdf  # Preserved Phase 1 documentation
```

---

## How to Run Locally

```bash
cd IR_Project
pip install -r requirements.txt
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser.  
To run the console menu or verification demos instead:

```bash
python main.py
```

---

## How to Run on Google Colab

1. Upload `IR_Phase_2_Medical_Search_Hamad_Elias.zip` to the **Files** pane in Colab.
2. Run:
   ```python
   import os, zipfile
   with zipfile.ZipFile('IR_Phase_2_Medical_Search_Hamad_Elias.zip', 'r') as zf:
       zf.extractall('/content')
   os.chdir('/content/IR_Phase_2_Medical_Search_Hamad_Elias/IR_Project')
   !pip install -q -r requirements.txt
   from run_colab import launch
   launch(port=5000, inline_iframe=True, height=780)
   ```
   *(Or upload and open `Medical_Search_Colab.ipynb` directly inside Colab.)*

---

## Supported Query Modes & Verified Test Queries

| Mode | Syntax | Working Example | Expected Behavior |
| --- | --- | --- | --- |
| Keyword (Ranked) | Free text | `diabetes symptoms treatment` | Top 5 TF-IDF/cosine matches (`D51, D297, D36, D259, D428`) |
| Keyword + Reformulation | Toggle ON | `blood sugar control` | Expands `+glucose`; lifts P@5 from `0.20` to `0.60` |
| Boolean | `AND`, `OR`, `NOT`, `AND NOT` | `diabetes AND NOT gestational` | Exact set match excluding `D355` |
| Exact Phrase | `"words in quotes"` | `"symptoms of diabetes"` | 1 exact match: `D36` (pos `3`) |
| Exact Phrase (0 match) | `"words in quotes"` | `"diabetes treatment"` | 0 exact adjacent matches |
| Proximity | `term1 NEAR/k term2` | `diabetes NEAR/5 treatment` | 5 matches within 5 token positions (`D31, D51, D297, D356, D454`) |
| Proximity (0 match) | `term1 NEAR/k term2` | `skin NEAR/2 insulin` | 0 matches |
| Invalid Syntax | Unmatched quote / bad `k` | `"high blood pressure` / `diabetes NEAR/abc treatment` | Friendly error message (no crash) |

---

## Reproducing the Dataset

`dataset/documents.csv` is already included (`D1`–`D500`, 500 unique records, random seed `42`).  
If you need to rebuild it from `medquad_original_dataset.csv`:

```bash
python prepare_dataset.py
```

---

## Citations & Academic Notes

- **Dataset:** Ben Abacha, A., & Demner-Fushman, D. (2019). *A Question-Entailment Approach to Question Answering.* BMC Bioinformatics (MedQuAD corpus via `prithvi1029/medquad-medical-qa`).
- **Libraries:** `pandas`, `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`), `nltk` (`PorterStemmer`), and `Flask`.
- **AI Assistance:** Code refactoring, web interface template design, and documentation formatting were assisted with an AI language model; all outputs were executed and verified against the project dataset.
- **Note:** This system is strictly an academic Information Retrieval demonstration, not medical advice.
