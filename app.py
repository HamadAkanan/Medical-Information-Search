import os
from flask import Flask, jsonify, render_template, request
from query_parser import QuerySyntaxError
from search_engine import MedicalSearchEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)

# Initialize engine once at startup (automatically reloads saved positional index)
engine = MedicalSearchEngine(base_dir=BASE_DIR)


@app.route("/")
def index():
    return render_template("index.html", summary=engine.summary())


@app.route("/api/summary")
def api_summary():
    return jsonify({"ok": True, **engine.summary()})


@app.route("/api/search", methods=["POST"])
def api_search():
    payload = request.get_json(silent=True) or {}
    query = payload.get("query", "")
    mode = payload.get("mode", "keyword")
    top_k = payload.get("top_k", 5)
    apply_reformulation = bool(payload.get("reformulate", False))
    try:
        result = engine.search(
            query=query,
            mode=mode,
            top_k=top_k,
            apply_reformulation=apply_reformulation,
        )
        return jsonify(result)
    except QuerySyntaxError as err:
        return jsonify({"ok": False, "error": str(err)}), 400
    except Exception as err:
        return jsonify({"ok": False, "error": f"Unexpected search error: {err}"}), 500


@app.route("/api/reformulate", methods=["POST"])
def api_reformulate():
    payload = request.get_json(silent=True) or {}
    query = payload.get("query", "")
    top_k = payload.get("top_k", 5)
    try:
        top_k = max(1, min(int(top_k), 10))
    except (TypeError, ValueError):
        top_k = 5
    try:
        return jsonify(engine.compare_reformulation(query=query, top_k=top_k))
    except QuerySyntaxError as err:
        return jsonify({"ok": False, "error": str(err)}), 400


@app.route("/api/text_index", methods=["GET", "POST"])
def api_text_index():
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
    else:
        payload = request.args.to_dict()
    doc_id = payload.get("doc_id", "D36")
    query = payload.get("query", "symptoms of diabetes")
    lookup_term = payload.get("term", "diabetes")
    phrase = payload.get("phrase", "symptoms of diabetes")
    verify_reload = str(payload.get("verify_reload", "false")).lower() in {"true", "1", "yes"}
    return jsonify(
        engine.inspect_text_and_index(
            doc_id=doc_id,
            query=query,
            lookup_term=lookup_term,
            phrase=phrase,
            run_reload_check=verify_reload,
        )
    )


@app.route("/api/compression")
def api_compression():
    rebuild = request.args.get("rebuild", "false").lower() in {"true", "1", "yes"}
    return jsonify({"ok": True, **engine.compression_report(rebuild=rebuild)})


@app.route("/api/evaluation")
def api_evaluation():
    return jsonify({"ok": True, **engine.evaluation_report()})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting Medical Information Search Web App on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
