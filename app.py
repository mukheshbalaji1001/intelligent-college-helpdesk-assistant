"""Flask Web Server for the Intelligent College Helpdesk Assistant.

Run locally:
  python app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, Response, jsonify, request, send_file

from engine import HelpdeskEngine
from evaluate import evaluate_engine, load_test_dataset, sweep_thresholds
from knowledge_base import BASE_DIR

INDEX_HTML = BASE_DIR / "static" / "index.html"

# Small validation helpers (keeps routes clean without extra frameworks)

def _get_json() -> Dict[str, Any]:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}

def _as_str_list(val: Any) -> List[str]:
    if not isinstance(val, list):
        return []
    return [str(item) for item in val]

# App factory

def create_app() -> Flask:
    engine = HelpdeskEngine()
    app = Flask(__name__, static_folder=None)
    app.config["ENGINE"] = engine

    @app.get("/")
    def home():
        if not INDEX_HTML.exists():
            return jsonify({"message": "Flask API is running. Check /api/health."})
        resp = send_file(str(INDEX_HTML))
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", **engine.system_info()})

    @app.post("/api/ask")
    def ask():
        payload = _get_json()
        query = payload.get("query", "")
        if not isinstance(query, str):
            query = ""
        if len(query) > 500:
            return jsonify({"detail": "Query must be 500 characters or fewer."}), 400

        top_k = payload.get("top_k")
        if top_k is not None:
            try:
                top_k = int(top_k)
                if not (1 <= top_k <= 10):
                    raise ValueError
            except (TypeError, ValueError):
                return jsonify({"detail": "top_k must be an integer between 1 and 10."}), 400

        threshold = payload.get("threshold")
        if threshold is not None:
            try:
                threshold = float(threshold)
                if not (0.0 <= threshold <= 1.0):
                    raise ValueError
            except (TypeError, ValueError):
                return jsonify({"detail": "threshold must be a number between 0.0 and 1.0."}), 400

        last_query = payload.get("last_query")
        if last_query is not None and not isinstance(last_query, str):
            last_query = None
        history = payload.get("history") if isinstance(payload.get("history"), list) else []

        result = engine.ask(
            query=query,
            top_k=top_k,
            threshold=threshold,
            last_query=last_query,
            history=history,
        )
        return jsonify(result.to_dict())

    @app.get("/api/kb")
    def list_kb():
        engine.reload_if_changed()
        category = request.args.get("category")
        search = request.args.get("search")
        entries = engine.kb.entries

        if category and category.lower() != "all":
            entries = [e for e in entries if e.category.lower() == category.lower()]
        if search and search.strip():
            needle = search.strip().lower()
            entries = [
                e for e in entries
                if needle in e.id.lower()
                or needle in e.question.lower()
                or needle in e.answer.lower()
                or any(needle in p.lower() for p in e.paraphrases)
                or any(needle in t.lower() for t in e.tags)
            ]

        return jsonify({
            "summary": engine.kb.summary(),
            "count": len(entries),
            "entries": [e.to_dict() for e in entries],
        })

    @app.post("/api/kb/add")
    def add_kb():
        payload = _get_json()
        category = str(payload.get("category") or "").strip()
        question = str(payload.get("question") or "").strip()
        answer = str(payload.get("answer") or "").strip()
        if len(category) < 2 or len(question) < 5 or len(answer) < 5:
            return jsonify({"detail": "category (min 2), question (min 5), and answer (min 5) are required."}), 400
        try:
            entry = engine.kb.add_entry(
                category=category,
                question=question,
                answer=answer,
                paraphrases=_as_str_list(payload.get("paraphrases")),
                tags=_as_str_list(payload.get("tags")),
            )
            engine.reindex()
            return jsonify({
                "message": f"Added {entry.id}",
                "entry": entry.to_dict(),
                "summary": engine.kb.summary(),
            }), 201
        except ValueError as exc:
            return jsonify({"detail": str(exc)}), 400

    @app.put("/api/kb/<entry_id>")
    def update_kb(entry_id: str):
        payload = _get_json()
        try:
            entry = engine.kb.update_entry(
                entry_id=entry_id,
                category=payload.get("category"),
                question=payload.get("question"),
                answer=payload.get("answer"),
                paraphrases=payload.get("paraphrases"),
                tags=payload.get("tags"),
            )
        except ValueError as exc:
            return jsonify({"detail": str(exc)}), 400
        if entry is None:
            return jsonify({"detail": f"Entry '{entry_id}' not found."}), 404
        engine.reindex()
        return jsonify({
            "message": f"Updated {entry.id}",
            "entry": entry.to_dict(),
            "summary": engine.kb.summary(),
        })

    @app.delete("/api/kb/<entry_id>")
    def delete_kb(entry_id: str):
        if not engine.kb.delete_entry(entry_id):
            return jsonify({"detail": f"Entry '{entry_id}' not found."}), 404
        engine.reindex()
        return jsonify({"message": f"Deleted {entry_id}", "summary": engine.kb.summary()})

    @app.post("/api/kb/import-csv")
    def import_csv():
        payload = _get_json()
        csv_text = str(payload.get("csv_text") or "")
        if len(csv_text.strip()) < 10:
            return jsonify({"detail": "csv_text is too short or empty."}), 400
        added, errors = engine.kb.import_csv_text(csv_text)
        if added:
            engine.reindex()
        return jsonify({
            "added_count": len(added),
            "errors": errors,
            "summary": engine.kb.summary(),
        })

    @app.get("/api/kb/export")
    def export_kb():
        engine.reload_if_changed()
        fmt = (request.args.get("format") or "json").lower()
        if fmt not in {"json", "csv"}:
            return jsonify({"detail": "format must be 'json' or 'csv'."}), 400
        if fmt == "csv":
            return Response(
                engine.kb.export_csv_text(),
                mimetype="text/csv; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="knowledge_base.csv"'},
            )
        return Response(
            json.dumps([e.to_dict() for e in engine.kb.entries], indent=2, ensure_ascii=False),
            mimetype="application/json; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="knowledge_base.json"'},
        )

    @app.post("/api/kb/reload")
    def reload_kb():
        return jsonify({
            "message": "Knowledge base reloaded and reindexed.",
            "summary": engine.force_reload(),
        })

    @app.get("/api/config")
    def get_config():
        return jsonify(engine.config.to_dict())

    @app.patch("/api/config")
    def update_config():
        payload = _get_json()
        if "similarity_threshold" in payload and payload["similarity_threshold"] is not None:
            try:
                val = float(payload["similarity_threshold"])
                if not (0.0 <= val <= 1.0):
                    raise ValueError
                engine.config.similarity_threshold = val
            except (TypeError, ValueError):
                return jsonify({"detail": "similarity_threshold must be between 0.0 and 1.0."}), 400

        if "ambiguity_margin" in payload and payload["ambiguity_margin"] is not None:
            try:
                val = float(payload["ambiguity_margin"])
                if not (0.0 <= val <= 0.5):
                    raise ValueError
                engine.config.ambiguity_margin = val
            except (TypeError, ValueError):
                return jsonify({"detail": "ambiguity_margin must be between 0.0 and 0.5."}), 400

        if "top_k" in payload and payload["top_k"] is not None:
            try:
                val = int(payload["top_k"])
                if not (1 <= val <= 10):
                    raise ValueError
                engine.config.top_k = val
            except (TypeError, ValueError):
                return jsonify({"detail": "top_k must be between 1 and 10."}), 400

        engine.config.save()
        return jsonify(engine.config.to_dict())

    @app.get("/api/eval")
    def get_eval():
        test_path = Path(engine.config.test_dataset_path)
        if not test_path.exists():
            return jsonify({"detail": "Test dataset not found."}), 404
        raw_tau = request.args.get("threshold")
        if raw_tau is not None:
            try:
                tau = float(raw_tau)
                if not (0.0 <= tau <= 1.0):
                    raise ValueError
            except (TypeError, ValueError):
                return jsonify({"detail": "threshold must be between 0.0 and 1.0."}), 400
        else:
            tau = engine.config.similarity_threshold

        cases = load_test_dataset(test_path)
        return jsonify({
            "evaluation": evaluate_engine(engine, cases, threshold=tau),
            "threshold_sweep": sweep_thresholds(engine, cases),
        })

    return app

app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
