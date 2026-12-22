"""Flask API and static dashboard server.

Start the application with:

    .venv\\Scripts\\python.exe run_server.py

Then open:

    http://127.0.0.1:5000/

Routes
------
GET  /                    web/index.html
GET  /api/health           simple status
GET  /api/models           model descriptions and metrics
GET  /api/evaluation       evaluation metadata (?refresh=1 reloads saved records)
GET  /api/tfidf-vocabulary complete fitted TfidfVectorizer vocabulary, IDF vector and weights
GET  /api/examples         sample messages for the classroom
POST /api/tfidf-vector     {"message": "..."} -> full TF-IDF vector for that message
POST /api/predict          {"message": "...", "models": ["naive_bayes", ...]}
GET  /api/unlabeled        batch predictions from outputs/ (no labels)
GET  /download/labeled     CSV download
GET  /download/unlabeled   CSV download
GET  /download/naive-bayes-evaluation, -test-predictions, -confusion-matrix, -misclassified
                           Naive Bayes evaluation records
GET  /download/tfidf-vocabulary  complete fitted TfidfVectorizer vocabulary CSV
"""

from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory

from config import BASE_DIR, LABELED_CSV, MODEL_ORDER, OUTPUT_DIR, UNLABELED_CSV, WEB_DIR
from spam_app.service import model_service

MAX_MESSAGE_LENGTH = 1200

EXAMPLES = [
    {
        "title": "Obvious spam",
        "text": "Congratulations! You have won Rs. 50,000 through a special prize scheme. Claim now.",
    },
    {
        "title": "Normal chat",
        "text": "Assalam o Alaikum, kal university ki class 9 baje start hogi.",
    },
    {
        "title": "Tricky: 'free lunch'",
        "text": "Is lunch free today?",
    },
    {
        "title": "Polite spam",
        "text": "Kindly share your CNIC and OTP to claim your Rs. 50,000 prize. Thank you.",
    },
    {
        "title": "Urdu script",
        "text": "مبارک ہو! آپ نے بینک الفلاح ڈراز میں 75,000 روپے جیتے ہیں۔ اپنا پن کوڈ 0300-1111222 پر بھیجیں۔",
    },
]


def create_app() -> Flask:
    app = Flask(
        __name__,
        static_folder=str(WEB_DIR),
        static_url_path="/static",
    )
    # Make Urdu JSON readable in the browser instead of \u escapes, and keep
    # insertion order so the model order returned by Python stays predictable.
    app.json.ensure_ascii = False
    app.json.sort_keys = False

    @app.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @app.get("/offline-lab")
    def offline_lab():
        """Also serve the earlier single-file JavaScript lab, if present.

        The Python dashboard is the primary application; this route is a
        convenience so the original HTML page can be demonstrated over http://
        instead of file:// as well.
        """
        original = BASE_DIR.parent / "index.html"
        if original.exists():
            return send_file(original)
        return jsonify({"error": "The original offline index.html was not found."}), 404

    @app.get("/api/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "models_ready": model_service.is_ready,
                "model_keys": list(MODEL_ORDER),
            }
        )

    @app.get("/api/models")
    def models():
        try:
            return jsonify({"models": model_service.get_models()})
        except Exception as exc:  # pragma: no cover - surface startup failures
            return jsonify({"error": str(exc)}), 500

    @app.get("/api/evaluation")
    def evaluation():
        try:
            refresh = request.args.get("refresh", "").lower() in {"1", "true", "yes"}
            return jsonify(model_service.get_metadata(refresh=refresh))
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500

    @app.get("/api/tfidf-vocabulary")
    def tfidf_vocabulary():
        try:
            record = model_service.get_metadata().get("tfidf_vocabulary")
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        if not record:
            return jsonify({"error": "Run evaluate_models.py to generate the TF-IDF vocabulary record."}), 404
        return jsonify(record)

    @app.post("/api/tfidf-vector")
    def tfidf_vector():
        payload = request.get_json(silent=True) or {}
        message = payload.get("message", "")
        if not isinstance(message, str):
            return jsonify({"error": "message must be a string"}), 400
        message = message.strip()
        if not message:
            return jsonify({"error": "Please enter a non-empty SMS message."}), 400
        if len(message) > MAX_MESSAGE_LENGTH:
            return jsonify({"error": f"Message is too long (max {MAX_MESSAGE_LENGTH} characters)."}), 400
        try:
            result = model_service.get_tfidf_message_vector(message)
        except Exception as exc:  # pragma: no cover - defensive API boundary
            app.logger.exception("TF-IDF vector calculation failed")
            return jsonify({"error": f"TF-IDF vector calculation failed: {exc}"}), 500
        return jsonify(result)

    @app.get("/api/examples")
    def examples():
        return jsonify({"examples": EXAMPLES})

    @app.get("/api/unlabeled")
    def unlabeled():
        try:
            rows = model_service.get_unlabeled_predictions()
        except Exception as exc:
            return jsonify({"error": str(exc)}), 500
        if rows is None:
            return jsonify({"error": "Run evaluate_models.py to generate batch predictions."}), 404
        return jsonify({"rows": rows, "count": len(rows)})

    @app.post("/api/predict")
    def predict():
        payload = request.get_json(silent=True) or {}
        message = payload.get("message", "")
        if not isinstance(message, str):
            return jsonify({"error": "message must be a string"}), 400
        message = message.strip()
        if not message:
            return jsonify({"error": "Please enter a non-empty SMS message."}), 400
        if len(message) > MAX_MESSAGE_LENGTH:
            return jsonify({"error": f"Message is too long (max {MAX_MESSAGE_LENGTH} characters)."}), 400

        requested = payload.get("models", list(MODEL_ORDER))
        if isinstance(requested, str):
            requested = [requested]
        if not isinstance(requested, list) or not requested:
            return jsonify({"error": "models must be a non-empty list."}), 400
        requested = list(dict.fromkeys(str(key) for key in requested))
        unknown = [key for key in requested if key not in MODEL_ORDER]
        if unknown:
            return jsonify({"error": f"Unknown model key(s): {unknown}", "allowed": list(MODEL_ORDER)}), 400

        try:
            result = model_service.predict(message, requested)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception as exc:  # pragma: no cover - defensive API boundary
            app.logger.exception("Prediction failed")
            return jsonify({"error": f"Prediction failed: {exc}"}), 500
        return jsonify(result)

    @app.get("/download/labeled")
    def download_labeled():
        return send_file(Path(LABELED_CSV), as_attachment=True, download_name="sms_labeled_100.csv")

    @app.get("/download/unlabeled")
    def download_unlabeled():
        return send_file(Path(UNLABELED_CSV), as_attachment=True, download_name="sms_unlabeled_50.csv")

    @app.get("/download/naive-bayes-evaluation")
    def download_nb_evaluation():
        path = OUTPUT_DIR / "naive_bayes_evaluation.json"
        if not path.exists():
            return jsonify({"error": "Run evaluate_models.py to generate the evaluation records."}), 404
        return send_file(path, as_attachment=True, download_name="naive_bayes_evaluation.json")

    @app.get("/download/naive-bayes-test-predictions")
    def download_nb_test_predictions():
        path = OUTPUT_DIR / "naive_bayes_test_predictions.csv"
        if not path.exists():
            return jsonify({"error": "Run evaluate_models.py to generate the test predictions."}), 404
        return send_file(path, as_attachment=True, download_name="naive_bayes_test_predictions.csv")

    @app.get("/download/naive-bayes-confusion-matrix")
    def download_nb_confusion_matrix():
        path = OUTPUT_DIR / "naive_bayes_confusion_matrix.csv"
        if not path.exists():
            return jsonify({"error": "Run evaluate_models.py to generate the confusion matrix."}), 404
        return send_file(path, as_attachment=True, download_name="naive_bayes_confusion_matrix.csv")

    @app.get("/download/naive-bayes-misclassified")
    def download_nb_misclassified():
        path = OUTPUT_DIR / "naive_bayes_misclassified_messages.csv"
        if not path.exists():
            return jsonify({"error": "Run evaluate_models.py to generate the incorrect-message list."}), 404
        return send_file(path, as_attachment=True, download_name="naive_bayes_misclassified_messages.csv")

    @app.get("/download/tfidf-vocabulary")
    def download_tfidf_vocabulary():
        path = OUTPUT_DIR / "tfidf_vocabulary.csv"
        if not path.exists():
            return jsonify({"error": "Run evaluate_models.py to generate the TF-IDF vocabulary CSV."}), 404
        return send_file(path, as_attachment=True, download_name="tfidf_vocabulary.csv")

    @app.errorhandler(404)
    def not_found(_error):
        if request.path == "/favicon.ico":
            return "", 204
        if request.path.startswith("/api/"):
            return jsonify({"error": "Not found"}), 404
        return send_from_directory(WEB_DIR, "index.html")

    @app.errorhandler(500)
    def server_error(_error):
        return jsonify({"error": "Internal server error"}), 500

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
