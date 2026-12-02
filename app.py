"""
app.py - Flask web interface + JSON API

    python main.py web
    -> http://127.0.0.1:5000

API:
    POST /api/predict   {"url": "http://example.com"}
"""

from flask import Flask, jsonify, render_template, request

from src.predict import load_model, predict_url

app = Flask(__name__)
MAX_URL_LENGTH = 2048


@app.route("/", methods=["GET", "POST"])
def index():
    result, error = None, None
    url = ""
    if request.method == "POST":
        url = (request.form.get("url") or "").strip()
        if not url:
            error = "Please enter a URL."
        elif len(url) > MAX_URL_LENGTH:
            error = f"URL is too long (max {MAX_URL_LENGTH} characters)."
        else:
            result = predict_url(url)
    model_info = load_model()
    return render_template(
        "index.html", result=result, error=error, url=url,
        model_name=model_info["model_name"], accuracy=model_info["metrics"]["accuracy"],
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    url = (data.get("url") or "").strip()
    if not url:
        return jsonify({"error": "Send JSON like {\"url\": \"http://example.com\"}"}), 400
    if len(url) > MAX_URL_LENGTH:
        return jsonify({"error": "URL too long"}), 400
    return jsonify(predict_url(url))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
