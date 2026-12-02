"""
predict.py
----------
Load the trained model and classify one or more URLs.

    from src.predict import predict_url
    predict_url("http://paypal.com.secure-login.xyz/verify")
"""

from pathlib import Path

import joblib

from src.features import explain, extract_features, features_to_dataframe

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "model.joblib"

_BUNDLE = None


def load_model(path=MODEL_PATH):
    """Load (and cache) the saved model bundle."""
    global _BUNDLE
    if _BUNDLE is None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError("Model not found. Train it first:  python main.py train")
        _BUNDLE = joblib.load(path)
    return _BUNDLE


def risk_level(prob: float) -> str:
    if prob >= 0.85:
        return "CRITICAL"
    if prob >= 0.5:
        return "HIGH"
    if prob >= 0.25:
        return "MEDIUM"
    return "LOW"


def predict_url(url: str) -> dict:
    """Classify one URL and return the verdict with human-readable reasons."""
    bundle = load_model()
    model = bundle["model"]
    X = features_to_dataframe([url])
    prob = float(model.predict_proba(X)[0, 1])
    feats = extract_features(url)
    return {
        "url": url,
        "verdict": "MALICIOUS" if prob >= 0.5 else "SAFE",
        "malicious_probability": round(prob, 4),
        "risk_level": risk_level(prob),
        "reasons": explain(feats),
    }


def predict_many(urls) -> list:
    return [predict_url(u) for u in urls if u and u.strip()]


def print_result(r: dict) -> None:
    icon = "[!!]" if r["verdict"] == "MALICIOUS" else "[ok]"
    print(f"{icon} {r['verdict']:<9} risk={r['risk_level']:<8} p(malicious)={r['malicious_probability']:.3f}  {r['url']}")
    for reason in r["reasons"]:
        print(f"       - {reason}")
