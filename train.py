"""
train.py
--------
Supervised Machine Learning pipeline:
  1. load labelled URLs            (url, label)
  2. extract numeric features      (src/features.py)
  3. stratified train / test split (80 / 20)
  4. compare 4 classifiers with 5-fold cross-validation (training data only)
  5. pick the best one by CV F1-score, evaluate it on the untouched test set
  6. save model + metrics + plots

Run:
    python main.py train
    python main.py train --data my_real_dataset.csv
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no GUI needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from src.features import FEATURE_NAMES, features_to_dataframe  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "urls.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
REPORT_DIR = ROOT / "reports"

RANDOM_STATE = 42

GOOD_LABELS = {"0", "benign", "good", "legitimate", "legit", "safe", "clean"}
BAD_LABELS = {"1", "phishing", "malware", "malicious", "bad", "defacement", "spam", "phish"}


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_dataset(path) -> pd.DataFrame:
    """
    Load a CSV with a URL column and a label column.
    Accepted URL column names : url, URL, Url
    Accepted label columns    : label, type, class, status, result
    Labels may be 0/1 or words (benign/phishing/malware/defacement/...).
    """
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    if "url" not in cols:
        raise ValueError("CSV must contain a 'url' column.")
    label_col = next((cols[c] for c in ("label", "type", "class", "status", "result") if c in cols), None)
    if label_col is None:
        raise ValueError("CSV must contain a label column (label / type / class / status).")

    out = pd.DataFrame({"url": df[cols["url"]].astype(str), "raw": df[label_col].astype(str).str.lower().str.strip()})

    def to_binary(v):
        if v in GOOD_LABELS:
            return 0
        if v in BAD_LABELS:
            return 1
        return np.nan

    out["label"] = out["raw"].map(to_binary)
    unknown = out["label"].isna().sum()
    if unknown:
        print(f"[warn] dropping {unknown} rows with unknown labels")
    out = out.dropna(subset=["label"]).drop_duplicates(subset="url")
    out["label"] = out["label"].astype(int)
    return out[["url", "label"]].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def get_models() -> dict:
    return {
        "Logistic Regression": Pipeline(
            [("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]
        ),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=3, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, random_state=RANDOM_STATE
        ),
    }


def _scores(model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, prob), 4),
    }


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def _plot_confusion(model, X_test, y_test, name):
    cm = confusion_matrix(y_test, model.predict(X_test))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["Legitimate", "Malicious"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {name}")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def _plot_roc(fitted, X_test, y_test):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, m in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_test)[:, 1])
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, m.predict_proba(X_test)[:, 1]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "roc_curve.png", dpi=150)
    plt.close(fig)


def _plot_importance(model, name):
    est = model.named_steps["clf"] if isinstance(model, Pipeline) else model
    if hasattr(est, "feature_importances_"):
        imp = est.feature_importances_
    elif hasattr(est, "coef_"):
        imp = np.abs(est.coef_[0])
    else:
        return
    order = np.argsort(imp)[-15:]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([FEATURE_NAMES[i] for i in order], imp[order], color="#2b6cb0")
    ax.set_title(f"Top 15 Feature Importances - {name}")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main training routine
# ----------------------------------------------------------------------------
def train(data_path=DEFAULT_DATA, verbose=True) -> dict:
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} not found. Run:  python data/generate_dataset.py   (or pass --data your.csv)"
        )
    REPORT_DIR.mkdir(exist_ok=True)
    MODEL_PATH.parent.mkdir(exist_ok=True)

    df = load_dataset(data_path)
    if verbose:
        counts = df["label"].value_counts().to_dict()
        print(f"Loaded {len(df)} URLs  (legitimate={counts.get(0, 0)}, malicious={counts.get(1, 0)})")

    print("Extracting features ...")
    X = features_to_dataframe(df["url"])
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = {}, {}
    print("\nComparing models (5-fold cross-validation on training data) ...")
    for name, model in get_models().items():
        cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        model.fit(X_train, y_train)
        fitted[name] = model
        results[name] = {"cv_f1_mean": round(float(cv_f1.mean()), 4), "cv_f1_std": round(float(cv_f1.std()), 4)}
        results[name].update(_scores(model, X_test, y_test))
        if verbose:
            r = results[name]
            print(f"  {name:<20} CV-F1={r['cv_f1_mean']:.4f}  Test: acc={r['accuracy']:.4f} "
                  f"prec={r['precision']:.4f} rec={r['recall']:.4f} f1={r['f1']:.4f} auc={r['roc_auc']:.4f}")

    best_name = max(results, key=lambda k: results[k]["cv_f1_mean"])
    best = fitted[best_name]
    print(f"\nBest model (by cross-validated F1): {best_name}")
    print("\nTest-set classification report:")
    print(classification_report(y_test, best.predict(X_test), target_names=["Legitimate", "Malicious"], digits=4))

    _plot_confusion(best, X_test, y_test, best_name)
    _plot_roc(fitted, X_test, y_test)
    _plot_importance(best, best_name)

    summary = {
        "dataset": str(data_path.name),
        "n_urls": int(len(df)),
        "n_features": len(FEATURE_NAMES),
        "best_model": best_name,
        "models": results,
    }
    with open(REPORT_DIR / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    joblib.dump(
        {"model": best, "model_name": best_name, "feature_names": FEATURE_NAMES, "metrics": results[best_name]},
        MODEL_PATH,
        compress=3,
    )
    print(f"Saved model   -> {MODEL_PATH}")
    print(f"Saved reports -> {REPORT_DIR}")
    return summary


if __name__ == "__main__":
    train()
