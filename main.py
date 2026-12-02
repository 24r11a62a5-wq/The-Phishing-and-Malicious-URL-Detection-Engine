"""
main.py  -  single entry point for the Phishing & Malicious URL Detection Engine

    python main.py                     -> does everything: dataset -> train -> demo
    python main.py train               -> (re)train the model
    python main.py train --data x.csv  -> train on your own CSV (url,label)
    python main.py predict URL [URL..] -> classify URLs
    python main.py predict --file urls.txt
    python main.py web                 -> start the web app (http://127.0.0.1:5000)
    python main.py test                -> run unit tests
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "urls.csv"
MODEL_FILE = ROOT / "models" / "model.joblib"

DEMO_URLS = [
    "https://www.wikipedia.org/wiki/Machine_learning",
    "https://github.com/24r11a62a5-wq/File-Integrity-Checker",
    "https://accounts.google.com/signin/v2/identifier",
    "http://paypal.com.secure-verify-account.xyz/login.php",
    "http://192.168.45.23:8080/bank/update/confirm.php",
    "http://www.google.com@malicious-site.top/login",
    "https://paypa1-secure-login.top/verify/account",
    "http://download-free-crack.ru/files/setup77.exe",
]


def ensure_dataset():
    if not DATA_FILE.exists():
        print("Dataset not found - generating it ...")
        subprocess.check_call([sys.executable, str(ROOT / "data" / "generate_dataset.py")])


def model_is_usable():
    """True if a saved model exists AND loads with the installed scikit-learn."""
    if not MODEL_FILE.exists():
        return False
    try:
        import warnings
        warnings.simplefilter("error")  # a version-mismatch warning means: retrain
        from src.predict import load_model
        load_model()
        return True
    except Exception:
        return False
    finally:
        warnings.simplefilter("default")


def ensure_model():
    if not model_is_usable():
        print("No usable trained model found - training a new one (about a minute) ...")
        ensure_dataset()
        from src.train import train
        train()
        import src.predict as sp
        sp._BUNDLE = None  # make sure the fresh model is loaded


def cmd_train(args):
    from src.train import train
    data = Path(args.data) if args.data else DATA_FILE
    if not args.data:
        ensure_dataset()
    train(data)


def cmd_predict(args):
    from src.predict import predict_many, print_result
    ensure_model()
    urls = list(args.urls)
    if args.file:
        urls += [ln.strip() for ln in Path(args.file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not urls:
        print("Give at least one URL, e.g.  python main.py predict http://example.com/login")
        return
    for r in predict_many(urls):
        print_result(r)


def cmd_web(args):
    ensure_model()
    from app import app
    print(f"\nOpen http://127.0.0.1:{args.port} in your browser  (Ctrl+C to stop)\n")
    app.run(host="127.0.0.1", port=args.port, debug=False)


def cmd_test(_args):
    sys.exit(subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=ROOT))


def cmd_all(_args):
    print("=" * 70)
    print(" Phishing & Malicious URL Detection Engine")
    print("=" * 70)
    ensure_dataset()
    if model_is_usable():
        print("Trained model found - skipping training (use 'python main.py train' to retrain).")
    else:
        ensure_model()
    from src.predict import predict_many, print_result
    print("\n--- Demo predictions ---")
    for r in predict_many(DEMO_URLS):
        print_result(r)
    print("\nNext steps:")
    print("  python main.py predict <url>   classify any URL")
    print("  python main.py web             open the web interface")


def build_parser():
    p = argparse.ArgumentParser(description="Phishing & Malicious URL Detection Engine")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("train", help="train the model")
    t.add_argument("--data", help="CSV with columns url,label (default: data/urls.csv)")
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="classify URL(s)")
    pr.add_argument("urls", nargs="*", help="one or more URLs")
    pr.add_argument("--file", help="text file with one URL per line")
    pr.set_defaults(func=cmd_predict)

    w = sub.add_parser("web", help="start the web interface")
    w.add_argument("--port", type=int, default=5000)
    w.set_defaults(func=cmd_web)

    te = sub.add_parser("test", help="run unit tests")
    te.set_defaults(func=cmd_test)
    return p


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    (args.func if getattr(args, "func", None) else cmd_all)(args)
