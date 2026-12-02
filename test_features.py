import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.features import FEATURE_NAMES, extract_features, features_to_dataframe, split_host  # noqa: E402


class TestFeatures(unittest.TestCase):
    def test_all_features_present(self):
        f = extract_features("https://www.example.com/index.html")
        self.assertEqual(list(f.keys()), FEATURE_NAMES)

    def test_https_flag(self):
        self.assertEqual(extract_features("https://example.com")["uses_https"], 1)
        self.assertEqual(extract_features("http://example.com")["uses_https"], 0)

    def test_ip_host(self):
        self.assertEqual(extract_features("http://192.168.1.5/login")["has_ip_host"], 1)
        self.assertEqual(extract_features("http://example.com/login")["has_ip_host"], 0)

    def test_at_symbol(self):
        self.assertEqual(extract_features("http://www.google.com@evil.top/")["has_at_symbol"], 1)

    def test_shortener(self):
        self.assertEqual(extract_features("https://bit.ly/3abcXYZ")["is_shortener"], 1)

    def test_suspicious_tld_and_keywords(self):
        f = extract_features("http://secure-login-verify.xyz/account")
        self.assertEqual(f["suspicious_tld"], 1)
        self.assertGreaterEqual(f["keyword_count"], 3)

    def test_brand_mismatch(self):
        self.assertEqual(extract_features("http://paypal.com.evil-site.xyz/login")["brand_mismatch"], 1)
        self.assertEqual(extract_features("https://www.paypal.com/signin")["brand_mismatch"], 0)

    def test_subdomain_count_ignores_www(self):
        self.assertEqual(extract_features("https://www.example.com")["subdomain_count"], 0)
        self.assertEqual(extract_features("https://a.b.c.example.com")["subdomain_count"], 3)

    def test_two_part_suffix(self):
        self.assertEqual(split_host("www.bbc.co.uk"), (["www"], "bbc", "co.uk"))

    def test_executable_extension(self):
        self.assertEqual(extract_features("http://x.ru/files/setup.exe")["suspicious_extension"], 1)

    def test_url_without_scheme(self):
        f = extract_features("example.com/path")
        self.assertEqual(f["host_length"], len("example.com"))

    def test_malformed_input_does_not_crash(self):
        for bad in ["", "   ", "http://[::1", "http://exa mple.com:99999999/", "////", "http://:80", None]:
            f = extract_features(bad)
            self.assertEqual(list(f.keys()), FEATURE_NAMES)

    def test_dataframe_shape(self):
        df = features_to_dataframe(["http://a.com", "https://b.org/x"])
        self.assertEqual(df.shape, (2, len(FEATURE_NAMES)))


class TestPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_file = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
        if not model_file.exists():
            raise unittest.SkipTest("model not trained yet (run: python main.py train)")

    def test_output_format(self):
        from src.predict import predict_url
        r = predict_url("http://paypal.com.secure-verify.xyz/login.php")
        for key in ("url", "verdict", "malicious_probability", "risk_level", "reasons"):
            self.assertIn(key, r)
        self.assertIn(r["verdict"], ("SAFE", "MALICIOUS"))
        self.assertTrue(0.0 <= r["malicious_probability"] <= 1.0)

    def test_obvious_phishing_and_legit(self):
        from src.predict import predict_url
        self.assertEqual(predict_url("http://paypal.com.secure-verify-account.xyz/login.php")["verdict"], "MALICIOUS")
        self.assertEqual(predict_url("https://www.wikipedia.org/wiki/Machine_learning")["verdict"], "SAFE")


if __name__ == "__main__":
    unittest.main()
