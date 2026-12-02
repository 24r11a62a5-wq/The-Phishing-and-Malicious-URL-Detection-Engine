"""
features.py
-----------
Turns a raw URL string into a fixed-length numeric feature vector.

Only the URL text itself is analysed (lexical + host based features).
No network request is ever made, so it is safe and fast to run on any URL.
"""

import math
import re
from urllib.parse import urlparse

import pandas as pd

# ----------------------------------------------------------------------------
# Reference lists used by the feature extractor
# ----------------------------------------------------------------------------
SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "secure", "account", "update", "confirm",
    "banking", "password", "wallet", "support", "billing", "invoice",
    "suspend", "unlock", "validate", "authenticate", "recover", "webscr",
]

BRANDS = [
    "paypal", "google", "microsoft", "apple", "amazon", "facebook", "netflix",
    "instagram", "whatsapp", "linkedin", "dropbox", "adobe", "sbi", "hdfc",
    "icici", "chase", "wellsfargo", "bankofamerica", "ebay", "outlook",
    "office365", "yahoo", "steam", "coinbase", "binance", "metamask",
]

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly",
    "rb.gy", "shorturl.at", "buff.ly", "tiny.cc",
}

SUSPICIOUS_TLDS = {
    "xyz", "top", "tk", "ml", "ga", "cf", "gq", "click", "link", "work",
    "support", "buzz", "icu", "rest", "monster", "online", "site", "live",
    "zip", "mov",
}

SUSPICIOUS_EXTENSIONS = (
    ".exe", ".scr", ".zip", ".rar", ".apk", ".msi", ".jar", ".bat", ".cmd",
    ".vbs", ".js", ".iso", ".dmg",
)

# Common two-part public suffixes (so "bbc.co.uk" -> domain "bbc")
TWO_PART_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "co.in", "ac.in", "gov.in",
    "org.in", "net.in", "com.au", "co.nz", "co.jp", "com.br", "co.za",
}

IPV4_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")
HEX_IP_RE = re.compile(r"^0x[0-9a-f]+$")
DEC_IP_RE = re.compile(r"^\d{8,10}$")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
ENCODED_RE = re.compile(r"%[0-9a-fA-F]{2}")
SPECIAL_CHARS = set("@?&=%#~$!*,;")

# Order matters: this is the column order used by the model.
FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "query_length",
    "dot_count", "hyphen_count", "host_hyphen_count", "underscore_count",
    "slash_count", "digit_count", "digit_ratio", "special_char_count",
    "has_at_symbol", "has_ip_host", "uses_https", "has_port",
    "subdomain_count", "suspicious_tld", "is_shortener", "keyword_count",
    "brand_mismatch", "has_punycode", "double_slash_in_path",
    "encoded_char_count", "path_depth", "host_entropy",
    "longest_token_length", "suspicious_extension", "digits_in_domain",
    "domain_length", "query_param_count",
]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _with_scheme(url: str) -> str:
    """Add http:// when the user typed a bare domain such as 'example.com/x'."""
    return url if SCHEME_RE.match(url) else "http://" + url


def _safe_parse(full_url: str):
    """Parse a URL without ever raising (malformed URLs return empty parts)."""
    try:
        parsed = urlparse(full_url)
        host = (parsed.hostname or "").lower()
        path, query = parsed.path or "", parsed.query or ""
    except ValueError:
        return "", "", "", None
    try:
        port = parsed.port
    except ValueError:
        port = None
    return host, path, query, port


def _is_ip(host: str) -> bool:
    return bool(
        IPV4_RE.match(host)
        or HEX_IP_RE.match(host)
        or DEC_IP_RE.match(host)
        or ":" in host  # IPv6
    )


def split_host(host: str):
    """Return (subdomain_labels, domain_label, suffix) for a hostname."""
    labels = [x for x in host.split(".") if x]
    if len(labels) < 2:
        return [], host, ""
    suffix_len = 1
    if len(labels) >= 3 and ".".join(labels[-2:]) in TWO_PART_SUFFIXES:
        suffix_len = 2
    suffix = ".".join(labels[-suffix_len:])
    domain_label = labels[-suffix_len - 1]
    subs = labels[: -suffix_len - 1]
    return subs, domain_label, suffix


def _entropy(text: str) -> float:
    """Shannon entropy – random-looking hostnames score higher."""
    if not text:
        return 0.0
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


# ----------------------------------------------------------------------------
# Main API
# ----------------------------------------------------------------------------
def extract_features(url: str) -> dict:
    """Return a dict {feature_name: number} for one URL."""
    raw = (url or "").strip()
    lower = raw.lower()
    full = _with_scheme(raw)
    host, path, query, port = _safe_parse(full)
    if _is_ip(host):
        subs, domain_label, suffix = [], "", ""  # an IP has no domain name parts
    else:
        subs, domain_label, suffix = split_host(host)
    subs_clean = [s for s in subs if s != "www"]
    tld = suffix.split(".")[-1] if suffix else ""
    registered = f"{domain_label}.{suffix}" if suffix else host

    digit_count = sum(ch.isdigit() for ch in raw)
    n = len(raw)

    # Brand name appears in the URL but is NOT the real registered domain.
    host_and_path = host + path.lower()
    brand_mismatch = int(
        any(b in host_and_path and domain_label != b for b in BRANDS)
    )

    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", raw) if t]

    feats = {
        "url_length": n,
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "dot_count": raw.count("."),
        "hyphen_count": raw.count("-"),
        "host_hyphen_count": host.count("-"),
        "underscore_count": raw.count("_"),
        "slash_count": raw.count("/"),
        "digit_count": digit_count,
        "digit_ratio": digit_count / n if n else 0.0,
        "special_char_count": sum(ch in SPECIAL_CHARS for ch in raw),
        "has_at_symbol": int("@" in raw),
        "has_ip_host": int(_is_ip(host)),
        "uses_https": int(full.lower().startswith("https://")),
        "has_port": int(port not in (None, 80, 443)),
        "subdomain_count": len(subs_clean),
        "suspicious_tld": int(tld in SUSPICIOUS_TLDS),
        "is_shortener": int(registered in SHORTENERS or host in SHORTENERS),
        "keyword_count": sum(w in lower for w in SUSPICIOUS_WORDS),
        "brand_mismatch": brand_mismatch,
        "has_punycode": int("xn--" in host),
        "double_slash_in_path": int("//" in path),
        "encoded_char_count": len(ENCODED_RE.findall(raw)),
        "path_depth": len([p for p in path.split("/") if p]),
        "host_entropy": _entropy(host),
        "longest_token_length": max((len(t) for t in tokens), default=0),
        "suspicious_extension": int(path.lower().endswith(SUSPICIOUS_EXTENSIONS)),
        "digits_in_domain": sum(ch.isdigit() for ch in domain_label),
        "domain_length": len(domain_label),
        "query_param_count": (query.count("&") + 1) if query else 0,
    }
    return feats


def features_to_dataframe(urls) -> pd.DataFrame:
    """Build a DataFrame (one row per URL) with columns in FEATURE_NAMES order."""
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def explain(feats: dict) -> list:
    """Human readable red flags (used to explain a verdict to the user)."""
    reasons = []
    if feats["has_ip_host"]:
        reasons.append("Uses an IP address instead of a domain name")
    if feats["has_at_symbol"]:
        reasons.append("Contains '@' (can hide the real destination)")
    if feats["brand_mismatch"]:
        reasons.append("Mentions a well-known brand but the real domain is different")
    if feats["suspicious_tld"]:
        reasons.append("Uses a top-level domain often abused by attackers")
    if feats["is_shortener"]:
        reasons.append("Uses a URL shortener (real destination is hidden)")
    if feats["keyword_count"] >= 2:
        reasons.append("Contains several sensitive words (login, verify, secure, ...)")
    elif feats["keyword_count"] == 1:
        reasons.append("Contains a sensitive word (login, verify, account, ...)")
    if feats["subdomain_count"] >= 3:
        reasons.append("Has many subdomains")
    if feats["has_punycode"]:
        reasons.append("Uses punycode (possible look-alike characters)")
    if feats["suspicious_extension"]:
        reasons.append("Points directly to an executable/archive file")
    if feats["url_length"] > 75:
        reasons.append("Very long URL")
    if feats["host_hyphen_count"] >= 2:
        reasons.append("Many hyphens in the domain name")
    if feats["digits_in_domain"] >= 2:
        reasons.append("Digits mixed into the domain name (possible look-alike)")
    if feats["has_port"]:
        reasons.append("Uses a non-standard port")
    if feats["encoded_char_count"] >= 3:
        reasons.append("Many percent-encoded characters")
    if feats["double_slash_in_path"]:
        reasons.append("Contains '//' inside the path (possible redirect trick)")
    if not feats["uses_https"]:
        reasons.append("Does not use HTTPS")
    return reasons
