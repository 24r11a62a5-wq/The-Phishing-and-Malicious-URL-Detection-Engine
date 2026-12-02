"""
generate_dataset.py
-------------------
Creates data/urls.csv  (columns: url,label)   label: 0 = legitimate, 1 = malicious

This is a SYNTHETIC dataset so the project runs with no internet and no download.
It mixes many phishing/malware URL patterns with many legitimate patterns,
including tricky look-alike cases, so the model has something real to learn.

To use REAL data instead (PhishTank, Kaggle, ...), see README.md and run:
    python main.py train --data path/to/your_file.csv

Usage:
    python data/generate_dataset.py                 # 6000 + 6000 URLs
    python data/generate_dataset.py --per-class 3000
"""

import argparse
import csv
import random
import string
from pathlib import Path

OUT_FILE = Path(__file__).resolve().parent / "urls.csv"

LEGIT_DOMAINS = [
    "wikipedia.org", "github.com", "stackoverflow.com", "python.org",
    "mozilla.org", "bbc.co.uk", "nytimes.com", "reddit.com", "medium.com",
    "youtube.com", "amazon.com", "amazon.in", "flipkart.com", "microsoft.com",
    "apple.com", "google.com", "linkedin.com", "netflix.com", "paypal.com",
    "dropbox.com", "adobe.com", "cloudflare.com", "nasa.gov", "harvard.edu",
    "mit.edu", "wordpress.org", "imdb.com", "espn.com", "booking.com",
    "ebay.com", "walmart.com", "target.com", "bankofamerica.com", "chase.com",
    "hdfcbank.com", "sbi.co.in", "icicibank.com", "zoom.us", "slack.com",
    "spotify.com", "coursera.org", "udemy.com", "khanacademy.org",
    "w3schools.com", "geeksforgeeks.org", "tutorialspoint.com", "quora.com",
    "yahoo.com", "bing.com", "duckduckgo.com", "office.com", "live.com",
    "outlook.com", "whatsapp.com", "instagram.com", "facebook.com",
    "telegram.org", "kaggle.com", "arxiv.org", "nature.com", "who.int",
    "un.org", "europa.eu", "india.gov.in", "irctc.co.in", "swiggy.com",
    "zomato.com", "paytm.com", "wellsfargo.com", "coinbase.com", "steampowered.com",
]

WORDS = [
    "green", "river", "blue", "smart", "tech", "global", "prime", "fresh",
    "urban", "daily", "bright", "swift", "north", "south", "alpha", "delta",
    "cloud", "data", "home", "book", "food", "travel", "health", "fit",
    "music", "photo", "design", "studio", "market", "shop", "store", "lab",
    "works", "group", "media", "news", "sport", "learn", "code", "web",
    "soft", "net", "hub", "zone", "point", "world", "life", "star", "sun",
    "moon", "wave", "stone", "wood", "gold", "silver", "iron", "fox",
    "lion", "eagle", "tiger", "garden", "coffee", "bakery", "dental", "yoga",
]

PATH_WORDS = [
    "about", "contact", "products", "blog", "docs", "help", "pricing",
    "careers", "news", "articles", "category", "search", "faq", "privacy",
    "terms", "download", "events", "gallery", "team", "services", "shop",
    "reviews", "tutorials", "courses", "forum", "archive", "press", "stories",
]

LEGIT_LOGIN_WORDS = ["login", "signin", "account", "support", "billing", "secure", "settings"]

BRANDS = [
    "paypal", "google", "microsoft", "apple", "amazon", "facebook", "netflix",
    "instagram", "whatsapp", "linkedin", "dropbox", "adobe", "sbi", "hdfc",
    "icici", "chase", "wellsfargo", "bankofamerica", "ebay", "outlook",
    "office365", "yahoo", "steam", "coinbase", "binance", "metamask",
]

KEYWORDS = [
    "login", "signin", "verify", "secure", "account", "update", "confirm",
    "banking", "password", "wallet", "support", "billing", "invoice",
    "suspend", "unlock", "validate", "authenticate", "recover",
]

BAD_TLDS = [
    ".xyz", ".top", ".tk", ".ml", ".ga", ".cf", ".gq", ".click", ".link",
    ".work", ".support", ".buzz", ".icu", ".rest", ".monster", ".online",
    ".site", ".live",
]
OK_TLDS = [".com", ".com", ".com", ".net", ".org", ".info", ".co", ".in", ".io"]
LEGIT_TLDS = [".com"] * 6 + [".org", ".net", ".in", ".co.uk", ".io", ".edu", ".co", ".info"]

SHORTENERS = ["bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "cutt.ly", "rb.gy", "shorturl.at"]
FREE_HOSTS = [
    "000webhostapp.com", "weebly.com", "wixsite.com", "blogspot.com",
    "firebaseapp.com", "web.app", "netlify.app", "github.io", "herokuapp.com",
    "glitch.me", "pages.dev",
]
BAD_EXT = ["exe", "zip", "scr", "apk", "rar", "msi", "jar", "bat"]

R = random.Random(42)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def rs(n, chars=string.ascii_lowercase + string.digits):
    return "".join(R.choice(chars) for _ in range(n))


def scheme(p_https):
    return "https" if R.random() < p_https else "http"


def rand_ip():
    return ".".join(str(R.randint(1, 254)) for _ in range(4))


def small_biz_domain():
    name = R.choice(WORDS) + (R.choice(["-", ""]) if R.random() < 0.15 else "") + R.choice(WORDS)
    return name + R.choice(LEGIT_TLDS)


def typo(brand):
    kind = R.choice(["digit", "swap", "double", "drop"])
    b = list(brand)
    if kind == "digit":
        table = {"o": "0", "l": "1", "i": "1", "a": "4", "e": "3", "s": "5"}
        idx = [i for i, c in enumerate(b) if c in table]
        if idx:
            i = R.choice(idx)
            b[i] = table[b[i]]
            return "".join(b)
    if kind == "swap" and len(b) > 3:
        i = R.randint(0, len(b) - 2)
        b[i], b[i + 1] = b[i + 1], b[i]
        return "".join(b)
    if kind == "double":
        i = R.randint(0, len(b) - 1)
        b.insert(i, b[i])
        return "".join(b)
    if len(b) > 3:
        del b[R.randint(1, len(b) - 1)]
    return "".join(b)


def legit_path(depth=None, allow_login=False):
    depth = R.randint(0, 4) if depth is None else depth
    parts = [R.choice(PATH_WORDS + WORDS) for _ in range(depth)]
    if allow_login:
        parts.insert(R.randint(0, len(parts)), R.choice(LEGIT_LOGIN_WORDS))
    if parts and R.random() < 0.25:
        parts[-1] = f"{parts[-1]}-{R.choice(WORDS)}-{R.choice(WORDS)}"
    if parts and R.random() < 0.2:
        parts.append(str(R.randint(1, 99999)))
    path = "/" + "/".join(parts)
    if parts and R.random() < 0.15:
        path += R.choice([".html", ".php", ".aspx"])
    return path


def phish_path():
    kind = R.random()
    kw = R.choice(KEYWORDS)
    if kind < 0.35:
        return f"/{kw}/{R.choice(['index', 'form', 'step1', 'auth'])}.php"
    if kind < 0.6:
        return f"/{R.choice(BRANDS)}/{kw}/{rs(R.randint(6, 12))}"
    if kind < 0.8:
        return f"/{kw}.html?session={rs(R.randint(12, 32))}&id={R.randint(1000, 999999)}"
    if kind < 0.9:
        return "/" + rs(R.randint(8, 20))
    return f"/wp-content/{rs(5)}/{kw}-{R.choice(KEYWORDS)}.php?email={rs(6)}%40mail.com"


def legit_query():
    r = R.random()
    if r < 0.5:
        return ""
    if r < 0.75:
        return f"?id={R.randint(1, 99999)}&ref={R.choice(WORDS)}"
    if r < 0.9:
        return f"?q={R.choice(WORDS)}+{R.choice(WORDS)}&page={R.randint(1, 20)}"
    return (
        f"?utm_source={R.choice(WORDS)}&utm_medium={R.choice(['email', 'cpc', 'social'])}"
        f"&utm_campaign={R.choice(WORDS)}-{R.randint(2019, 2026)}&ref={rs(10)}"
    )


# ---------------------------------------------------------------------------
# legitimate generators
# ---------------------------------------------------------------------------
def l_known():
    d = R.choice(LEGIT_DOMAINS)
    prefix = R.choice(["www.", "www.", "", "docs.", "blog.", "support.", "mail.", "help.", "store.", "en."])
    return f"{scheme(0.93)}://{prefix}{d}{legit_path()}{legit_query()}"


def l_small_business():
    host = small_biz_domain()
    pre = "www." if R.random() < 0.6 else ""
    return f"{scheme(0.8)}://{pre}{host}{legit_path()}{legit_query()}"


def l_login_page():
    d = R.choice(LEGIT_DOMAINS)
    pre = R.choice(["accounts.", "login.", "secure.", "my.", "www.", ""])
    path = legit_path(depth=R.randint(0, 2), allow_login=True)
    return f"https://{pre}{d}{path}{legit_query()}"


def l_tracking():
    d = R.choice(LEGIT_DOMAINS)
    return (
        f"https://www.{d}{legit_path()}?utm_source={R.choice(WORDS)}&utm_medium=email"
        f"&utm_campaign={R.choice(WORDS)}-sale&utm_content={rs(8)}&gclid={rs(R.randint(20, 30))}"
    )


def l_download():
    d = R.choice(["python.org", "mozilla.org", "microsoft.com", "adobe.com", "zoom.us", "dropbox.com"])
    ext = R.choice(["exe", "zip", "msi", "dmg", "exe"])
    return f"https://www.{d}/downloads/{R.choice(WORDS)}-{R.randint(1, 9)}.{R.randint(0, 9)}.{R.randint(0, 9)}-setup.{ext}"


def l_hosted():
    host = R.choice(["github.io", "netlify.app", "blogspot.com", "wixsite.com", "pages.dev", "herokuapp.com"])
    return f"https://{R.choice(WORDS)}{R.choice(WORDS)}.{host}{legit_path(depth=R.randint(0, 2))}"


def l_shortened():
    return f"https://{R.choice(SHORTENERS)}/{rs(R.randint(5, 8), string.ascii_letters + string.digits)}"


def l_ip_internal():
    ip = R.choice(["192.168.1.1", "192.168.0.10", "10.0.0.5", "172.16.0.4", "127.0.0.1"])
    port = R.choice(["", ":8080", ":3000", ":8000"])
    return f"http://{ip}{port}{R.choice(['/', '/admin', '/dashboard', '/index.html'])}"


def l_deep_wiki():
    d = R.choice(["wikipedia.org", "github.com", "stackoverflow.com", "arxiv.org", "nature.com"])
    topic = "_".join(R.choice(WORDS).capitalize() for _ in range(R.randint(1, 4)))
    return f"https://en.{d}/wiki/{topic}_({R.choice(WORDS)})" if d == "wikipedia.org" else f"https://www.{d}/{R.choice(WORDS)}/{topic.lower()}/{R.randint(100, 99999)}"


LEGIT_GENERATORS = [
    (l_known, 28), (l_small_business, 26), (l_login_page, 9), (l_tracking, 5),
    (l_download, 3), (l_hosted, 5), (l_shortened, 3), (l_ip_internal, 2),
    (l_deep_wiki, 4),
]


# ---------------------------------------------------------------------------
# malicious generators
# ---------------------------------------------------------------------------
def p_ip():
    port = R.choice(["", "", ":8080", ":8443", ":81"])
    return f"{scheme(0.3)}://{rand_ip()}{port}{phish_path()}"


def p_brand_subdomain():
    brand = R.choice(BRANDS)
    tld = R.choice(BAD_TLDS + OK_TLDS)
    host = f"{brand}.{R.choice(['com', 'net', 'org'])}.{R.choice(KEYWORDS)}-{R.choice(WORDS)}{tld}"
    return f"{scheme(0.6)}://{host}{phish_path()}"


def p_typosquat():
    brand = typo(R.choice(BRANDS))
    tld = R.choice(BAD_TLDS + OK_TLDS)
    pre = R.choice(["www.", "", "secure.", "login."])
    return f"{scheme(0.6)}://{pre}{brand}{tld}{phish_path() if R.random() < 0.7 else '/'}"


def p_hyphen_domain():
    brand, kw1, kw2 = R.choice(BRANDS), R.choice(KEYWORDS), R.choice(KEYWORDS)
    host = R.choice([f"{kw1}-{brand}", f"{brand}-{kw1}-{kw2}", f"{brand}-{kw1}", f"{kw1}-{kw2}-{brand}"])
    return f"{scheme(0.65)}://{host}{R.choice(BAD_TLDS + OK_TLDS)}{phish_path()}"


def p_at_trick():
    legit = R.choice(LEGIT_DOMAINS)
    bad = rand_ip() if R.random() < 0.4 else rs(R.randint(6, 12)) + R.choice(BAD_TLDS)
    return f"{scheme(0.5)}://www.{legit}@{bad}/{R.choice(KEYWORDS)}"


def p_shortener():
    return f"{scheme(0.7)}://{R.choice(SHORTENERS)}/{rs(R.randint(5, 8), string.ascii_letters + string.digits)}"


def p_long_subdomain():
    n = R.randint(3, 6)
    subs = ".".join(R.choice(KEYWORDS + BRANDS + WORDS) for _ in range(n))
    return f"{scheme(0.6)}://{subs}.{rs(R.randint(5, 10))}{R.choice(BAD_TLDS + OK_TLDS)}{phish_path()}"


def p_free_hosting():
    host = f"{R.choice(BRANDS)}-{R.choice(KEYWORDS)}-{rs(R.randint(2, 5))}.{R.choice(FREE_HOSTS)}"
    return f"{scheme(0.8)}://{host}{phish_path()}"


def p_malware_download():
    r = R.random()
    if r < 0.25:
        host = rand_ip()
    elif r < 0.55:
        host = rs(R.randint(6, 12)) + R.choice(BAD_TLDS + [".ru", ".cn", ".biz"])
    else:  # word based, e.g. free-crack-download.ru
        bait = ["free", "crack", "download", "keygen", "full", "pro", "install", "driver", "movie", "game", "update", "patch"]
        host = "-".join(R.choice(bait) for _ in range(R.randint(2, 3))) + R.choice(BAD_TLDS + [".ru", ".cn", ".biz", ".com", ".net"])
    return f"http://{host}/{R.choice(['files', 'download', 'dl', 'uploads', 'update'])}/{R.choice(['setup', 'invoice', 'installer', 'document', 'crack'])}{R.randint(1, 99)}.{R.choice(BAD_EXT)}"


def p_punycode():
    return f"https://xn--{rs(R.randint(4, 7), string.ascii_lowercase)}-{rs(3, string.ascii_lowercase + string.digits)}{R.choice(['.com', '.net'] + BAD_TLDS)}/{R.choice(KEYWORDS)}"


def p_random_domain():
    host = rs(R.randint(8, 16)) + R.choice(BAD_TLDS)
    return f"{scheme(0.5)}://{host}/{rs(R.randint(3, 8))}.php?{rs(3)}={rs(R.randint(8, 20))}"


def p_clean_looking():
    host = small_biz_domain()
    path = R.choice(["/index.php", "/secure", "/verify", "/", "/login.php", f"/{rs(6)}"])
    return f"{scheme(0.7)}://{host}{path}"


def p_encoded_redirect():
    target = f"http%3A%2F%2F{rs(R.randint(6, 10))}{R.choice(BAD_TLDS)}%2F{R.choice(KEYWORDS)}"
    return f"{scheme(0.6)}://{rs(R.randint(6, 10))}{R.choice(OK_TLDS + BAD_TLDS)}/redirect.php?url={target}"


def p_compromised_site():
    host = small_biz_domain()
    path = f"/wp-includes/{rs(4)}/{R.choice(BRANDS)}/{R.choice(KEYWORDS)}/index.php"
    return f"{scheme(0.7)}://www.{host}{path}"


PHISH_GENERATORS = [
    (p_ip, 9), (p_brand_subdomain, 11), (p_typosquat, 11), (p_hyphen_domain, 11),
    (p_at_trick, 4), (p_shortener, 5), (p_long_subdomain, 8), (p_free_hosting, 9),
    (p_malware_download, 7), (p_punycode, 3), (p_random_domain, 9),
    (p_clean_looking, 6), (p_encoded_redirect, 3), (p_compromised_site, 6),
]


def weighted_choice(pairs):
    funcs, weights = zip(*pairs)
    return R.choices(funcs, weights=weights, k=1)[0]


def make_urls(pairs, n, seen):
    out, attempts = [], 0
    while len(out) < n and attempts < n * 30:
        attempts += 1
        url = weighted_choice(pairs)()
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=6000, help="URLs per class")
    ap.add_argument("--out", type=Path, default=OUT_FILE)
    args = ap.parse_args()

    seen = set()
    legit = make_urls(LEGIT_GENERATORS, args.per_class, seen)
    phish = make_urls(PHISH_GENERATORS, args.per_class, seen)
    rows = [(u, 0) for u in legit] + [(u, 1) for u in phish]
    R.shuffle(rows)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url", "label"])
        w.writerows(rows)
    print(f"Saved {len(rows)} URLs ({len(legit)} legitimate, {len(phish)} malicious) -> {args.out}")


if __name__ == "__main__":
    main()
