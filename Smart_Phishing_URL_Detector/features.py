import re
from urllib.parse import urlsplit


FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "num_dots",
    "num_hyphens",
    "num_slashes",
    "num_digits",
    "num_special_chars",
    "has_at_symbol",
    "has_ip_address",
    "is_https",
    "suspicious_word_count",
]

SUSPICIOUS_WORDS = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "bank",
    "free",
    "signin",
    "password",
    "confirm",
    "paypal",
    "bonus",
)


def _safe_url(value):
    if value is None:
        return ""
    url = str(value).strip()
    if not url:
        return ""
    lower = url.lower()
    if not lower.startswith(("http://", "https://")):
        url = "http://" + url
    return url


def extract_url_features(url):
    original = "" if url is None else str(url).strip()
    prepared = _safe_url(original)
    lower = original.lower()
    lower_prepared = prepared.lower()

    hostname = ""
    is_https = 0
    try:
        parts = urlsplit(prepared)
        hostname = parts.hostname or ""
        is_https = int(parts.scheme.lower() == "https")
    except (TypeError, ValueError, UnicodeError):
        hostname = ""
        is_https = int(lower_prepared.startswith("https://"))

    has_at = int("@" in original)
    ip_match = re.search(
        r"(?<![0-9])(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
        r"(?:\.(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])){3}(?![0-9])",
        hostname,
    )
    has_ip = int(ip_match is not None)

    # Count punctuation and URL characters other than dots, hyphens, and slashes.
    num_special_chars = sum(
        1
        for char in original
        if not char.isalnum() and char not in {".", "-", "/", "_"}
    )
    suspicious_word_count = sum(
        1 for word in SUSPICIOUS_WORDS if word in lower
    )

    values = [
        len(original),
        len(hostname),
        original.count("."),
        original.count("-"),
        original.count("/"),
        sum(1 for char in original if char.isdigit()),
        num_special_chars,
        has_at,
        has_ip,
        is_https,
        suspicious_word_count,
    ]
    return {name: int(value) for name, value in zip(FEATURE_NAMES, values)}


def feature_vector(url):
    features = extract_url_features(url)
    if any(not isinstance(features[name], (int, float)) for name in FEATURE_NAMES):
        raise TypeError("All extracted URL features must be numerical")
    return [int(features[name]) for name in FEATURE_NAMES]
