"""Lexical URL features and input validation.

Canonicalisation (important): features are counted on the URL *without* its
scheme. The training dataset stores URLs largely without a scheme
(``example.com/login``), while users of the app type full URLs
(``https://example.com/login``). Counting the raw string would make the same
URL produce different features in training and in serving (extra length, two
extra slashes, a ``:`` special character), which shifted predictions badly
enough that benign URLs were classified as phishing. Stripping the scheme
before counting -- and recording it only in ``is_https`` -- makes training
and serving see identical feature vectors for the same URL.
"""

import ipaddress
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

_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*)://")
_SCHEME_LIKE_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):(.*)$", re.DOTALL)
_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
_MAX_URL_LENGTH = 2048


def canonicalise_url(value):
    """Return ``(canonical_url, is_https)`` with any scheme stripped.

    ``https://www.example.org/`` and ``www.example.org/`` canonicalise to the
    same string; only ``is_https`` differs. ``www.`` is intentionally kept:
    it appears in the training data, so removing it would create a new
    train/serve mismatch.
    """
    if value is None:
        return "", 0
    url = str(value).strip()
    if not url:
        return "", 0
    is_https = 0
    match = _SCHEME_RE.match(url)
    if match:
        is_https = int(match.group(1).lower() == "https")
        url = url[match.end():]
    elif url.startswith("//"):
        # Protocol-relative URL, e.g. //example.com/login
        url = url[2:]
    return url, is_https


def _safe_url(value):
    """Return a parseable URL with a scheme, for hostname extraction only."""
    canonical, _ = canonicalise_url(value)
    if not canonical:
        return ""
    return "http://" + canonical


def validate_url(value):
    """Validate user input before prediction.

    Returns ``(True, "")`` for an acceptable URL (bare domain, IP host, or
    http/https URL) and ``(False, message)`` with a user-facing explanation
    otherwise. Empty input, embedded whitespace, malformed URLs, and
    non-http/https schemes (``javascript:``, ``data:``, ``ftp:`` ...) are
    rejected instead of receiving a confident prediction.
    """
    if value is None or not str(value).strip():
        return False, "Please enter a URL or select a sample URL."
    url = str(value).strip()
    if len(url) > _MAX_URL_LENGTH:
        return False, "That URL is too long to scan (over 2048 characters)."
    if any(char.isspace() for char in url):
        return False, "URLs cannot contain spaces. Check the address and try again."
    if any(ord(char) < 32 or ord(char) == 127 for char in url) or "\\" in url:
        return False, "That does not look like a valid URL."

    match = _SCHEME_RE.match(url)
    if match:
        if match.group(1).lower() not in ("http", "https"):
            return False, (
                f"Only http:// and https:// URLs can be scanned "
                f"(got '{match.group(1).lower()}://')."
            )
    else:
        scheme_like = _SCHEME_LIKE_RE.match(url)
        if scheme_like:
            prefix, rest = scheme_like.group(1), scheme_like.group(2)
            # host:port (example.com:8080, localhost:8501, 127.0.0.1:8000)
            # is a bare host, not a scheme. Anything else with a colon
            # before any '/' is a scheme we do not accept.
            is_host_port = (
                ("." in prefix or prefix.lower() == "localhost")
                and re.match(r"^\d+(?:[/?#].*)?$", rest)
            )
            if not is_host_port:
                return False, (
                    f"Only http:// and https:// URLs can be scanned "
                    f"(got '{prefix.lower()}:')."
                )

    try:
        parts = urlsplit(_safe_url(url))
        hostname = parts.hostname
        _ = parts.port  # raises ValueError for an out-of-range/invalid port
    except (TypeError, ValueError, UnicodeError):
        return False, "That URL is malformed and could not be parsed."

    if not hostname:
        return False, "That URL has no host name. Enter a full address such as https://example.com/login."

    hostname = hostname.rstrip(".").lower()
    try:
        ipaddress.ip_address(hostname)
        return True, ""
    except ValueError:
        pass

    if hostname == "localhost":
        return True, ""
    if "." not in hostname:
        return False, "Enter a full domain name such as example.com, not a single word."
    labels = hostname.split(".")
    for label in labels:
        if not label:
            return False, "That host name is malformed (empty label between dots)."
        try:
            ascii_label = label.encode("idna").decode("ascii")
        except (UnicodeError, ValueError):
            return False, "That host name contains characters that are not valid in a domain."
        if not _HOST_LABEL_RE.match(ascii_label):
            return False, "That host name contains characters that are not valid in a domain."
    if len(labels[-1]) < 2 or labels[-1].isdigit():
        return False, "That host name does not end in a valid top-level domain."
    return True, ""


def extract_url_features(url):
    canonical, is_https = canonicalise_url(url)
    lower = canonical.lower()

    hostname = ""
    if canonical:
        try:
            hostname = urlsplit("http://" + canonical).hostname or ""
        except (TypeError, ValueError, UnicodeError):
            hostname = ""

    has_at = int("@" in canonical)
    ip_match = re.search(
        r"(?<![0-9])(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])"
        r"(?:\.(?:25[0-5]|2[0-4][0-9]|1[0-9]{2}|[1-9]?[0-9])){3}(?![0-9])",
        hostname,
    )
    has_ip = int(ip_match is not None)

    # Count punctuation and URL characters other than dots, hyphens, and slashes.
    num_special_chars = sum(
        1
        for char in canonical
        if not char.isalnum() and char not in {".", "-", "/", "_"}
    )
    suspicious_word_count = sum(
        1 for word in SUSPICIOUS_WORDS if word in lower
    )

    values = [
        len(canonical),
        len(hostname),
        canonical.count("."),
        canonical.count("-"),
        canonical.count("/"),
        sum(1 for char in canonical if char.isdigit()),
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
