"""Lexical URL features and input validation.

Canonicalisation (important): features are counted on the URL *without* its
scheme, and a host-only URL gains the homepage path ``/`` that browsers
imply (``example.com`` -> ``example.com/``). The training dataset stores
URLs largely without a scheme (``example.com/login``), while users type
full URLs (``https://example.com/login``); counting the raw string would
make the same URL produce different features in training and serving.

The scheme itself is deliberately *not* a feature. An earlier ``is_https``
feature was a poison feature: in the training data only 0.46% of benign
URLs use https versus 20.8% of malware and 7.4% of phishing URLs, so the
model learned "https = suspicious" and classified google.com, github.com
and wikipedia.org as phishing at ~98% (verified live 2026-12-13). Removing
it makes ``https://``, ``http://`` and bare forms of a URL produce identical
feature vectors. Hostname-quality features (entropy, vowel ratio, label
structure, ...) were added at the same time so short homepage URLs can be
distinguished from phishing bare domains by hostname shape rather than by
path presence alone.
"""

import ipaddress
import math
import re
from collections import Counter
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
    "suspicious_word_count",
    "subdomain_count",
    "digit_ratio",
    "hostname_entropy",
    "tld_length",
    "hostname_vowel_ratio",
    "max_label_length",
    "hostname_has_digit",
    "hostname_has_hyphen",
    "hostname_label_count",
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

    ``https://www.example.org``, ``http://www.example.org/`` and
    ``www.example.org`` all canonicalise to ``www.example.org/``: the scheme
    is dropped (it is not a model feature; see module docstring) and a
    host-only URL gains the implied homepage path ``/``. ``is_https`` is
    still returned for callers that want it, but feature extraction ignores
    it. ``www.`` is intentionally kept: it appears in the training data, so
    removing it would create a new train/serve mismatch.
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
    # Homepage normalisation: a host-only URL has the implied path "/".
    # Without this, short benign homepages (google.com) sit in the same
    # feature region as phishing bare domains, which dominate the
    # host-only rows of the training data (21,775 phishing vs 284 benign).
    try:
        parts = urlsplit("http://" + url)
        if parts.hostname and not parts.path:
            cut = len(url)
            for marker in ("?", "#"):
                pos = url.find(marker)
                if pos != -1:
                    cut = min(cut, pos)
            url = url[:cut] + "/" + url[cut:]
    except (TypeError, ValueError, UnicodeError):
        pass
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
    canonical, _is_https = canonicalise_url(url)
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
    num_digits = sum(1 for char in canonical if char.isdigit())

    labels = hostname.split(".") if hostname else []
    if hostname:
        counts = Counter(hostname)
        hostname_entropy = -sum(
            (count / len(hostname)) * math.log2(count / len(hostname))
            for count in counts.values()
        )
        vowel_ratio = (
            sum(1 for char in hostname if char in "aeiou") / len(hostname)
        )
    else:
        hostname_entropy = 0.0
        vowel_ratio = 0.0

    values = [
        len(canonical),
        len(hostname),
        canonical.count("."),
        canonical.count("-"),
        canonical.count("/"),
        num_digits,
        num_special_chars,
        has_at,
        has_ip,
        suspicious_word_count,
        max(0, len(labels) - 2),
        num_digits / len(canonical) if canonical else 0.0,
        hostname_entropy,
        len(labels[-1]) if labels else 0,
        vowel_ratio,
        max((len(label) for label in labels), default=0),
        int(any(char.isdigit() for char in hostname)),
        int("-" in hostname),
        len(labels),
    ]
    return {name: value for name, value in zip(FEATURE_NAMES, values)}


def feature_vector(url):
    features = extract_url_features(url)
    if any(not isinstance(features[name], (int, float)) for name in FEATURE_NAMES):
        raise TypeError("All extracted URL features must be numerical")
    return [float(features[name]) for name in FEATURE_NAMES]
