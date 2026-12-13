"""VirusTotal threat-intelligence lookups for the Smart Phishing URL Detector.

This module is deliberately independent of Streamlit: the app reads the API
key from Streamlit secrets (or the environment) and passes it in, so the
lookup logic can be unit-tested with a fake HTTP layer and no real key.

Security rules enforced here:

- The API key is only ever sent in the ``x-apikey`` request header. It is
  never logged, printed, included in error messages, or stored in results.
- Only *lookups* of existing VirusTotal URL reports are performed
  (``GET /api/v3/urls/{url_id}``). URLs are never submitted for scanning and
  the submitted URL itself is never visited or downloaded.
- A missing report (HTTP 404) is reported as ``unknown`` -- never as safe.
  API failures are reported as ``api_unavailable`` -- never as benign.
"""

import base64
import os
import time
from dataclasses import dataclass, field

import requests

from features import validate_url

VT_API_BASE = "https://www.virustotal.com/api/v3"
ENV_VAR_NAME = "VIRUSTOTAL_API_KEY"
DEFAULT_TIMEOUT_SECONDS = 10
CACHE_TTL_SECONDS = 3600  # 1 hour; the free tier is rate-limited, so reuse reports.

# Status values returned in VirusTotalResult.status.
STATUS_THREAT_DETECTED = "threat_detected"
STATUS_SUSPICIOUS = "suspicious"
STATUS_NO_KNOWN_THREAT = "no_known_threat"
STATUS_UNKNOWN = "unknown"
STATUS_API_UNAVAILABLE = "api_unavailable"
STATUS_NOT_CONFIGURED = "not_configured"
STATUS_INVALID_URL = "invalid_url"


@dataclass
class VirusTotalResult:
    """Structured outcome of one VirusTotal lookup (never contains the key)."""

    status: str
    message: str
    url: str = ""
    malicious: int = 0
    suspicious: int = 0
    harmless: int = 0
    undetected: int = 0
    total_vendors: int = 0
    last_analysis_date: int = None
    reputation: int = None
    times_submitted: int = None
    http_status: int = None
    from_cache: bool = False
    stats: dict = field(default_factory=dict)


# url_id -> (monotonic timestamp, VirusTotalResult). Only successful lookups
# are cached; errors and auth failures are never cached so a fixed key or a
# recovered quota takes effect immediately.
_cache = {}


def clear_cache():
    """Drop all cached lookups (mainly for tests)."""
    _cache.clear()


def resolve_api_key(api_key=None):
    """Return the explicit key, else the VIRUSTOTAL_API_KEY env var, else None."""
    if api_key and str(api_key).strip():
        return str(api_key).strip()
    env_key = os.environ.get(ENV_VAR_NAME, "")
    if env_key and env_key.strip():
        return env_key.strip()
    return None


def normalise_url_for_lookup(url):
    """Return the URL to look up, prepending https:// to bare domains."""
    text = str(url).strip()
    if "://" not in text:
        text = "https://" + text.lstrip("/")
    return text


def url_identifier(url):
    """VirusTotal URL id: URL-safe Base64 of the URL, without padding."""
    encoded = base64.urlsafe_b64encode(str(url).encode("utf-8")).decode("ascii")
    return encoded.rstrip("=")


def _result_from_stats(url, stats, attributes, http_status):
    def count(name):
        value = stats.get(name, 0)
        return int(value) if isinstance(value, (int, float)) else 0

    malicious = count("malicious")
    suspicious = count("suspicious")
    harmless = count("harmless")
    undetected = count("undetected")
    total = sum(
        int(v) for v in stats.values() if isinstance(v, (int, float))
    )

    if malicious > 0:
        status = STATUS_THREAT_DETECTED
        message = (
            f"VirusTotal: {malicious} security vendor(s) flag this URL as malicious."
        )
    elif suspicious > 0:
        status = STATUS_SUSPICIOUS
        message = (
            f"VirusTotal: {suspicious} security vendor(s) flag this URL as suspicious."
        )
    else:
        status = STATUS_NO_KNOWN_THREAT
        message = (
            "VirusTotal has a report for this URL and no vendor flags it as "
            "malicious or suspicious. That is not a guarantee of safety."
        )

    def optional_int(name):
        value = attributes.get(name)
        return int(value) if isinstance(value, (int, float)) else None

    return VirusTotalResult(
        status=status,
        message=message,
        url=url,
        malicious=malicious,
        suspicious=suspicious,
        harmless=harmless,
        undetected=undetected,
        total_vendors=total,
        last_analysis_date=optional_int("last_analysis_date"),
        reputation=optional_int("reputation"),
        times_submitted=optional_int("times_submitted"),
        http_status=http_status,
        stats=dict(stats),
    )


def lookup_url(url, api_key=None, http_get=None, timeout=DEFAULT_TIMEOUT_SECONDS,
               use_cache=True):
    """Look up an existing VirusTotal report for ``url``.

    ``http_get`` is injectable for tests: a callable with the signature of
    ``requests.get`` returning an object with ``status_code`` and ``json()``.
    This function never raises for API/network problems and never submits
    the URL for a new scan.
    """
    is_valid, error_message = validate_url(url)
    if not is_valid:
        return VirusTotalResult(
            status=STATUS_INVALID_URL,
            message=error_message or "That URL is not valid.",
            url=str(url or ""),
        )

    lookup = normalise_url_for_lookup(url)
    key = resolve_api_key(api_key)
    if not key:
        return VirusTotalResult(
            status=STATUS_NOT_CONFIGURED,
            message=(
                "VirusTotal is not configured, so no external check was made. "
                "Add your key to .streamlit/secrets.toml or set the "
                "VIRUSTOTAL_API_KEY environment variable. The local ML result "
                "below is unaffected."
            ),
            url=lookup,
        )

    url_id = url_identifier(lookup)
    if use_cache:
        cached = _cache.get(url_id)
        if cached is not None:
            cached_at, cached_result = cached
            if time.monotonic() - cached_at < CACHE_TTL_SECONDS:
                # Return a copy flagged as cached; do not mutate the entry.
                return VirusTotalResult(
                    **{**cached_result.__dict__, "from_cache": True}
                )
            del _cache[url_id]

    getter = http_get if http_get is not None else requests.get
    try:
        response = getter(
            f"{VT_API_BASE}/urls/{url_id}",
            headers={"x-apikey": key, "Accept": "application/json"},
            timeout=timeout,
        )
    except requests.Timeout:
        return VirusTotalResult(
            status=STATUS_API_UNAVAILABLE,
            message="VirusTotal did not respond in time, so no external verdict is available. Do not treat this URL as safe on that basis.",
            url=lookup,
        )
    except requests.ConnectionError:
        return VirusTotalResult(
            status=STATUS_API_UNAVAILABLE,
            message="Could not connect to VirusTotal, so no external verdict is available. Do not treat this URL as safe on that basis.",
            url=lookup,
        )
    except requests.RequestException:
        return VirusTotalResult(
            status=STATUS_API_UNAVAILABLE,
            message="The VirusTotal request failed, so no external verdict is available. Do not treat this URL as safe on that basis.",
            url=lookup,
        )

    http_status = getattr(response, "status_code", None)

    if http_status == 404:
        return VirusTotalResult(
            status=STATUS_UNKNOWN,
            message=(
                "VirusTotal has no report for this URL. Unknown does not mean "
                "safe: the URL may simply never have been analysed."
            ),
            url=lookup,
            http_status=404,
        )
    if http_status in (401, 403):
        return VirusTotalResult(
            status=STATUS_API_UNAVAILABLE,
            message=(
                f"VirusTotal rejected the request (HTTP {http_status}): the API "
                "key is missing, invalid, or lacks permission. Check the key in "
                ".streamlit/secrets.toml or the VIRUSTOTAL_API_KEY environment "
                "variable. No external verdict is available."
            ),
            url=lookup,
            http_status=http_status,
        )
    if http_status == 429:
        return VirusTotalResult(
            status=STATUS_API_UNAVAILABLE,
            message=(
                "VirusTotal rate limit or quota reached (HTTP 429). Wait before "
                "scanning more URLs. No external verdict is available, and the "
                "URL must not be treated as benign because of this."
            ),
            url=lookup,
            http_status=429,
        )
    if http_status is None or http_status >= 500 or http_status != 200:
        return VirusTotalResult(
            status=STATUS_API_UNAVAILABLE,
            message=(
                f"VirusTotal returned an unexpected response (HTTP {http_status}). "
                "No external verdict is available."
            ),
            url=lookup,
            http_status=http_status,
        )

    try:
        payload = response.json()
    except (ValueError, TypeError):
        return VirusTotalResult(
            status=STATUS_API_UNAVAILABLE,
            message="VirusTotal returned a response that could not be parsed. No external verdict is available.",
            url=lookup,
            http_status=http_status,
        )

    try:
        attributes = payload["data"]["attributes"]
        stats = attributes["last_analysis_stats"]
        if not isinstance(attributes, dict) or not isinstance(stats, dict):
            raise TypeError("unexpected shape")
    except (KeyError, TypeError, AttributeError):
        return VirusTotalResult(
            status=STATUS_API_UNAVAILABLE,
            message="VirusTotal returned an unexpected response format. No external verdict is available.",
            url=lookup,
            http_status=http_status,
        )

    result = _result_from_stats(lookup, stats, attributes, http_status)
    if use_cache:
        _cache[url_id] = (time.monotonic(), result)
    return result
