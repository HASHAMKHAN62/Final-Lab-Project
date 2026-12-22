"""Deployment configuration and model-artifact download for PHISHGUARD AI.

Model artifacts (``*.joblib``) are gitignored, so a public deployment
(Streamlit Community Cloud) starts without them. When -- and only when --
a base URL is configured, missing artifacts are downloaded from
``<base URL>/<filename>`` on startup (e.g. GitHub Release assets uploaded
by the project owner). Nothing is hardcoded: no URL, no key, no checksum
lives in this module.

Configuration (environment variable wins over the ``[DEPLOYMENT]``
Streamlit secrets section; either may be used):

- ``PHISHGUARD_PUBLIC_DEPLOYMENT`` / ``[DEPLOYMENT] PUBLIC`` -- truthy
  enables public mode (per-session scan history in the app).
- ``MODEL_ARTIFACT_BASE_URL`` / ``[DEPLOYMENT] MODEL_ARTIFACT_BASE_URL``
  -- base URL the artifact filenames are appended to.
- Optional SHA-256 per artifact, verified before the file is put in
  place: ``MODEL_SHA256_IMPROVED_PIPELINE``,
  ``MODEL_SHA256_RANDOM_FOREST`` and
  ``MODEL_SHA256_LOGISTIC_REGRESSION`` (same names as keys under
  ``[DEPLOYMENT]`` in secrets).

Downloads are atomic: bytes stream to ``<filename>.part`` in the models
directory, the optional checksum is verified, and only then is the file
renamed into place. Any failure deletes the partial file and is reported
to the caller as a plain problem string -- a failed or corrupt download
is never presented as a working model.
"""

import hashlib
import os
import re
from pathlib import Path
from urllib.parse import quote

import requests

# (connect, read) timeouts in seconds. The read timeout applies between
# chunks, so a slow-but-progressing large download is not cut off.
DOWNLOAD_TIMEOUT = (10, 60)
_CHUNK_SIZE = 1024 * 256

# Artifact filename -> environment/secret name holding its SHA-256.
CHECKSUM_SETTING_NAMES = {
    "improved_pipeline.joblib": "MODEL_SHA256_IMPROVED_PIPELINE",
    "random_forest.joblib": "MODEL_SHA256_RANDOM_FOREST",
    "logistic_regression.joblib": "MODEL_SHA256_LOGISTIC_REGRESSION",
}

# Public deployment memory budget: the Improved primary model already
# contains its own Random Forest (for host-only URLs), so also loading
# the separate Random Forest comparison artifact (~174 MB on disk,
# ~2.5 GB RSS unpickled alongside the primary) duplicates a whole
# forest and OOM-killed the free-tier public app on startup
# (2026-12-22). In public mode the comparison forest is therefore not
# downloaded or loaded; the Improved primary + Logistic Regression
# baseline run, and the scanner labels the difference honestly. Local
# runs load all three models unchanged.
PUBLIC_SKIPPED_FILENAMES = frozenset({"random_forest.joblib"})


def artifacts_for_mode(filenames, public):
    """Artifact filenames to download/load for this deployment mode."""
    if not public:
        return list(filenames)
    return [name for name in filenames
            if name not in PUBLIC_SKIPPED_FILENAMES]


_TRUTHY = {"1", "true", "yes", "on"}
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _truthy(value):
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in _TRUTHY


def _setting(name, env, secrets):
    """Environment value if set, else the [DEPLOYMENT] secret, else None."""
    env = env or {}
    value = env.get(name)
    if value is not None and str(value).strip():
        return str(value).strip()
    secrets = secrets or {}
    value = secrets.get(name)
    if value is not None and str(value).strip():
        return str(value).strip()
    return None


def is_public_deployment(env=None, secrets=None):
    """True when public mode is enabled via env var or [DEPLOYMENT] secret.

    ``env`` defaults to ``os.environ``; ``secrets`` is the plain dict of
    the ``[DEPLOYMENT]`` secrets section (the app extracts it from
    ``st.secrets`` so this module stays Streamlit-free and testable).
    Either source being truthy enables public mode.
    """
    env = os.environ if env is None else env
    secrets = secrets or {}
    return (_truthy(env.get("PHISHGUARD_PUBLIC_DEPLOYMENT"))
            or _truthy(secrets.get("PUBLIC")))


def artifact_base_url(env=None, secrets=None):
    """Configured artifact base URL (no trailing slash), or None."""
    env = os.environ if env is None else env
    value = _setting("MODEL_ARTIFACT_BASE_URL", env, secrets)
    return value.rstrip("/") if value else None


def artifact_checksums(env=None, secrets=None):
    """{filename: sha256 hex} for artifacts with a configured checksum."""
    env = os.environ if env is None else env
    checksums = {}
    for filename, setting_name in CHECKSUM_SETTING_NAMES.items():
        value = _setting(setting_name, env, secrets)
        if value:
            checksums[filename] = value.lower()
    return checksums


def _sha256_of(path):
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK_SIZE), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


class ArtifactDownloadError(Exception):
    """Raised when an artifact download or verification fails."""


def download_artifact(path, base_url, expected_sha256=None,
                      http_get=None, timeout=DOWNLOAD_TIMEOUT):
    """Download one artifact file atomically; raise on any failure.

    ``path`` is the destination; the URL is ``<base_url>/<filename>``.
    Bytes land in ``<filename>.part`` first and are renamed into place
    only after a complete download (and checksum match, when configured).
    The partial file is removed on failure, so a half-downloaded or
    corrupt artifact is never left where the loader would pick it up.
    """
    path = Path(path)
    if expected_sha256 is not None:
        expected_sha256 = str(expected_sha256).strip().lower()
        if not _SHA256_RE.match(expected_sha256):
            raise ArtifactDownloadError(
                f"Configured SHA-256 for {path.name} is not a 64-character "
                "hex digest; fix the deployment configuration.")
    url = f"{str(base_url).rstrip('/')}/{quote(path.name)}"
    http_get = http_get or requests.get
    part_path = path.with_name(path.name + ".part")
    digest = hashlib.sha256()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        response = http_get(url, timeout=timeout, stream=True)
        status = getattr(response, "status_code", None)
        if status is not None and int(status) >= 400:
            raise ArtifactDownloadError(
                f"Downloading {path.name} failed with HTTP {status}.")
        raise_for_status = getattr(response, "raise_for_status", None)
        if callable(raise_for_status):
            raise_for_status()
        with open(part_path, "wb") as handle:
            iter_content = getattr(response, "iter_content", None)
            if callable(iter_content):
                chunks = iter_content(chunk_size=_CHUNK_SIZE)
            else:
                chunks = [response.content]
            for chunk in chunks:
                if not chunk:
                    continue
                handle.write(chunk)
                digest.update(chunk)
        if expected_sha256 and digest.hexdigest() != expected_sha256:
            raise ArtifactDownloadError(
                f"SHA-256 mismatch for {path.name}: the downloaded file "
                "does not match the configured checksum and was discarded.")
        os.replace(part_path, path)
    except ArtifactDownloadError:
        part_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        part_path.unlink(missing_ok=True)
        raise ArtifactDownloadError(
            f"Downloading {path.name} failed ({exc}).") from exc
    return path


def ensure_model_artifacts(models_dir, filenames, base_url=None,
                           checksums=None, http_get=None,
                           timeout=DOWNLOAD_TIMEOUT):
    """Download any missing artifacts; return {filename: problem}.

    Existing files are left untouched. With no base URL configured this
    makes no network call and returns no problems -- the caller reports
    the missing files itself (the normal local/fresh-clone state). A
    configured download that fails yields one clear problem per file.
    """
    problems = {}
    if not base_url:
        return problems
    checksums = checksums or {}
    models_dir = Path(models_dir)
    for filename in filenames:
        path = models_dir / filename
        if path.exists():
            # A stale artifact committed to the repo (e.g. the old
            # 11-feature logistic_regression.joblib) would otherwise
            # shadow the configured release artifact forever and be
            # rejected at load time. When a checksum is configured
            # and the existing file does not match it, replace it.
            expected = checksums.get(filename)
            if not expected or _sha256_of(path) == expected.lower():
                continue
        try:
            download_artifact(path, base_url,
                              expected_sha256=checksums.get(filename),
                              http_get=http_get, timeout=timeout)
        except ArtifactDownloadError as exc:
            problems[filename] = (
                f"{exc} The model is unavailable until the artifact can "
                "be downloaded; check MODEL_ARTIFACT_BASE_URL and the "
                "uploaded release assets.")
    return problems
