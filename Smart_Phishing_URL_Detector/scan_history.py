"""Persistent scan-history storage for PHISHGUARD AI (Phase 4, full spec).

Storage is deliberately separate from the UI: this module owns the SQLite
database (Python standard-library ``sqlite3`` only -- no new dependency)
and exposes plain-dict records shaped like the ones ``ui.py`` renders.

Privacy / security rules enforced here:

- The database lives locally at ``data/scan_history.db`` next to this
  module and is created at runtime; it is gitignored and never committed.
- Records persist until the user deletes them (individual delete or
  confirmed clear-history in the UI). Nothing expires silently.
- The VirusTotal API key and raw VirusTotal responses are never stored;
  only the parsed status and vendor counts from the completed scan.
- Every query is parameterised. User input (search text, URLs, IDs) is
  always bound as data, never interpolated into SQL.
- Historical records are returned exactly as stored at scan time; this
  module never re-runs models or the VirusTotal API.

All failures raise :class:`ScanHistoryError` so the UI can show a polished
"storage unavailable" state instead of crashing.

Public-deployment scoping: every function accepts an optional
``session_id``. ``None`` (the local default) keeps the original
single-user behaviour exactly. A session id scopes reads, deletes,
clear and summary to that session's rows only, so visitors of a public
deployment never see or delete each other's history. Rows are not
deleted when a session ends; they stay in the (ephemeral) database
scoped to a session id that no other visitor can present.
"""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "scan_history.db"

CATEGORIES = ("benign", "defacement", "phishing", "malware")

# Threat-status filter labels (Phase 4 spec) mapped to the stored overall
# (hybrid) assessment. "Threat Detected" also matches a VirusTotal
# threat_detected status, so a conflict scan is never hidden by the filter.
THREAT_STATUS_OPTIONS = (
    "All",
    "Threat Detected",
    "Suspicious",
    "No Known Threat Found",
    "Inconclusive",
    "API Unavailable",
)
_THREAT_STATUS_TO_OVERALL = {
    "threat detected": "Potential Threat Detected",
    "suspicious": "Suspicious Activity",
    "no known threat found": "No Known Threat Found",
    "inconclusive": "Inconclusive",
    "api unavailable": "API Unavailable",
}

SORT_OPTIONS = (
    "Newest First",
    "Oldest First",
    "Highest Threat Priority",
    "Lowest Threat Priority",
)

# Deterministic threat-priority ordering for sorting only. This is a
# presentation ordering derived from the stored overall assessment and
# primary category -- it is NOT a measured risk score and is never shown
# to the user as a number.
_PRIORITY_OVERALL_SQL = (
    "CASE hybrid_status "
    "WHEN 'Potential Threat Detected' THEN 0 "
    "WHEN 'Suspicious Activity' THEN 1 "
    "WHEN 'API Unavailable' THEN 2 "
    "WHEN 'Inconclusive' THEN 3 "
    "WHEN 'No Known Threat Found' THEN 4 "
    "ELSE 5 END"
)
_PRIORITY_CATEGORY_SQL = (
    "CASE primary_category "
    "WHEN 'malware' THEN 0 WHEN 'phishing' THEN 0 "
    "WHEN 'defacement' THEN 1 WHEN 'benign' THEN 2 ELSE 3 END"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    url TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    primary_category TEXT,
    primary_model TEXT,
    logistic_regression_prediction TEXT,
    random_forest_prediction TEXT,
    ml_probabilities_json TEXT,
    virustotal_status TEXT,
    vt_malicious INTEGER,
    vt_suspicious INTEGER,
    vt_harmless INTEGER,
    vt_undetected INTEGER,
    vt_total_vendors INTEGER,
    vt_message TEXT,
    vt_last_analysis_date INTEGER,
    vt_reputation INTEGER,
    vt_times_submitted INTEGER,
    vt_http_status INTEGER,
    vt_from_cache INTEGER,
    hybrid_status TEXT,
    hybrid_level TEXT,
    hybrid_headline TEXT,
    hybrid_explanation TEXT,
    hybrid_conflict INTEGER,
    agreement_json TEXT,
    features_json TEXT,
    improved_prediction TEXT,
    uncertainty_status TEXT,
    gemini_status TEXT,
    gemini_assessment TEXT,
    gemini_summary TEXT,
    gemini_evidence_quality TEXT,
    gemini_recommended_action TEXT,
    gemini_indicators_json TEXT,
    gemini_limitations_json TEXT,
    gemini_model_agreement TEXT,
    gemini_timestamp TEXT,
    session_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_scans_timestamp ON scans (timestamp);
CREATE INDEX IF NOT EXISTS idx_scans_category ON scans (primary_category);
"""

_COLUMNS = (
    "url", "timestamp", "primary_category", "primary_model",
    "logistic_regression_prediction", "random_forest_prediction",
    "ml_probabilities_json", "virustotal_status", "vt_malicious",
    "vt_suspicious", "vt_harmless", "vt_undetected", "vt_total_vendors",
    "vt_message", "vt_last_analysis_date", "vt_reputation",
    "vt_times_submitted", "vt_http_status", "vt_from_cache",
    "hybrid_status", "hybrid_level", "hybrid_headline",
    "hybrid_explanation", "hybrid_conflict", "agreement_json",
    "features_json", "improved_prediction", "uncertainty_status",
    "gemini_status", "gemini_assessment", "gemini_summary",
    "gemini_evidence_quality", "gemini_recommended_action",
    "gemini_indicators_json", "gemini_limitations_json",
    "gemini_model_agreement", "gemini_timestamp", "session_id",
)


class ScanHistoryError(Exception):
    """Raised when scan-history storage is unavailable or fails."""


def _db_path(db_path=None):
    return Path(db_path) if db_path is not None else DEFAULT_DB_PATH


def _connect(db_path=None):
    """Open (creating if needed) the history database with schema applied."""
    path = _db_path(db_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(path))
        connection.row_factory = sqlite3.Row
        connection.executescript(_SCHEMA)
        # Additive migration for databases created before the improved
        # model / uncertainty status existed: old records keep NULLs,
        # which display as "not recorded", never invented values.
        existing = {row[1] for row in
                    connection.execute("PRAGMA table_info(scans)")}
        for column in ("improved_prediction", "uncertainty_status",
                       "gemini_status", "gemini_assessment",
                       "gemini_summary", "gemini_evidence_quality",
                       "gemini_recommended_action",
                       "gemini_indicators_json",
                       "gemini_limitations_json",
                       "gemini_model_agreement", "gemini_timestamp",
                       "session_id"):
            if column not in existing:
                connection.execute(
                    f"ALTER TABLE scans ADD COLUMN {column} TEXT")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_scans_session "
            "ON scans (session_id)")
        connection.commit()
        return connection
    except (OSError, sqlite3.Error) as exc:
        raise ScanHistoryError(
            f"Scan history storage is unavailable ({exc}).") from exc


def initialize(db_path=None):
    """Create the database/schema if missing; return the database path."""
    connection = _connect(db_path)
    connection.close()
    return _db_path(db_path)


def normalize_timestamp(value):
    """Return a timezone-aware ISO-8601 timestamp string.

    Accepts ISO strings, the scanner's legacy "YYYY-MM-DD HH:MM UTC"
    display format, datetimes, or None (meaning: now, UTC).
    """
    if isinstance(value, datetime):
        parsed = value
    elif value:
        text = str(value).strip()
        parsed = None
        for fmt in ("%Y-%m-%d %H:%M UTC", "%Y-%m-%d %H:%M:%S UTC"):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        if parsed is None:
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                parsed = None
        if parsed is None:
            parsed = datetime.now(timezone.utc)
    else:
        parsed = datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def _json_text(value):
    if value is None:
        return None
    try:
        return json.dumps(value)
    except (TypeError, ValueError):
        return None


def _json_value(text, default=None):
    if not text:
        return default
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def _int_or_none(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _normalize_session_id(session_id):
    """None = local/unscoped; a non-empty string scopes to one session.

    An empty/blank id is rejected rather than silently treated as
    unscoped, so a wiring bug can never expose every visitor's rows.
    """
    if session_id is None:
        return None
    value = str(session_id).strip()
    if not value:
        raise ScanHistoryError(
            "An empty session id cannot scope scan history.")
    return value


def _record_values(record, session_id=None):
    """Map a ui.history_record_from_result dict to database columns."""
    record = record or {}
    predictions = record.get("ml_predictions") or {}
    probabilities = {
        model: (prediction or {}).get("probabilities") or {}
        for model, prediction in predictions.items()
        if isinstance(prediction, dict)
    }
    vt = record.get("vt") if isinstance(record.get("vt"), dict) else None
    vt_status = str(record.get("vt_status")
                    or (vt or {}).get("status") or "skipped").lower()
    hybrid = (record.get("hybrid")
              if isinstance(record.get("hybrid"), dict) else None)
    gemini = (record.get("gemini")
              if isinstance(record.get("gemini"), dict) else None)
    return {
        "url": str(record.get("url") or ""),
        "timestamp": normalize_timestamp(record.get("timestamp")),
        "primary_category": str(record.get("category") or "").lower() or None,
        "primary_model": record.get("primary_model") or None,
        "logistic_regression_prediction": (
            (predictions.get("Logistic Regression") or {}).get("category")
            or record.get("logistic_regression_prediction")),
        "random_forest_prediction": (
            (predictions.get("Random Forest") or {}).get("category")
            or record.get("random_forest_prediction")),
        "ml_probabilities_json": _json_text(probabilities or None),
        "virustotal_status": vt_status,
        # Counts stay NULL when no lookup happened, so "not checked" is
        # never stored (or displayed) as zeroes that look like a clean report.
        "vt_malicious": _int_or_none((vt or {}).get("malicious")) if vt else None,
        "vt_suspicious": _int_or_none((vt or {}).get("suspicious")) if vt else None,
        "vt_harmless": _int_or_none((vt or {}).get("harmless")) if vt else None,
        "vt_undetected": _int_or_none((vt or {}).get("undetected")) if vt else None,
        "vt_total_vendors": (_int_or_none((vt or {}).get("total_vendors"))
                             if vt else None),
        "vt_message": (vt or {}).get("message") if vt else None,
        "vt_last_analysis_date": (_int_or_none((vt or {}).get("last_analysis_date"))
                                  if vt else None),
        "vt_reputation": _int_or_none((vt or {}).get("reputation")) if vt else None,
        "vt_times_submitted": (_int_or_none((vt or {}).get("times_submitted"))
                               if vt else None),
        "vt_http_status": _int_or_none((vt or {}).get("http_status")) if vt else None,
        "vt_from_cache": (1 if (vt or {}).get("from_cache") else 0) if vt else None,
        "hybrid_status": record.get("hybrid_status") or None,
        "hybrid_level": record.get("hybrid_level") or None,
        "hybrid_headline": (hybrid or {}).get("headline") or None,
        "hybrid_explanation": (hybrid or {}).get("explanation") or None,
        "hybrid_conflict": (1 if (hybrid or {}).get("conflict") else 0)
                           if hybrid else None,
        "agreement_json": _json_text(record.get("agreement") or None),
        "features_json": _json_text(record.get("features") or None),
        "improved_prediction": (
            (predictions.get("Improved (TF-IDF + lexical)") or {})
            .get("category")
            or record.get("improved_prediction")),
        "uncertainty_status": (
            (record.get("uncertainty") or {}).get("status")
            if isinstance(record.get("uncertainty"), dict)
            else record.get("uncertainty_status")),
        # Gemini AI analysis (interpretation only; no key/prompt stored).
        # NULLs for scans without Gemini -> "not available", never invented.
        "gemini_status": (gemini or {}).get("status"),
        "gemini_assessment": (gemini or {}).get("ai_assessment") or None,
        "gemini_summary": (gemini or {}).get("summary") or None,
        "gemini_evidence_quality":
            (gemini or {}).get("evidence_quality") or None,
        "gemini_recommended_action":
            (gemini or {}).get("recommended_action") or None,
        "gemini_indicators_json": _json_text({
            "suspicious": (gemini or {}).get("suspicious_indicators") or [],
            "benign": (gemini or {}).get("benign_indicators") or [],
        } if gemini else None),
        "gemini_limitations_json": _json_text(
            (gemini or {}).get("limitations") or None),
        "gemini_model_agreement":
            (gemini or {}).get("model_agreement") or None,
        "gemini_timestamp": (gemini or {}).get("analysed_at") or None,
        "session_id": _normalize_session_id(session_id),
    }


def add_scan(record, db_path=None, session_id=None):
    """Store one completed scan; return its unique scan ID.

    Only successful scans should be passed in (the scanner validates the
    URL before this is called); a VirusTotal-unavailable status is stored
    as-is rather than dropped.
    """
    values = _record_values(record, session_id=session_id)
    if not values["url"]:
        raise ScanHistoryError("A scan record without a URL cannot be stored.")
    placeholders = ", ".join("?" for _ in _COLUMNS)
    sql = (f"INSERT INTO scans ({', '.join(_COLUMNS)}) "
           f"VALUES ({placeholders})")
    connection = _connect(db_path)
    try:
        cursor = connection.execute(sql, [values[name] for name in _COLUMNS])
        connection.commit()
        return int(cursor.lastrowid)
    except sqlite3.Error as exc:
        raise ScanHistoryError(f"Could not store the scan ({exc}).") from exc
    finally:
        connection.close()


def _row_to_record(row):
    """Database row -> record dict in the shape ui.py renders."""
    probabilities = _json_value(row["ml_probabilities_json"], {}) or {}
    ml_predictions = {}
    for model, column in (
            ("Improved (TF-IDF + lexical)", "improved_prediction"),
            ("Logistic Regression", "logistic_regression_prediction"),
            ("Random Forest", "random_forest_prediction")):
        category = row[column]
        if category:
            ml_predictions[model] = {
                "category": category,
                "probabilities": probabilities.get(model) or {},
            }
    vt = None
    if row["vt_malicious"] is not None or row["vt_message"]:
        vt = {
            "status": row["virustotal_status"],
            "message": row["vt_message"] or "",
            "malicious": row["vt_malicious"] or 0,
            "suspicious": row["vt_suspicious"] or 0,
            "harmless": row["vt_harmless"] or 0,
            "undetected": row["vt_undetected"] or 0,
            "total_vendors": row["vt_total_vendors"] or 0,
            "last_analysis_date": row["vt_last_analysis_date"],
            "reputation": row["vt_reputation"],
            "times_submitted": row["vt_times_submitted"],
            "http_status": row["vt_http_status"],
            "from_cache": bool(row["vt_from_cache"]),
        }
    hybrid = None
    if row["hybrid_headline"] or row["hybrid_explanation"]:
        hybrid = {
            "headline": row["hybrid_headline"] or "",
            "explanation": row["hybrid_explanation"] or "",
            "conflict": bool(row["hybrid_conflict"]),
        }
    return {
        "id": int(row["id"]),
        "scan_id": int(row["id"]),
        "timestamp": row["timestamp"],
        "url": row["url"],
        "category": row["primary_category"] or "",
        "primary_model": row["primary_model"] or "",
        "logistic_regression_prediction":
            row["logistic_regression_prediction"] or "",
        "random_forest_prediction": row["random_forest_prediction"] or "",
        "vt_status": row["virustotal_status"] or "skipped",
        "vt": vt,
        "vt_enabled": (row["virustotal_status"] or "skipped") != "skipped",
        "hybrid_status": row["hybrid_status"] or "",
        "hybrid_level": row["hybrid_level"] or "",
        "hybrid": hybrid,
        "ml_predictions": ml_predictions,
        "agreement": _json_value(row["agreement_json"], {}) or {},
        "features": _json_value(row["features_json"], {}) or {},
        "improved_prediction": row["improved_prediction"] or "",
        "uncertainty_status": row["uncertainty_status"] or "",
        "uncertainty": ({"status": row["uncertainty_status"]}
                        if row["uncertainty_status"] else {}),
        "gemini": ({
            "status": row["gemini_status"],
            "ai_assessment": row["gemini_assessment"] or "",
            "summary": row["gemini_summary"] or "",
            "evidence_quality": row["gemini_evidence_quality"] or "",
            "recommended_action": row["gemini_recommended_action"] or "",
            "suspicious_indicators": (
                _json_value(row["gemini_indicators_json"], {}) or {}
            ).get("suspicious") or [],
            "benign_indicators": (
                _json_value(row["gemini_indicators_json"], {}) or {}
            ).get("benign") or [],
            "limitations": _json_value(
                row["gemini_limitations_json"], []) or [],
            "model_agreement": row["gemini_model_agreement"] or "",
            "analysed_at": row["gemini_timestamp"] or "",
            "reason": "", "message": "", "model": "",
            "from_cache": False,
        } if row["gemini_status"] else None),
    }


def _like_pattern(text):
    """Escape LIKE wildcards so search text is matched literally."""
    escaped = (str(text).replace("\\", "\\\\")
               .replace("%", "\\%").replace("_", "\\_"))
    return f"%{escaped}%"


def list_scans(db_path=None, search="", category="All",
               threat_status="All", date_from=None, date_to=None,
               sort="Newest First", limit=None, session_id=None):
    """Return stored scans matching all filters, in the requested order.

    ``date_from`` is inclusive and ``date_to`` exclusive (datetimes or ISO
    strings); an empty/inverted range raises ``ValueError`` so the UI can
    show an invalid-date-range state instead of silently returning nothing.
    """
    start = normalize_timestamp(date_from) if date_from else None
    end = normalize_timestamp(date_to) if date_to else None
    if start and end and start >= end:
        raise ValueError("The start date must be before the end date.")

    clauses, params = [], []
    session_id = _normalize_session_id(session_id)
    if session_id is not None:
        clauses.append("session_id = ?")
        params.append(session_id)
    needle = str(search or "").strip().lower()
    if needle:
        pattern = _like_pattern(needle)
        clauses.append(
            "(LOWER(url) LIKE ? ESCAPE '\\' "
            "OR CAST(id AS TEXT) LIKE ? ESCAPE '\\' "
            "OR LOWER(COALESCE(primary_category, '')) LIKE ? ESCAPE '\\')")
        params.extend([pattern, pattern, pattern])
    category_value = str(category or "All").strip().lower()
    if category_value not in ("all", ""):
        clauses.append("primary_category = ?")
        params.append(category_value)
    threat_value = str(threat_status or "All").strip().lower()
    if threat_value not in ("all", ""):
        overall = _THREAT_STATUS_TO_OVERALL.get(threat_value)
        if overall == "Potential Threat Detected":
            clauses.append("(hybrid_status = ? OR virustotal_status = ?)")
            params.extend([overall, "threat_detected"])
        elif overall:
            clauses.append("hybrid_status = ?")
            params.append(overall)
        else:
            clauses.append("hybrid_status = ?")
            params.append(str(threat_status))
    if start:
        clauses.append("timestamp >= ?")
        params.append(start)
    if end:
        clauses.append("timestamp < ?")
        params.append(end)

    sort_value = str(sort or "Newest First").strip().lower()
    if sort_value.startswith("oldest"):
        order = "timestamp ASC, id ASC"
    elif sort_value.startswith("highest"):
        order = (f"{_PRIORITY_OVERALL_SQL} ASC, "
                 f"{_PRIORITY_CATEGORY_SQL} ASC, timestamp DESC, id DESC")
    elif sort_value.startswith("lowest"):
        order = (f"{_PRIORITY_OVERALL_SQL} DESC, "
                 f"{_PRIORITY_CATEGORY_SQL} DESC, timestamp DESC, id DESC")
    else:
        order = "timestamp DESC, id DESC"

    sql = "SELECT * FROM scans"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += f" ORDER BY {order}"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))

    connection = _connect(db_path)
    try:
        rows = connection.execute(sql, params).fetchall()
    except sqlite3.Error as exc:
        raise ScanHistoryError(
            f"Could not read scan history ({exc}).") from exc
    finally:
        connection.close()
    return [_row_to_record(row) for row in rows]


def get_scan(scan_id, db_path=None, session_id=None):
    """One stored scan by ID, or None. The ID is bound as data.

    With a session id, another session's scan reads as not found.
    """
    session_id = _normalize_session_id(session_id)
    sql = "SELECT * FROM scans WHERE id = ?"
    params = [_int_or_none(scan_id)]
    if session_id is not None:
        sql += " AND session_id = ?"
        params.append(session_id)
    connection = _connect(db_path)
    try:
        row = connection.execute(sql, params).fetchone()
    except sqlite3.Error as exc:
        raise ScanHistoryError(f"Could not read the scan ({exc}).") from exc
    finally:
        connection.close()
    return _row_to_record(row) if row else None


def delete_scan(scan_id, db_path=None, session_id=None):
    """Delete one record; return True only if a row was actually removed.

    With a session id, another session's record cannot be deleted.
    """
    session_id = _normalize_session_id(session_id)
    sql = "DELETE FROM scans WHERE id = ?"
    params = [_int_or_none(scan_id)]
    if session_id is not None:
        sql += " AND session_id = ?"
        params.append(session_id)
    connection = _connect(db_path)
    try:
        cursor = connection.execute(sql, params)
        connection.commit()
        return cursor.rowcount > 0
    except sqlite3.Error as exc:
        raise ScanHistoryError(f"Could not delete the scan ({exc}).") from exc
    finally:
        connection.close()


def clear_history(db_path=None, session_id=None):
    """Delete every record in scope; return how many were removed.

    With a session id only that session's records are deleted.
    """
    session_id = _normalize_session_id(session_id)
    sql = "DELETE FROM scans"
    params = []
    if session_id is not None:
        sql += " WHERE session_id = ?"
        params.append(session_id)
    connection = _connect(db_path)
    try:
        cursor = connection.execute(sql, params)
        connection.commit()
        return int(cursor.rowcount)
    except sqlite3.Error as exc:
        raise ScanHistoryError(
            f"Could not clear scan history ({exc}).") from exc
    finally:
        connection.close()


def summary(db_path=None, session_id=None):
    """Summary-card counts computed from the stored records only.

    With a session id only that session's records are counted.
    """
    session_id = _normalize_session_id(session_id)
    connection = _connect(db_path)
    try:
        row = connection.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(primary_category = 'benign') AS benign,
                SUM(primary_category = 'defacement') AS defacement,
                SUM(primary_category = 'phishing') AS phishing,
                SUM(primary_category = 'malware') AS malware,
                SUM(hybrid_status = 'Potential Threat Detected'
                    OR virustotal_status = 'threat_detected')
                    AS threats_detected,
                SUM(hybrid_status IN ('Suspicious Activity', 'Inconclusive'))
                    AS suspicious_or_inconclusive,
                SUM(virustotal_status = 'threat_detected') AS vt_threats,
                SUM(virustotal_status IN ('threat_detected', 'suspicious',
                    'no_known_threat', 'unknown')) AS vt_checked
            FROM scans
            """ + (" WHERE session_id = ?" if session_id is not None else ""),
            (session_id,) if session_id is not None else ()).fetchone()
    except sqlite3.Error as exc:
        raise ScanHistoryError(
            f"Could not summarise scan history ({exc}).") from exc
    finally:
        connection.close()
    return {key: int(row[key] or 0) for key in row.keys()}


def recent_scans(limit=5, db_path=None, session_id=None):
    """Most recent stored scans, newest first (dashboard Recent Activity)."""
    return list_scans(db_path=db_path, sort="Newest First", limit=limit,
                      session_id=session_id)


def date_range_bounds(option, today=None, custom_start=None, custom_end=None):
    """(from, to_exclusive, error) for a date-range filter option.

    Calendar ranges in UTC: Today, Last 7 Days and Last 30 Days include
    today. Custom Range takes inclusive start/end dates; an inverted or
    incomplete custom range returns an error message instead of bounds.
    """
    option = str(option or "All Time").strip().lower()
    if option in ("all time", "all", ""):
        return None, None, None
    today = today or datetime.now(timezone.utc).date()
    start_of_today = datetime(today.year, today.month, today.day,
                              tzinfo=timezone.utc)
    if option == "today":
        return start_of_today, start_of_today + timedelta(days=1), None
    if option == "last 7 days":
        return (start_of_today - timedelta(days=6),
                start_of_today + timedelta(days=1), None)
    if option == "last 30 days":
        return (start_of_today - timedelta(days=29),
                start_of_today + timedelta(days=1), None)
    if option == "custom range":
        if custom_start is None or custom_end is None:
            return None, None, "Choose both a start and an end date."
        if custom_end < custom_start:
            return None, None, ("Invalid date range: the end date is "
                                "before the start date.")
        start = datetime(custom_start.year, custom_start.month,
                         custom_start.day, tzinfo=timezone.utc)
        end = datetime(custom_end.year, custom_end.month, custom_end.day,
                       tzinfo=timezone.utc) + timedelta(days=1)
        return start, end, None
    return None, None, f"Unknown date range: {option}."
