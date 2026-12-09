"""Collect Taiwan MOENV hourly air-quality observations through the API.

This script is designed for the Spatio-Temporal Databases homework:

* AQX_P_15: hourly observations stored as one row per site/item/date and
  24 hourly columns (MonitorValue00 ... MonitorValue23).  For historical
  months, the MOENV platform publishes separate downloadable resources such
  as ``aqx_p_15-2025_01``; the collector downloads those resources instead of
  relying on the current AQX_P_15 API endpoint to honour ``year_month``.
* AQX_P_07: monitoring-station metadata, including county and coordinates.

The script keeps monthly/station cache files under ``data/air_quality/raw`` (CSV by
default, or JSON when requested) and writes a long-format hourly CSV under
``data/air_quality/processed``.  It uses only the Python standard library, so no
additional package is required.

Before running, set the API key supplied by the MOENV open-data platform:

    PowerShell:
        $env:MOENV_API_KEY = "your-api-key"

Example:

    python scripts/collect_moenv_air_quality.py `
        --start-month 2025-01 `
        --end-month 2025-12

The API key is intentionally read from an environment variable and is not
stored in output files.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
API_BASE = "https://data.moenv.gov.tw/api/v2"
FRONTSTAGE_BASE = "https://data.moenv.gov.tw/api/frontstage"
DEFAULT_DATA_ID = "AQX_P_15"
DEFAULT_METADATA_ID = "AQX_P_07"
MONTH_PATTERN = re.compile(r"^\d{4}-\d{2}$")
DATE_PATTERN = re.compile(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})")


def parse_month(value: str) -> dt.date:
    """Parse YYYY-MM and return the first day of that month."""

    if not MONTH_PATTERN.fullmatch(value):
        raise argparse.ArgumentTypeError(
            f"Invalid month {value!r}; expected YYYY-MM, for example 2025-01."
        )
    year, month = (int(part) for part in value.split("-"))
    try:
        return dt.date(year, month, 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def month_range(start: dt.date, end: dt.date) -> Iterable[str]:
    """Yield inclusive months as YYYY_MM strings for the MOENV API."""

    if start > end:
        raise ValueError("start-month must not be later than end-month")

    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        yield f"{year:04d}_{month:02d}"
        month += 1
        if month == 13:
            year += 1
            month = 1


def is_aqx_p_15(data_id: str) -> bool:
    """Return whether a data ID refers to AQX_P_15."""

    return data_id.casefold() == DEFAULT_DATA_ID.casefold()


def normalise_key(key: Any) -> str:
    """Make API field names comparable across casing and punctuation."""

    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def get_field(record: dict[str, Any], *names: str) -> Any:
    """Return the first matching field from a record, case-insensitively."""

    indexed = {normalise_key(key): value for key, value in record.items()}
    for name in names:
        key = normalise_key(name)
        if key in indexed:
            return indexed[key]
    return None


def extract_records(payload: Any) -> list[dict[str, Any]]:
    """Extract records from the common MOENV response shapes."""

    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]

    if not isinstance(payload, dict):
        raise RuntimeError("MOENV API returned a response that is not JSON data.")

    candidates: list[Any] = [payload]
    result = payload.get("result")
    if isinstance(result, dict):
        candidates.append(result)

    for container in candidates:
        for key in ("records", "data", "results"):
            value = container.get(key)
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]

    message = payload.get("message") or payload.get("error") or repr(payload)
    raise RuntimeError(f"Could not find records in MOENV API response: {message}")


def response_preview(body: bytes, secret: str = "") -> str:
    """Return a short, optionally redacted response preview for diagnostics."""

    preview = body.decode("utf-8-sig", errors="replace").strip()[:500]
    if secret:
        preview = preview.replace(secret, "***")
    return preview or "<empty>"


def frontstage_get_dataset(
    *,
    data_id: str,
    timeout: int,
    retries: int,
) -> dict[str, Any]:
    """Get dataset metadata and historical-resource IDs from the web platform."""

    params = {"name": data_id, "language": "zh"}
    url = f"{FRONTSTAGE_BASE}/dataset.view.withLanguage?{urlencode(params)}"
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            request = Request(
                url,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "HW1-MOENV-Air-Quality-Collector/1.0",
                },
                method="GET",
            )
            with urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", None)
                content_type = response.headers.get("Content-Type", "")
                body = response.read()

            payload = json.loads(body.decode("utf-8-sig"))
            if not isinstance(payload, dict):
                raise RuntimeError(
                    f"MOENV frontstage returned non-object JSON; "
                    f"body={response_preview(body)!r}; url={url}"
                )
            if not payload.get("success"):
                message = (
                    payload.get("s_message")
                    or payload.get("message")
                    or repr(payload)
                )
                raise RuntimeError(
                    f"MOENV frontstage dataset lookup failed: {message} "
                    f"(HTTP {status if status is not None else '<unknown>'}; "
                    f"Content-Type={content_type or '<missing>'}; url={url})"
                )

            dataset = payload.get("payload")
            if not isinstance(dataset, dict):
                raise RuntimeError(
                    f"MOENV frontstage response has no dataset payload; "
                    f"body={response_preview(body)!r}; url={url}"
                )
            return dataset
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(
                f"HTTP {exc.code}; body={body.strip()[:500] or '<empty>'!r}; "
                f"url={url}"
            )
            if exc.code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(
                    f"MOENV frontstage request failed: {last_error}"
                ) from exc
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                "MOENV frontstage returned invalid JSON; "
                f"body={response_preview(body)!r}; url={url}"
            ) from exc
        except (URLError, TimeoutError) as exc:
            last_error = exc

        if attempt < retries:
            delay = min(60, 2**attempt)
            print(
                f"  frontstage request failed ({last_error}); "
                f"retrying in {delay}s (attempt {attempt + 1}/{retries})",
                file=sys.stderr,
            )
            time.sleep(delay)

    raise RuntimeError(
        f"MOENV frontstage request failed after {retries + 1} attempts: "
        f"{last_error}"
    ) from last_error


def find_historical_resource(
    dataset: dict[str, Any],
    *,
    data_id: str,
    year_month: str,
) -> tuple[str, str]:
    """Find (dataset PID, resource RID) for one archived month."""

    pid = str(dataset.get("pid") or "").strip()
    if not pid:
        raise RuntimeError("MOENV dataset metadata did not contain a dataset PID.")

    expected_alias = f"{data_id.lower()}-{year_month}"
    resources = dataset.get("resources")
    if isinstance(resources, list):
        for resource in resources:
            if not isinstance(resource, dict):
                continue
            alias = str(resource.get("alias") or "").strip().casefold()
            rid = str(resource.get("rid") or "").strip()
            if alias == expected_alias.casefold() and rid:
                return pid, rid

    raise RuntimeError(
        f"找不到 {data_id} 的歷史資源 {expected_alias}。"
        "請確認資料集頁面仍提供該月份的歷史資料。"
    )


def records_from_csv_bytes(csv_bytes: bytes, *, source_name: str) -> list[dict[str, Any]]:
    """Parse one UTF-8/Big5 CSV resource into API-like record dictionaries."""

    try:
        text = csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = csv_bytes.decode("cp950")

    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise RuntimeError(f"歷史資源 {source_name} 沒有 CSV 標題列。")

    records: list[dict[str, Any]] = []
    for row in reader:
        records.append(
            {
                str(key): value
                for key, value in row.items()
                if key is not None
            }
        )
    return records


def records_from_resource_zip(blob: bytes, *, source_name: str) -> list[dict[str, Any]]:
    """Read the CSV member from a MOENV historical-resource ZIP archive."""

    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            csv_names = [
                info.filename
                for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".csv")
            ]
            if not csv_names:
                raise RuntimeError(
                    f"歷史資源 {source_name} 的 ZIP 中找不到 CSV 檔案。"
                )
            csv_name = csv_names[0]
            return records_from_csv_bytes(
                archive.read(csv_name), source_name=csv_name
            )
    except zipfile.BadZipFile as exc:
        raise RuntimeError(
            f"歷史資源 {source_name} 回傳的內容不是 ZIP；"
            f" response={response_preview(blob)!r}"
        ) from exc


def download_historical_resource(
    *,
    dataset_pid: str,
    resource_id: str,
    year_month: str,
    timeout: int,
    retries: int,
) -> list[dict[str, Any]]:
    """Download and parse one historical resource from the platform."""

    url = f"{FRONTSTAGE_BASE}/dataset/resource.download"
    request_body = json.dumps(
        {
            "rid": [resource_id],
            "download_type": "csv",
            "pid": dataset_pid,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    last_error: Exception | None = None

    for attempt in range(retries + 1):
        try:
            request = Request(
                url,
                data=request_body,
                headers={
                    "Accept": "application/octet-stream",
                    "Content-Type": "application/json",
                    "User-Agent": "HW1-MOENV-Air-Quality-Collector/1.0",
                },
                method="POST",
            )
            with urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", None)
                content_type = response.headers.get("Content-Type", "")
                blob = response.read()

            records = records_from_resource_zip(
                blob, source_name=f"{DEFAULT_DATA_ID}/{year_month}"
            )
            print(
                f"{DEFAULT_DATA_ID} / {year_month}: "
                f"downloaded {len(records):,} CSV records "
                f"(HTTP {status if status is not None else '<unknown>'}; "
                f"Content-Type={content_type or '<missing>'})"
            )
            return records
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(
                f"HTTP {exc.code}; body={body.strip()[:500] or '<empty>'!r}; "
                f"url={url}"
            )
            if exc.code not in {429, 500, 502, 503, 504}:
                raise RuntimeError(
                    f"MOENV historical resource request failed: {last_error}"
                ) from exc
        except (URLError, TimeoutError) as exc:
            last_error = exc
        except RuntimeError:
            # A valid HTTP response containing an error message or malformed
            # archive is deterministic; retrying it will not fix the resource.
            raise

        if attempt < retries:
            delay = min(60, 2**attempt)
            print(
                f"  historical resource request failed ({last_error}); "
                f"retrying in {delay}s (attempt {attempt + 1}/{retries})",
                file=sys.stderr,
            )
            time.sleep(delay)

    raise RuntimeError(
        f"MOENV historical resource request failed after {retries + 1} attempts: "
        f"{last_error}"
    ) from last_error


def api_get_records(
    *,
    api_key: str,
    data_id: str,
    limit: int,
    timeout: int,
    retries: int,
    year_month: str | None = None,
    expected_year_month: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch all pages and reject a response from the wrong month."""

    if limit <= 0:
        raise ValueError("limit must be positive")

    all_records: list[dict[str, Any]] = []
    offset = 0
    seen_page_markers: set[str] = set()

    while True:
        params = {
            "format": "json",
            "offset": str(offset),
            "limit": str(limit),
            "api_key": api_key,
        }
        if year_month:
            params["year_month"] = year_month

        url = f"{API_BASE}/{data_id}?{urlencode(params)}"
        debug_params = dict(params)
        debug_params["api_key"] = "***"
        debug_url = f"{API_BASE}/{data_id}?{urlencode(debug_params)}"
        payload: Any | None = None
        last_error: Exception | None = None

        for attempt in range(retries + 1):
            status: int | None = None
            content_type = ""
            response_preview = ""
            request = Request(
                url,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "HW1-MOENV-Air-Quality-Collector/1.0",
                },
                method="GET",
            )
            try:
                with urlopen(request, timeout=timeout) as response:
                    status = getattr(response, "status", None)
                    content_type = response.headers.get("Content-Type", "")
                    response_text = response.read().decode(
                        "utf-8-sig", errors="replace"
                    )
                response_preview = response_text.strip()[:500]
                if api_key:
                    response_preview = response_preview.replace(api_key, "***")
                payload = json.loads(response_text)
                break
            except HTTPError as exc:
                content_type = exc.headers.get("Content-Type", "")
                response_text = exc.read().decode("utf-8", errors="replace")
                response_preview = response_text.strip()[:500]
                if api_key:
                    response_preview = response_preview.replace(api_key, "***")
                last_error = RuntimeError(
                    f"HTTP {exc.code}; Content-Type={content_type or '<missing>'}; "
                    f"body={response_preview or '<empty>'!r}; url={debug_url}"
                )
                # Authentication and malformed-request errors will not improve
                # after retrying.  Retry only throttling and server failures.
                if exc.code not in {429, 500, 502, 503, 504}:
                    raise RuntimeError(
                        f"MOENV API request failed: {last_error}"
                    ) from exc
            except json.JSONDecodeError as exc:
                last_error = RuntimeError(
                    "invalid JSON response; "
                    f"HTTP {status if status is not None else '<unknown>'}; "
                    f"Content-Type={content_type or '<missing>'}; "
                    f"body={response_preview or '<empty>'!r}; url={debug_url}"
                )
                print(f"  API response debug: {last_error}", file=sys.stderr)
            except (URLError, TimeoutError) as exc:
                last_error = exc
                print(
                    f"  API request debug: url={debug_url}; error={exc}",
                    file=sys.stderr,
                )

            if attempt < retries:
                delay = min(60, 2**attempt)
                print(
                    f"  request failed ({last_error}); retrying in {delay}s "
                    f"(attempt {attempt + 1}/{retries})",
                    file=sys.stderr,
                )
                time.sleep(delay)

        if payload is None:
            raise RuntimeError(
                f"MOENV API request failed after {retries + 1} attempts: "
                f"{last_error}"
            ) from last_error

        page = extract_records(payload)
        if page:
            page_marker = json.dumps(
                [page[0], page[-1]],
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
            if page_marker in seen_page_markers:
                raise RuntimeError(
                    f"MOENV API returned a repeated page at offset {offset} "
                    f"for {data_id}; stopping to avoid an endless download."
                )
            seen_page_markers.add(page_marker)

        all_records.extend(page)

        page_dates = sorted(
            {
                normalise_date(
                    get_field(row, "MonitorDate", "monitor_date", "date")
                )
                for row in page
            }
        )

        requested_month = expected_year_month or year_month
        if requested_month:
            expected_month = requested_month.replace("_", "-")
            page_months = sorted(
                {
                    value[:7]
                    for value in page_dates
                    if value
                }
            )
            if page_months and page_months != [expected_month]:
                raise RuntimeError(
                    f"MOENV API returned dates from {page_months} for "
                    f"requested month {expected_month} ({data_id}). "
                    "The endpoint may be ignoring year_month; the monthly "
                    "historical resource ID must be used."
                )

        print(
            f"{data_id} / {requested_month or 'latest'} "
            f"offset={offset}: {len(page)} records; "
            f"dates={page_dates[:1]}~{page_dates[-1:]}"
        )
        if len(page) < limit:
            break
        offset += limit

    return all_records


def load_cached_records(
    path: Path,
    *,
    expected_data_id: str | None = None,
    expected_year_month: str | None = None,
    expected_resource_id: str | None = None,
) -> list[dict[str, Any]] | None:
    """Load a cached JSON or CSV response, if its metadata matches."""

    if not path.exists():
        return None
    try:
        if path.suffix.casefold() == ".csv":
            metadata_path = path.with_name(f"{path.stem}.meta.json")
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            records = records_from_csv_bytes(
                path.read_bytes(), source_name=str(path)
            )
        else:
            payload = json.loads(path.read_text(encoding="utf-8"))
            records = payload.get("records") if isinstance(payload, dict) else None

        if not isinstance(payload, dict):
            return None
        if expected_data_id is not None and payload.get("data_id") != expected_data_id:
            return None
        if (
            expected_year_month is not None
            and payload.get("year_month") != expected_year_month
        ):
            return None
        if (
            expected_resource_id is not None
            and payload.get("resource_id") != expected_resource_id
        ):
            return None
        if isinstance(records, list) and all(isinstance(row, dict) for row in records):
            print(f"Using cached raw file: {path}")
            return records
    except (OSError, csv.Error, json.JSONDecodeError, RuntimeError):
        pass
    return None


def save_raw_response(
    path: Path,
    *,
    data_id: str,
    year_month: str | None,
    resource_id: str | None = None,
    records: list[dict[str, Any]],
    raw_format: str = "json",
) -> None:
    """Save records and metadata, without storing the API key."""

    if raw_format not in {"csv", "json"}:
        raise ValueError("raw_format must be csv or json")

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "data_id": data_id,
        "year_month": year_month,
        "resource_id": resource_id,
        "collected_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "record_count": len(records),
    }
    if raw_format == "csv":
        write_csv(path, records)
        metadata_path = path.with_name(f"{path.stem}.meta.json")
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        payload = {**metadata, "records": records}
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def ordered_fieldnames(records: list[dict[str, Any]]) -> list[str]:
    """Keep useful fields first, then include every API field exactly once."""

    preferred = [
        "SiteId",
        "SiteName",
        "ItemId",
        "ItemName",
        "ItemEngName",
        "ItemUnit",
        "MonitorDate",
    ] + [f"MonitorValue{hour:02d}" for hour in range(24)]

    actual_keys: dict[str, str] = {}
    for record in records:
        for key in record:
            actual_keys.setdefault(normalise_key(key), str(key))

    fieldnames: list[str] = []
    used: set[str] = set()
    for name in preferred:
        actual = actual_keys.get(normalise_key(name))
        if actual and actual not in used:
            fieldnames.append(actual)
            used.add(actual)

    for key in sorted(actual_keys.values(), key=str.lower):
        if key not in used:
            fieldnames.append(key)
            used.add(key)
    return fieldnames


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    """Write a list of dictionaries as UTF-8 CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        path.write_text("", encoding="utf-8-sig")
        return

    fieldnames = ordered_fieldnames(records)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def normalise_date(value: Any) -> str:
    """Return a monitor date as YYYY-MM-DD, or an empty string."""

    if value is None:
        return ""
    match = DATE_PATTERN.search(str(value))
    if not match:
        return ""
    year, month, day = (int(part) for part in match.groups())
    try:
        return dt.date(year, month, day).isoformat()
    except ValueError:
        return ""


def parse_measurement(value: Any) -> tuple[str, str]:
    """Return (numeric_value, quality_flag) while preserving raw values elsewhere."""

    if value is None:
        return "", "missing"

    raw = str(value).strip()
    if not raw:
        return "", "missing"

    upper = raw.upper()
    if upper == "NR":
        return "", "NR"
    if upper in {"NA", "N/A", "NULL", "NONE", "-"}:
        return "", "missing"

    # MOENV quality marks can appear as standalone marks or attached to a
    # numeric reading. Keep the original raw value and do not treat a marked
    # reading as valid for modelling.
    flags = "".join(char for char in raw if char in "#*xXA")
    cleaned = re.sub(r"[#*xXA]", "", raw).strip()
    try:
        number = float(cleaned)
    except ValueError:
        return "", "invalid_format"

    if flags:
        return "", flags
    return f"{number:.12g}", "valid"


def station_index(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index station metadata by SiteId."""

    indexed: dict[str, dict[str, Any]] = {}
    for record in records:
        site_id = get_field(record, "SiteId", "site_id", "site")
        if site_id is not None and str(site_id).strip():
            indexed[str(site_id).strip()] = record
    return indexed


def to_hourly_rows(
    wide_records: list[dict[str, Any]],
    metadata: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert AQX_P_15 wide rows into one row per site/item/hour."""

    hourly: list[dict[str, Any]] = []
    for record in wide_records:
        site_id_raw = get_field(record, "SiteId", "site_id", "site")
        site_id = "" if site_id_raw is None else str(site_id_raw).strip()
        site_meta = metadata.get(site_id, {})

        site_name = get_field(record, "SiteName", "site_name")
        item_id = get_field(record, "ItemId", "item_id")
        item_name = get_field(record, "ItemName", "item_name")
        item_eng_name = get_field(record, "ItemEngName", "item_eng_name")
        item_unit = get_field(record, "ItemUnit", "item_unit", "unit")
        monitor_date = normalise_date(
            get_field(record, "MonitorDate", "monitor_date", "date")
        )

        for hour in range(24):
            raw_value = get_field(
                record,
                f"MonitorValue{hour:02d}",
                f"monitor_value_{hour:02d}",
                f"value_{hour:02d}",
            )
            numeric_value, quality_flag = parse_measurement(raw_value)

            hourly.append(
                {
                    "site_id": site_id,
                    "site_name": site_name or get_field(site_meta, "SiteName", "sitename") or "",
                    "county": get_field(site_meta, "County", "county") or "",
                    "township": get_field(site_meta, "Township", "township") or "",
                    "site_type": get_field(site_meta, "SiteType", "site_type") or "",
                    "longitude_twd97": get_field(
                        site_meta, "TWD97Lon", "twd97_lon", "longitude"
                    )
                    or "",
                    "latitude_twd97": get_field(
                        site_meta, "TWD97Lat", "twd97_lat", "latitude"
                    )
                    or "",
                    "item_id": item_id or "",
                    "item_name": item_name or "",
                    "item_eng_name": item_eng_name or "",
                    "unit": item_unit or "",
                    "monitor_date": monitor_date,
                    "hour": hour,
                    "timestamp_local": (
                        f"{monitor_date}T{hour:02d}:00:00+08:00"
                        if monitor_date
                        else ""
                    ),
                    "raw_value": "" if raw_value is None else str(raw_value),
                    "value": numeric_value,
                    "quality_flag": quality_flag,
                    "is_imputed": "0",
                }
            )
    return hourly


def write_hourly_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write normalised hourly rows."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "site_id",
        "site_name",
        "county",
        "township",
        "site_type",
        "longitude_twd97",
        "latitude_twd97",
        "item_id",
        "item_name",
        "item_eng_name",
        "unit",
        "monitor_date",
        "hour",
        "timestamp_local",
        "raw_value",
        "value",
        "quality_flag",
        "is_imputed",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect MOENV AQX_P_15 hourly air-quality observations."
    )
    parser.add_argument(
        "--start-month",
        required=True,
        type=parse_month,
        help="First historical month, inclusive, in YYYY-MM format.",
    )
    parser.add_argument(
        "--end-month",
        required=True,
        type=parse_month,
        help="Last historical month, inclusive, in YYYY-MM format.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "air_quality",
        help="Output directory; default: data/air_quality",
    )
    parser.add_argument(
        "--raw-format",
        choices=("csv", "json"),
        default="csv",
        help=(
            "Format for raw monthly/station cache files; default: csv. "
            "CSV caches keep metadata in a neighbouring .meta.json file."
        ),
    )
    parser.add_argument(
        "--data-id",
        default=DEFAULT_DATA_ID,
        help=f"Observation dataset ID; default: {DEFAULT_DATA_ID}",
    )
    parser.add_argument(
        "--metadata-id",
        default=DEFAULT_METADATA_ID,
        help=f"Station metadata dataset ID; default: {DEFAULT_METADATA_ID}",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Records per API page; default: 1000",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="HTTP timeout in seconds; default: 60",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=4,
        help="Retries for throttling/server/network errors; default: 4",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download months and station metadata even when raw files exist.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    api_key = os.environ.get("MOENV_API_KEY", "").strip()
    if not api_key:
        print(
            "Missing MOENV_API_KEY. Register an API key at "
            "https://data.moenv.gov.tw/api_term and set it in PowerShell with:\n"
            '  $env:MOENV_API_KEY = "your-api-key"',
            file=sys.stderr,
        )
        return 2

    try:
        if args.start_month > args.end_month:
            raise ValueError("start-month must not be later than end-month")

        raw_dir = args.out_dir / "raw"
        processed_dir = args.out_dir / "processed"
        observation_dir = raw_dir / args.data_id.lower()
        observation_dir.mkdir(parents=True, exist_ok=True)
        processed_dir.mkdir(parents=True, exist_ok=True)

        historical_dataset: dict[str, Any] | None = None
        if is_aqx_p_15(args.data_id):
            print(f"Reading historical resource list for {args.data_id} ...")
            historical_dataset = frontstage_get_dataset(
                data_id=args.data_id,
                timeout=args.timeout,
                retries=args.retries,
            )

        metadata_path = raw_dir / f"{args.metadata_id.lower()}.{args.raw_format}"
        metadata_records = (
            None
            if args.force
            else load_cached_records(
                metadata_path,
                expected_data_id=args.metadata_id,
            )
        )
        if metadata_records is None:
            print(f"Fetching station metadata {args.metadata_id} ...")
            metadata_records = api_get_records(
                api_key=api_key,
                data_id=args.metadata_id,
                limit=args.limit,
                timeout=args.timeout,
                retries=args.retries,
            )
            save_raw_response(
                metadata_path,
                data_id=args.metadata_id,
                year_month=None,
                records=metadata_records,
                raw_format=args.raw_format,
            )

        wide_records: list[dict[str, Any]] = []
        for year_month in month_range(args.start_month, args.end_month):
            cache_path = observation_dir / f"{year_month}.{args.raw_format}"
            resource_id: str | None = None
            dataset_pid: str | None = None
            if historical_dataset is not None:
                dataset_pid, resource_id = find_historical_resource(
                    historical_dataset,
                    data_id=args.data_id,
                    year_month=year_month,
                )
                request_data_id = f"{args.data_id.lower()}-{year_month}"
                request_year_month = None
            else:
                request_data_id = args.data_id
                request_year_month = year_month

            records = (
                None
                if args.force
                else load_cached_records(
                    cache_path,
                    expected_data_id=request_data_id,
                    expected_year_month=year_month,
                    expected_resource_id=resource_id,
                )
            )
            if records is None:
                if historical_dataset is not None:
                    if dataset_pid is None or resource_id is None:
                        raise RuntimeError(
                            f"Historical resource metadata is incomplete for "
                            f"{request_data_id}."
                        )
                    print(
                        f"Downloading historical resource {request_data_id} "
                        f"for {year_month} ..."
                    )
                    records = download_historical_resource(
                        dataset_pid=dataset_pid,
                        resource_id=resource_id,
                        year_month=year_month,
                        timeout=args.timeout,
                        retries=args.retries,
                    )
                else:
                    print(f"Fetching {request_data_id} for {year_month} ...")
                    records = api_get_records(
                        api_key=api_key,
                        data_id=request_data_id,
                        limit=args.limit,
                        timeout=args.timeout,
                        retries=args.retries,
                        year_month=request_year_month,
                        expected_year_month=year_month,
                    )
                save_raw_response(
                    cache_path,
                    data_id=request_data_id,
                    year_month=year_month,
                    resource_id=resource_id,
                    records=records,
                    raw_format=args.raw_format,
                )
            wide_records.extend(records)

        write_csv(processed_dir / f"{args.data_id.lower()}_wide.csv", wide_records)
        hourly_rows = to_hourly_rows(wide_records, station_index(metadata_records))
        hourly_rows.sort(
            key=lambda row: (
                str(row["site_id"]),
                str(row["timestamp_local"]),
                str(row["item_id"]),
            )
        )
        write_hourly_csv(processed_dir / "air_quality_hourly.csv", hourly_rows)
        write_csv(processed_dir / f"{args.metadata_id.lower()}_stations.csv", metadata_records)

        print("\nCollection completed.")
        print(f"  Wide records:   {len(wide_records):,}")
        print(f"  Hourly rows:    {len(hourly_rows):,}")
        print(f"  Raw directory:  {raw_dir.resolve()}")
        print(f"  Hourly CSV:     {(processed_dir / 'air_quality_hourly.csv').resolve()}")
        print(
            "  Next step: run run_preprocess.py with --config to select stations, "
            "recover official annual SO2/PM2.5 observations, then apply linear/IDW repair."
        )
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
