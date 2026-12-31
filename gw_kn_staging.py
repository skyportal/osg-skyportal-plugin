"""Submit-side SkyPortal staging for joint GW + kilonova (gw_kn) OSG jobs.

SkyPortal's standard ``obj`` analysis webhook delivers photometry and redshift
but omits source ``ra``/``dec`` and any linked GCN trigger GPS time. Resolving
those here keeps the UI one-click and the execute node free of SkyPortal calls.

Best-effort and non-fatal: missing SkyPortal credentials or fetch errors leave
``inputs.json`` intact so explicit ``analysis_parameters`` overrides still work.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from typing import Any

import requests

REQUEST_TIMEOUT_S = 20
_GPS_EPOCH = dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)
_GPS_LEAP_SECONDS = 18.0


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "t")


def iso_to_gps(value: Any) -> float | None:
    """Convert an ISO-8601 UTC timestamp (e.g. SkyPortal ``dateobs``) or numeric GPS to float."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    # Python 3.10 fromisoformat only accepts 3 or 6 fractional-second digits.
    text = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1) + "000000")[:6], text, count=1)
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return (parsed - _GPS_EPOCH).total_seconds() + _GPS_LEAP_SECONDS


def _skyportal_client(cfg: dict) -> tuple[str, dict[str, str]] | None:
    sp = cfg.get("skyportal") or {}
    base = str(sp.get("base_url") or "").rstrip("/")
    token = str(sp.get("api_token") or "").strip()
    if not base or not token or token.startswith("replace_with"):
        return None
    return base, {"Authorization": f"token {token}"}


def _fetch_source_meta(
    base_url: str, headers: dict[str, str], resource_id: str
) -> dict[str, Any] | None:
    r = requests.get(
        f"{base_url}/api/sources/{resource_id}",
        headers=headers,
        timeout=REQUEST_TIMEOUT_S,
    )
    r.raise_for_status()
    data = r.json().get("data")
    return data if isinstance(data, dict) else None


def _fetch_gcn_dateobs(base_url: str, headers: dict[str, str], dateobs: str) -> str | None:
    r = requests.get(
        f"{base_url}/api/gcn_event/{dateobs}",
        headers=headers,
        timeout=REQUEST_TIMEOUT_S,
    )
    r.raise_for_status()
    data = r.json().get("data")
    if isinstance(data, dict) and data.get("dateobs"):
        return str(data["dateobs"])
    return None


def _enrich_candidate_entry(
    entry: dict[str, Any],
    base_url: str,
    headers: dict[str, str],
    log=print,
) -> bool:
    """Populate missing ``ra``/``dec``/``redshift`` on a candidate dict from SkyPortal."""
    rid = entry.get("resource_id")
    if not rid:
        return False
    needs_sky = entry.get("ra") is None or entry.get("dec") is None
    needs_z = entry.get("redshift") is None
    if not (needs_sky or needs_z):
        return False
    try:
        src = _fetch_source_meta(base_url, headers, str(rid))
    except Exception as e:  # noqa: BLE001 — non-fatal
        log(f"gw_kn staging: source lookup failed for {rid}: {e!r}")
        return False
    if not src:
        return False
    changed = False
    if entry.get("ra") is None and src.get("ra") is not None:
        entry["ra"] = float(src["ra"])
        changed = True
    if entry.get("dec") is None and src.get("dec") is not None:
        entry["dec"] = float(src["dec"])
        changed = True
    if entry.get("redshift") is None and src.get("redshift") is not None:
        try:
            z = float(src["redshift"])
            if z == z and z > 0:
                entry["redshift"] = z
                changed = True
        except (TypeError, ValueError):
            pass
    return changed


def stage(cfg: dict, inputs: dict, job_dir: Path, log=print) -> list[Path]:
    """Resolve missing source ``ra``/``dec`` and ``gcn_dateobs`` -> GPS into ``inputs.json``."""
    params = inputs.setdefault("analysis_parameters", {})
    if _as_bool(params.get("dry_run"), False) or not _as_bool(
        params.get("stage_from_skyportal"), True
    ):
        return []

    gcn = inputs.get("gcn_event") or {}
    changed = False

    # Resolve gcn_dateobs -> trigger_time (GPS) locally before any network call.
    gcn_dateobs = params.get("gcn_dateobs") or gcn.get("dateobs")
    if params.get("trigger_time") is None and gcn.get("gps") is None and gcn_dateobs:
        gps = iso_to_gps(gcn_dateobs)
        if gps is not None:
            params["trigger_time"] = gps
            params["time_format"] = "gps"
            changed = True

    client = _skyportal_client(cfg)
    if client is not None:
        base_url, headers = client
        # Confirm/resolve gcn_dateobs via SkyPortal if still missing trigger_time.
        if params.get("trigger_time") is None and gcn.get("gps") is None and gcn_dateobs:
            try:
                resolved_iso = _fetch_gcn_dateobs(base_url, headers, str(gcn_dateobs))
                gps = iso_to_gps(resolved_iso)
                if gps is not None:
                    params["trigger_time"] = gps
                    params["time_format"] = "gps"
                    changed = True
            except Exception as e:  # noqa: BLE001 — non-fatal
                log(f"gw_kn staging: GCN lookup failed for {gcn_dateobs}: {e!r}")

        # Single-candidate sky coords / redshift from /api/sources/<resource_id>.
        rid = inputs.get("resource_id")
        needs_sky = (
            params.get("ra") is None
            and inputs.get("ra") is None
            and gcn.get("ra") is None
            and params.get("event_name") is None
        ) or (
            params.get("dec") is None
            and inputs.get("dec") is None
            and gcn.get("dec") is None
            and params.get("event_name") is None
        )
        needs_z = params.get("redshift") is None and not inputs.get("redshift")
        if rid and (needs_sky or needs_z):
            try:
                src = _fetch_source_meta(base_url, headers, str(rid))
            except Exception as e:  # noqa: BLE001 — non-fatal
                log(f"gw_kn staging: source lookup failed for {rid}: {e!r}")
                src = None
            if src:
                if (
                    params.get("ra") is None
                    and inputs.get("ra") is None
                    and src.get("ra") is not None
                ):
                    params["ra"] = float(src["ra"])
                    changed = True
                if (
                    params.get("dec") is None
                    and inputs.get("dec") is None
                    and src.get("dec") is not None
                ):
                    params["dec"] = float(src["dec"])
                    changed = True
                if needs_z and src.get("redshift") is not None:
                    try:
                        z = float(src["redshift"])
                        if z == z and z > 0:
                            params["redshift"] = z
                            changed = True
                    except (TypeError, ValueError):
                        pass

        # Multi-candidate batch: enrich any candidate missing ra/dec/redshift.
        candidates = inputs.get("candidates")
        if isinstance(candidates, list):
            for cand in candidates:
                if isinstance(cand, dict) and _enrich_candidate_entry(
                    cand, base_url, headers, log=log
                ):
                    changed = True

    if changed:
        job_dir = Path(job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "inputs.json").write_text(json.dumps(inputs))
        log(
            f"gw_kn staging: enriched inputs.json "
            f"(ra={params.get('ra')}, trigger_time={params.get('trigger_time')})"
        )

    return []
