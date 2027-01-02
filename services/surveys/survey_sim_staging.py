"""Stage SkyPortal GCN skymaps and observations for survey-sim OSG jobs.

The survey-sim container ships only numpy/pyyaml/huggingface_hub (no astropy or
ligo.skymap) and execute nodes cannot reach SkyPortal. Rasterizing the skymap
and fetching observations here keeps the worker self-contained.

Best-effort and non-fatal: missing SkyPortal config, standalone runs, or fetch
errors return [] so the job can still run from analysis_parameters overrides.
"""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests

# Must match survey_sim_bridge constants (kept local to avoid importing the bridge).
SKYMAP_FILE = "survey_sim_skymap.npz"
OBSERVATIONS_FILE = "survey_sim_observations.json"

DEFAULT_SKYMAP_NSIDE = 128
DEFAULT_WINDOW_DAYS = 3.0
DEFAULT_CUMPROB = 0.95
DEFAULT_MAX_OBSERVATIONS = 50000
DEFAULT_DEPTH = 20.5
REQUEST_TIMEOUT_S = 60

# Approximate rectangular half-widths (hw_ra, hw_dec in deg) for common survey
# instruments; overridden by explicit analysis_parameters hw_ra / hw_dec.
INSTRUMENT_FOV_HALF_WIDTHS: dict[str, tuple[float, float]] = {
    "ztf": (3.43, 3.43),
    "rubin": (1.75, 1.75),
    "lsst": (1.75, 1.75),
    "decam": (1.10, 1.10),
    "winter": (0.50, 0.50),
    "goto": (2.20, 2.20),
    "blackgem": (0.82, 0.82),
    "atlas": (2.70, 2.70),
}

_BAND_ALIASES = {
    "ztfg": "g",
    "ztfr": "r",
    "ztfi": "i",
    "sdssu": "u",
    "sdssg": "g",
    "sdssr": "r",
    "sdssi": "i",
    "sdssz": "z",
    "lsstu": "u",
    "lsstg": "g",
    "lsstr": "r",
    "lssti": "i",
    "lsstz": "z",
    "lssty": "y",
    "desg": "g",
    "desr": "r",
    "desi": "i",
    "desz": "z",
    "ps1g": "g",
    "ps1r": "r",
    "ps1i": "i",
    "ps1z": "z",
    "ps1y": "y",
    "argus_g": "g",
    "argus_r": "r",
}

_MJD_EPOCH = dt.datetime(1858, 11, 17, tzinfo=dt.timezone.utc)


def iso_to_mjd(value: Any) -> float | None:
    """Convert an ISO-8601 timestamp or numeric MJD to float MJD."""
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
    parsed = dt.datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return (parsed - _MJD_EPOCH).total_seconds() / 86400.0


def normalize_band(filt: Any) -> str:
    """Map SkyPortal / survey filter strings to short survey-sim band names."""
    if not filt:
        return "r"
    raw = str(filt).strip()
    return _BAND_ALIASES.get(raw.lower(), raw)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "t")


def _skyportal_client(cfg: dict) -> tuple[str, dict[str, str]] | None:
    sp = cfg.get("skyportal") or {}
    base = str(sp.get("base_url") or "").rstrip("/")
    token = str(sp.get("api_token") or "").strip()
    if not base or not token or token.startswith("replace_with"):
        return None
    return base, {"Authorization": f"token {token}"}


def normalize_observation(row: dict, default_depth: float = DEFAULT_DEPTH) -> dict | None:
    """Convert a SkyPortal ExecutedObservation or PlannedObservation dict."""
    field = row.get("field") if isinstance(row.get("field"), dict) else {}
    ra = row.get("ra", field.get("ra"))
    dec = row.get("dec", field.get("dec"))
    mjd = iso_to_mjd(row.get("mjd", row.get("obstime")))
    if ra is None or dec is None or mjd is None:
        return None
    depth = row.get("five_sigma_depth", row.get("limmag"))
    if depth is None:
        depth = default_depth
    return {
        "ra": float(ra),
        "dec": float(dec),
        "mjd": float(mjd),
        "band": normalize_band(row.get("band", row.get("filt"))),
        "five_sigma_depth": float(depth),
        "seeing_fwhm": float(row.get("seeing_fwhm", row.get("seeing") or 1.5)),
        "exposure_time": float(row.get("exposure_time") or 30.0),
        "airmass": float(row.get("airmass") or 1.2),
        "sky_brightness": float(row.get("sky_brightness") or 21.0),
        "night": int(row.get("night", int(mjd))),
    }


def rasterize_fits_skymap(fits_bytes: bytes, nside: int = DEFAULT_SKYMAP_NSIDE) -> dict[str, Any]:
    """Rasterize a multi-order or flat HEALPix FITS skymap to nested arrays."""
    import numpy as np

    nside = int(nside)
    if nside <= 0 or (nside & (nside - 1)) != 0:
        raise ValueError(f"skymap_nside must be a power of 2, got {nside}")

    try:
        from ligo.skymap.bayestar import rasterize
        from ligo.skymap.io import read_sky_map
    except ImportError:
        rasterize = None

    if rasterize is not None:
        moc = read_sky_map(io.BytesIO(fits_bytes), moc=True)
        table = rasterize(moc, order=int(np.log2(nside)))
        out: dict[str, Any] = {
            "nside": np.int64(nside),
            "prob": np.asarray(table["PROB"], dtype=np.float64),
        }
        for key in ("DISTMU", "DISTSIGMA", "DISTNORM"):
            if key in table.colnames:
                out[key.lower()] = np.asarray(table[key], dtype=np.float64)
        return out

    # Fallback for environments with astropy only (flat HEALPix FITS skymaps).
    from astropy.io import fits

    with fits.open(io.BytesIO(fits_bytes)) as hdul:
        hdu = next((h for h in hdul[1:] if getattr(h, "data", None) is not None), None)
        if hdu is None:
            raise ValueError("FITS skymap has no table HDU")
        data = hdu.data
        cols = {c.upper(): c for c in data.names}
        if "UNIQ" in cols:
            raise RuntimeError("multi-order skymap requires ligo.skymap to rasterize")
        if "PROB" not in cols and "PROBABILITY" in cols:
            cols["PROB"] = cols["PROBABILITY"]
        if "PROB" not in cols:
            raise ValueError(f"skymap FITS missing PROB column: {data.names}")
        prob = np.asarray(data[cols["PROB"]], dtype=np.float64).ravel()
        file_nside = int(round((prob.size / 12) ** 0.5))
        ordering = str(hdu.header.get("ORDERING", "NESTED")).strip().upper()
        if ordering == "RING":
            import healpy as hp

            prob = hp.reorder(prob, r2n=True)
        out = {"nside": np.int64(file_nside), "prob": prob}
        for key in ("DISTMU", "DISTSIGMA", "DISTNORM"):
            if key in cols:
                arr = np.asarray(data[cols[key]], dtype=np.float64).ravel()
                if ordering == "RING":
                    import healpy as hp

                    arr = hp.reorder(arr, r2n=True)
                out[key.lower()] = arr
        return out


def _stage_skymap(
    base_url: str,
    headers: dict[str, str],
    skymap_url: str,
    job_dir: Path,
    nside: int,
    log=print,
) -> Path | None:
    import numpy as np

    url = skymap_url if skymap_url.startswith(("http://", "https://")) else base_url + skymap_url
    if urlsplit(url).netloc.lower() != urlsplit(base_url).netloc.lower():
        raise ValueError(f"refusing skymap_url {url!r}: host is not the SkyPortal host")
    resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_S)
    resp.raise_for_status()
    arrays = rasterize_fits_skymap(resp.content, nside=nside)
    out = job_dir / SKYMAP_FILE
    np.savez_compressed(out, **arrays)
    log(
        f"survey_sim staging: staged skymap (nside={int(arrays['nside'])}, "
        f"3d={'distmu' in arrays}) -> {out.name}"
    )
    return out


def _fetch_observation_plan(
    base_url: str,
    headers: dict[str, str],
    plan_id: int | str,
    default_depth: float,
) -> tuple[list[dict], str | None]:
    resp = requests.get(
        f"{base_url}/api/observation_plan/{plan_id}",
        params={"includePlannedObservations": True},
        headers=headers,
        timeout=REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    data = resp.json().get("data") or {}
    plans = data.get("observation_plans") or []
    planned = [row for plan in plans for row in plan.get("planned_observations") or []]
    instrument = ((plans[0].get("instrument") if plans else None) or {}).get("name") or (
        (data.get("allocation") or {}).get("instrument") or {}
    ).get("name")
    obs = []
    for row in planned:
        norm = normalize_observation(row, default_depth=default_depth)
        if norm is not None:
            obs.append(norm)
    return obs, instrument


def _fetch_executed_observations(
    base_url: str,
    headers: dict[str, str],
    gcn: dict,
    params: dict,
) -> tuple[list[dict], str | None]:
    dateobs = gcn.get("dateobs") or params.get("start_date")
    if not dateobs:
        return [], None

    start_offset = float(params.get("start_offset_days") or 0.0)
    window_days = float(params.get("window_days") or DEFAULT_WINDOW_DAYS)
    start_dt = dt.datetime.fromisoformat(str(dateobs).replace("Z", "+00:00"))
    start_iso = (start_dt + dt.timedelta(days=start_offset)).isoformat()
    end_iso = (
        str(params["end_date"])
        if params.get("end_date")
        else (start_dt + dt.timedelta(days=start_offset + window_days)).isoformat()
    )

    query: dict[str, Any] = {
        "startDate": start_iso,
        "endDate": end_iso,
        "observationStatus": str(params.get("observation_status") or "executed"),
        "numPerPage": 1000,
        "sortBy": "obstime",
    }
    instrument_name = params.get("instrument_name") or params.get("instrument")
    if instrument_name:
        query["instrumentName"] = str(instrument_name)
    if params.get("telescope_name"):
        query["telescopeName"] = str(params["telescope_name"])
    if gcn.get("dateobs") and gcn.get("localization_name"):
        query["localizationDateobs"] = str(gcn["dateobs"])
        query["localizationName"] = str(gcn["localization_name"])
        query["localizationCumprob"] = float(params.get("localization_cumprob") or DEFAULT_CUMPROB)

    default_depth = float(params.get("default_depth") or DEFAULT_DEPTH)
    max_obs = int(params.get("max_observations") or DEFAULT_MAX_OBSERVATIONS)
    collected: list[dict] = []
    page = 1
    while len(collected) < max_obs:
        query["pageNumber"] = page
        resp = requests.get(
            f"{base_url}/api/observation",
            params=query,
            headers=headers,
            timeout=REQUEST_TIMEOUT_S,
        )
        resp.raise_for_status()
        payload = resp.json().get("data") or {}
        rows = payload.get("observations") if isinstance(payload, dict) else payload
        if not rows:
            break
        for row in rows:
            norm = normalize_observation(row, default_depth=default_depth)
            if norm is not None:
                collected.append(norm)
                if len(collected) >= max_obs:
                    break
        if len(rows) < query["numPerPage"]:
            break
        page += 1
    return collected, str(instrument_name) if instrument_name else None


def fov_half_widths(instrument: str | None) -> tuple[float, float] | None:
    if not instrument:
        return None
    key = instrument.strip().lower()
    for name, dims in INSTRUMENT_FOV_HALF_WIDTHS.items():
        if name in key:
            return dims
    return None


def stage(cfg: dict, inputs: dict, job_dir: Path, log=print) -> list[Path]:
    """Stage SkyPortal skymap and observations into job_dir when applicable."""
    params = inputs.get("analysis_parameters") or {}
    if _as_bool(params.get("dry_run"), False) or not _as_bool(
        params.get("stage_from_skyportal"), True
    ):
        return []

    gcn = inputs.get("gcn_event") or {}
    plan_id = params.get("observation_plan_id")
    skymap_url = params.get("skymap_url") or gcn.get("skymap_url")
    wants_obs = bool(
        (gcn or plan_id or _as_bool(params.get("stage_observations"), False))
        and not params.get("observations")
        and not params.get("survey")
    )
    wants_skymap = bool(skymap_url and not params.get("skymap"))
    if not (wants_obs or wants_skymap):
        return []

    client = _skyportal_client(cfg)
    if client is None:
        log("survey_sim staging: skyportal base_url/api_token not configured; skipping staging")
        return []

    base_url, headers = client
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    staged: list[Path] = []

    if wants_skymap:
        try:
            nside = int(params.get("skymap_nside") or DEFAULT_SKYMAP_NSIDE)
            p = _stage_skymap(base_url, headers, str(skymap_url), job_dir, nside, log=log)
            if p is not None:
                staged.append(p)
        except Exception as e:  # noqa: BLE001 — non-fatal; worker runs with what arrived
            log(f"survey_sim staging: skymap fetch/rasterize failed: {e!r}")

    if wants_obs:
        try:
            default_depth = float(params.get("default_depth") or DEFAULT_DEPTH)
            if plan_id:
                obs, instrument = _fetch_observation_plan(base_url, headers, plan_id, default_depth)
            else:
                obs, instrument = _fetch_executed_observations(base_url, headers, gcn, params)
            if obs:
                bundle: dict[str, Any] = {"observations": obs}
                if instrument:
                    bundle["instrument"] = instrument
                dims = fov_half_widths(instrument)
                if dims:
                    bundle["hw_ra"], bundle["hw_dec"] = dims
                out = job_dir / OBSERVATIONS_FILE
                out.write_text(json.dumps(bundle))
                log(f"survey_sim staging: staged {len(obs)} observations -> {out.name}")
                staged.append(out)
            else:
                log("survey_sim staging: no matching observations returned by SkyPortal")
        except Exception as e:  # noqa: BLE001 — non-fatal; worker may still run coverage/fallback
            log(f"survey_sim staging: observation fetch failed: {e!r}")

    return staged
