"""Roman WFI prism and grism spectra for a source, extracted with roman-slitless.

The worker reads the L2 exposures straight from MAST with ranged GETs (about
40 MB of each 200 MB file) and queries Gaia, 2MASS and the Legacy Surveys, so
nothing is staged on the plugin host. The CRDS reference tables are baked into
the image.

Exposures are combined per element and per visit, not across visits: a
supernova changes between epochs, so each visit gives its own spectrum.
A visit whose light the host model could have left is reported as not detected
and kept out of ``spectra``, which the caller posts.

Only ``insufficient_data_reason`` runs on the plugin host, where roman-slitless
is not installed; it needs requests and astropy alone.
"""

from __future__ import annotations

import math
from pathlib import Path

ELEMENTS = ("PRISM", "GRISM")
TAP_URL = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"

NO_COVERAGE = "No Roman WFI prism or grism exposure at MAST covers this position"

# Each full-width cutout holds 60-90 MB in memory while the frames reduce.
DEFAULT_MAX_FRAMES = 24
# Dithers within a visit are minutes apart; repeat visits are days apart.
DEFAULT_EPOCH_GAP_DAYS = 1.0
DEFAULT_BIN_NM = 25.0
MAX_PLOTS = 8
# Images for the host's profile: Roman's own where they exist, else Legacy Surveys (auto).
HOST_MODELS = ("auto", "roman", "legacy")


def source_position(payload: dict) -> tuple[float | None, float | None]:
    """The source's position from `obj`, else from explicit ra/dec parameters."""
    obj = payload.get("obj") or {}
    ra, dec = obj.get("ra"), obj.get("dec")
    if ra is None or dec is None:
        params = payload.get("analysis_parameters") or {}
        ra, dec = params.get("ra"), params.get("dec")
    try:
        ra, dec = float(ra), float(dec)
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(ra) and math.isfinite(dec) and -90 <= dec <= 90):
        return None, None
    return ra % 360, dec


def _list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = value.replace(";", ",").split(",")
    return [str(v).strip() for v in value if str(v).strip()]


def _number(value, default, cast=float):
    try:
        out = cast(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def parse_params(payload: dict) -> dict:
    """Request parameters with defaults; unknown elements are dropped."""
    params = payload.get("analysis_parameters") or {}
    elements = [e.upper() for e in _list(params.get("elements"))] or list(ELEMENTS)
    if "BOTH" in elements or "ALL" in elements:
        elements = list(ELEMENTS)
    host = str(params.get("host_model", "auto")).strip().lower()
    if host in ("", "none", "false", "no"):
        host = None
    elif host not in HOST_MODELS:
        host = "auto"
    trace_shift = params.get("trace_shift")
    return {
        "elements": [e for e in ELEMENTS if e in elements],
        "obs_ids": _list(params.get("obs_ids")),
        "host": host,
        "bin_nm": _number(params.get("bin_nm"), DEFAULT_BIN_NM),
        "max_frames": max(1, _number(params.get("max_frames"), DEFAULT_MAX_FRAMES, int)),
        "epoch_gap_days": _number(params.get("epoch_gap_days"), DEFAULT_EPOCH_GAP_DAYS),
        "trace_shift": None if trace_shift in (None, "") else _number(trace_shift, None),
    }


def _inside(vertices, ra: float, dec: float) -> bool:
    """Point-in-polygon in the tangent plane at (ra, dec)."""
    c = math.cos(math.radians(dec))
    xy = [(((v_ra - ra + 180) % 360 - 180) * c, v_dec - dec) for v_ra, v_dec in vertices]
    inside = False
    for i, (xi, yi) in enumerate(xy):
        xj, yj = xy[i - 1]
        if (yi > 0) != (yj > 0) and xi - yi * (xj - xi) / (yj - yi) > 0:
            inside = not inside
    return inside


def _vertices(s_region: str) -> list[tuple[float, float]]:
    vals = [float(v) for v in s_region.replace("POLYGON", "").replace("ICRS", "").split()]
    return list(zip(vals[0::2], vals[1::2]))


def ra_ranges(ra: float, dec: float, r_deg: float) -> list[tuple[float, float]]:
    """The right ascensions within r_deg of the position, in two ranges when they cross 0."""
    half = r_deg / max(math.cos(math.radians(dec)), 1e-3)
    ranges = [(c - half, c + half) for c in (ra - 360, ra, ra + 360)]
    return [(low, high) for low, high in ranges if high >= 0 and low <= 360]


def covering_exposures(
    ra: float, dec: float, elements=ELEMENTS, timeout: float = 10.0
) -> list[str]:
    """obs_ids of the L2 slitless exposures whose footprint contains (ra, dec)."""
    import io
    import warnings

    import requests
    from astropy.io.votable import parse_single_table

    # A detector's corners are 0.09 deg from its centre.
    r_deg = 0.12
    found = []
    for low, high in ra_ranges(ra, dec, r_deg):
        # Naming filters in the query can run it into the service's time limit.
        query = (
            "SELECT obs_id, filters, s_region FROM dbo.ObsPointing "
            "WHERE obs_collection = 'ROMAN' AND calib_level = 2 "
            f"AND s_dec BETWEEN {dec - r_deg} AND {dec + r_deg} "
            f"AND s_ra BETWEEN {low} AND {high}"
        )
        response = requests.post(
            TAP_URL, data={"LANG": "ADQL", "MAXREC": "500000", "QUERY": query}, timeout=timeout
        )
        response.raise_for_status()
        # MAST's non-standard units would log a warning on every call.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            table = parse_single_table(io.BytesIO(response.content), verify="ignore").to_table()
        found += [
            str(row["obs_id"])
            for row in table
            if str(row["filters"]) in elements and _inside(_vertices(str(row["s_region"])), ra, dec)
        ]
    return found


def insufficient_data_reason(inputs: dict, timeout: float = 10.0) -> str | None:
    """Refuse a request with no position or no Roman coverage; None if MAST can't say."""
    ra, dec = source_position(inputs)
    if ra is None:
        return "No source position in the request"
    params = parse_params(inputs)
    if not params["elements"]:
        return "elements must name PRISM, GRISM or both"
    if params["obs_ids"]:
        return None
    try:
        found = covering_exposures(ra, dec, params["elements"], timeout=timeout)
    except Exception:  # noqa: BLE001 -- a slow or failing MAST leaves the check to the job
        return None
    return None if found else NO_COVERAGE


def select_exposures(
    exposures: list[dict], obs_ids, max_frames: int
) -> tuple[list[str], list[str]]:
    """The newest `max_frames` exposures per element, and the ones left out.

    `exposures` are rows of the table roman_slitless.mast.find_exposures returns.
    """
    by_element: dict[str, list[str]] = {}
    for row in sorted(exposures, key=lambda r: r["t_min"]):
        if not obs_ids or row["obs_id"] in obs_ids:
            by_element.setdefault(row["filters"], []).append(row["obs_id"])
    keep, skipped = [], []
    for names in by_element.values():
        keep += names[-max_frames:]
        skipped += names[:-max_frames]
    return keep, skipped


def group_epochs(frames, gap_days: float) -> list[tuple[str, list]]:
    """Frames split by element, then wherever consecutive exposures are over `gap_days` apart."""
    groups = []
    for element in sorted({f.meta["element"] for f in frames}):
        current, last = [], None
        for frame in sorted(
            (f for f in frames if f.meta["element"] == element),
            key=lambda f: f.meta.get("mjd_mid") or 0,
        ):
            mjd = frame.meta.get("mjd_mid") or 0
            if current and last is not None and mjd - last > gap_days:
                groups.append((element, current))
                current = []
            current.append(frame)
            last = mjd
        if current:
            groups.append((element, current))
    return groups


def _round(value, digits):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return round(value, digits) if math.isfinite(value) else None


def _median_mag(mags) -> float | None:
    finite = sorted(m for m in mags if m is not None and math.isfinite(m))
    if not finite:
        return None
    mid = len(finite) // 2
    value = finite[mid] if len(finite) % 2 else (finite[mid - 1] + finite[mid]) / 2
    return round(value, 3)


def host_model(choice: str | None) -> str | None:
    """`choice`, or "legacy" when the image's roman-slitless has no Roman host profiles."""
    import roman_slitless.host as host

    return choice if choice is None or hasattr(host, "roman_images") else "legacy"


def visit_detection(frames: list) -> tuple[float | None, bool]:
    """The visit's detection and whether it is enough to post; older images do not measure it."""
    from roman_slitless import pipeline

    if not hasattr(pipeline, "detection"):
        return None, True
    value = float(pipeline.detection(frames))
    if not math.isfinite(value):
        return None, True
    return round(value, 1), value >= pipeline.MIN_DETECTION


def epoch_spectrum(element: str, frames: list, bin_nm: float, obj_id: str) -> tuple[dict, object]:
    """One visit's combined spectrum as a SkyPortal /api/spectra body, plus the binned table."""
    import numpy as np
    from roman_slitless.skyportal import spectrum_payload
    from roman_slitless.spectrum import combine, default_bins

    combined = combine(frames, default_bins(element, bin_nm))
    # No instrument here: SkyPortal instrument ids differ per instance.
    payload = spectrum_payload(obj_id, combined, frames, instrument_id=0)
    payload.pop("instrument_id", None)
    payload.pop("group_ids", None)
    good = combined[np.isfinite(combined.flam) & (combined.flam_err > 0)]
    mjds = [f.meta["mjd_mid"] for f in frames if f.meta.get("mjd_mid")]
    payload["summary"] = {
        "element": element,
        "mjd": _round(np.mean(mjds), 4) if mjds else None,
        "nframes": len(frames),
        "obs_ids": [f.meta.get("obs_id") for f in frames],
        # From each exposure's unbinned rows: the binned spectrum stops short of the band edges.
        "synth_J_AB": _median_mag([f.synth_mag("J") for f in frames]),
        "synth_H_AB": _median_mag([f.synth_mag("H") for f in frames]),
        "median_snr_per_bin": _round(np.median(good.flam / good.flam_err), 2)
        if len(good)
        else None,
        "flux_tie": sorted({(f.meta.get("tie") or {}).get("source", "") for f in frames} - {""}),
    }
    return payload, combined


def _annotations(spectra: list[dict], failed: dict) -> dict:
    """Headline numbers from the latest visit in each element."""
    out = {}
    for element in ELEMENTS:
        latest = [s["summary"] for s in spectra if s["summary"]["element"] == element]
        if not latest:
            continue
        s = max(latest, key=lambda x: x["mjd"] or 0)
        key = f"roman_{element.lower()}"
        out[f"{key}_mjd"] = s["mjd"]
        out[f"{key}_nframes"] = s["nframes"]
        out[f"{key}_J_AB"] = s["synth_J_AB"]
        out[f"{key}_H_AB"] = s["synth_H_AB"]
        out[f"{key}_snr_per_bin"] = s["median_snr_per_bin"]
        out[f"{key}_epochs"] = len(latest)
    if failed:
        out["roman_slitless_failed_exposures"] = len(failed)
    return {k: v for k, v in out.items() if v is not None}


def run_from_skyportal_inputs(payload: dict, resource_id: str = "obj", work_dir: str = ".") -> dict:
    """Find, extract and combine every Roman slitless exposure of the source."""
    import os

    from roman_slitless.mast import find_exposures
    from roman_slitless.pipeline import TargetResult, reduce_target
    from roman_slitless.plot import quicklook
    from roman_slitless.skyportal import analysis_results, jsonable

    work = Path(work_dir)
    ra, dec = source_position(payload)
    if ra is None:
        return {"status": "failure", "message": "No source position in the request"}
    params = parse_params(payload)
    if not params["elements"]:
        return {"status": "failure", "message": "elements must name PRISM, GRISM or both"}

    exposures = find_exposures(ra, dec, elements=tuple(params["elements"]), calib_level=2)
    if hasattr(exposures, "to_dict"):
        exposures = exposures.to_dict("records")
    if not exposures:
        return {"status": "failure", "message": NO_COVERAGE}
    selected, skipped = select_exposures(exposures, params["obs_ids"], params["max_frames"])
    if not selected:
        return {
            "status": "failure",
            "message": "None of the requested obs_ids covers this position",
        }

    # Cutout reads are I/O bound, so a few more threads than cores is fine.
    workers = max(2, 2 * int(os.environ.get("OSG_NUM_CPUS") or 1))
    result = reduce_target(
        ra,
        dec,
        elements=params["elements"],
        obs_ids=selected,
        host=host_model(params["host"]),
        bin_nm=params["bin_nm"],
        workers=min(workers, 8),
        trace_shift=params["trace_shift"],
    )
    if not result.frames:
        reasons = "; ".join(f"{k}: {v}" for k, v in list(result.failed.items())[:5])
        return {
            "status": "failure",
            "message": f"No exposure could be extracted ({len(selected)} tried). {reasons}".strip(),
        }

    visits, undetected = [], []
    for element, frames in group_epochs(result.frames, params["epoch_gap_days"]):
        spectrum, combined = epoch_spectrum(element, frames, params["bin_nm"], resource_id)
        value, detected = visit_detection(frames)
        spectrum["summary"]["detection"] = value
        if not detected:
            undetected.append(spectrum)
            for f in frames:
                result.failed[f.meta.get("obs_id")] = f"extract: target not detected ({value})"
        visits.append((element, frames, spectrum, combined, detected))
    spectra = [v[2] for v in visits if v[4]]

    plot_files = []
    # Plots pair with `spectra` in order; with nothing detected they show what was extracted.
    for number, (element, frames, spectrum, combined, _) in enumerate(
        [v for v in visits if v[4] or not spectra][:MAX_PLOTS], start=1
    ):
        s = spectrum["summary"]
        path = work / f"roman_{element.lower()}_{number:02d}.png"
        title = f"{resource_id}  Roman {element.lower()}  MJD {s['mjd']:.2f}  ({s['nframes']} exp.)"
        try:
            quicklook(
                TargetResult(ra, dec, frames=frames, combined={element: combined}),
                path,
                title=title,
                bin_nm=params["bin_nm"],
            )
            plot_files.append(str(path))
        except Exception:  # noqa: BLE001 -- a failed plot must not lose the spectrum
            pass

    summary = analysis_results(result)["results"]
    summary.update(
        obj_id=resource_id,
        spectra=spectra,
        undetected=undetected,
        skipped_exposures=skipped,
        frames=jsonable([f.meta for f in result.frames]),
    )
    n_el = len({s["summary"]["element"] for s in spectra})
    message = (
        f"Extracted {len(result.frames)} of {len(selected)} Roman exposure(s) into "
        f"{len(spectra)} spectrum(a) over {n_el} element(s)"
    )
    if undetected:
        message += f"; {len(undetected)} visit(s) without a detection"
    n_failed = len(result.failed) - sum(s["summary"]["nframes"] for s in undetected)
    if n_failed:
        message += f"; {n_failed} failed"
    if skipped:
        message += f"; {len(skipped)} older exposure(s) over max_frames skipped"
    return {
        "status": "success",
        "message": message,
        "results": jsonable(summary),
        "plot_files": plot_files,
        "annotations": _annotations(spectra, result.failed),
    }
