"""redback-jax fit backend for the OSG SkyPortal plugin.

Parallel to ``fiesta_bridge.py``: same SkyPortal payload (photometry + redshift +
free-form ``analysis_parameters``), same return contract — ``{status, message,
source, model_lightcurve, posterior_medians, posterior_samples, n_detections}`` —
so SkyPortal's overlay and the plugin callback handle both backends identically.

Selected per request via ``analysis_parameters.backend = "redback"`` (the wrapper
dispatches). redback-jax and JAX are imported lazily so this module stays
importable in a bare test env (matches fiesta_bridge).

Fit: redback-jax's class-based ``Likelihood`` builds a JIT-compiled multi-band
log-likelihood, sampled by ``_sample_posterior``. redback-jax's own
``run_nested_sampling`` finds the same evidence about ten times slower.
The overlay light curve is built at the posterior medians (concrete values, so a
``PrecomputedSpectraSource`` runs eagerly there).

First increment: Arnett wired end-to-end; other models add a MODELS entry.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

DEFAULTS = {"source": "arnett", "n_particles": 500, "error_budget": 0.05}
_CURVE_NPTS = 100
_CURVE_SAMPLES = 30
_MOVES_PER_STAGE = 10
_MAX_MOVE_STEPS = 200
_DEDUPE_DAYS = 1e-3  # ~86 s: collapse duplicate alert + forced-phot rows
_MAX_UNBINNED_DETS = 200
_BIN_DAYS = 0.5
_MAX_OVERLAY_MAG = 32.0
_MAX_MEDIAN_RESIDUAL = 5.0
# redback/jax_supernovae bandpass registry (register_all_bandpasses). SkyPortal
# filters are mapped onto these; observations in unmappable bands are dropped
# (real sources carry multi-survey photometry with many filter names).
_SUPPORTED = {
    "ztfg",
    "ztfr",
    "c",
    "o",
    "g",
    "r",
    "i",
    "z",
    "H",
    "bessellb",
    "bessellv",
    "bessellr",
    "besselli",
    "bessellux",
}
_BAND_MAP: dict[str, str] = {
    "ztfi": "i",
    "sdssg": "g",
    "sdssr": "r",
    "sdssi": "i",
    "sdssz": "z",
    "sdssu": "bessellux",
    "ps1__g": "g",
    "ps1__r": "r",
    "ps1__i": "i",
    "ps1__z": "z",
    # SkyPortal stores PS1 bands with a "::" separator (ps1::g, ...).
    "ps1::g": "g",
    "ps1::r": "r",
    "ps1::i": "i",
    "ps1::z": "z",
    "atlasc": "c",
    "atlaso": "o",
    # jax-bandflux 1.0.0 (the redback-jax image) has no LSST bandpasses.
    "lsstu": "bessellux",
    "lsstg": "g",
    "lsstr": "r",
    "lssti": "i",
    "lsstz": "z",
}


def _params(payload: dict) -> dict:
    return {**DEFAULTS, **(payload.get("analysis_parameters") or {})}


def _band(filt: str) -> str:
    return _BAND_MAP.get(filt, filt)


# ---------------------------------------------------------------------------
# Model registry. ``model`` is the redback-jax MODEL_REGISTRY name -- a
# ``*_spectra`` model, so the class-based ``Likelihood`` fits in magnitude space
# and the overlay reconstructs band mags from the same model. ``fit_params`` are
# sampled; ``fixed`` are held constant (redshift/lum_dist filled from the
# payload); ``priors`` are Uniform bounds (t0 is data-anchored); ``t0_key`` names
# the epoch param. The overlay is built generically from ``model`` (see
# _build_source), so no per-model builder is needed.
#
# Chosen to complement Fiesta (which has no central-engine or shock-cooling
# models): a millisecond-magnetar engine (SLSN-I), a magnetar+nickel hybrid, and
# early-time shock cooling of extended material.
# ---------------------------------------------------------------------------
def _model_registry() -> dict[str, dict]:
    return {
        "arnett": {
            "model": "arnett_spectra",
            "t0_key": "t0",
            "fit_params": ["f_nickel", "mej", "vej"],
            "fixed": {"temperature_floor": 5000.0, "kappa": 0.07, "kappa_gamma": 0.1},
            "priors": {
                "t0": None,  # data-anchored (min detection mjd - 30 d .. min detection mjd)
                "f_nickel": (0.02, 0.9),  # SNe Ia reach f_Ni ~ 0.5-0.8; 0.4 inflated mej
                "mej": (0.3, 5.0),
                "vej": (3000.0, 25000.0),  # SNe Ia and Ic-BL routinely exceed 12000 km/s
            },
        },
        # p0 = initial spin period (ms), bp = dipole field (1e14 G).
        "magnetar": {
            "model": "magnetar_powered_spectra",
            "t0_key": "t0",
            "fit_params": ["p0", "bp", "mej", "vej"],
            "fixed": {
                "mass_ns": 1.4,
                "theta_pb": 0.785,
                "kappa": 0.2,
                "kappa_gamma": 0.1,
                "temperature_floor": 5000.0,
            },
            "priors": {
                "t0": None,
                "p0": (1.0, 10.0),
                "bp": (0.1, 10.0),
                "mej": (1.0, 50.0),
                "vej": (5000.0, 15000.0),
            },
        },
        "magnetar_nickel": {
            "model": "magnetar_nickel_spectra",
            "t0_key": "t0",
            "fit_params": ["f_nickel", "mej", "p0", "bp", "vej"],
            "fixed": {
                "mass_ns": 1.4,
                "theta_pb": 0.785,
                "kappa": 0.2,
                "kappa_gamma": 0.1,
                "temperature_floor": 5000.0,
            },
            "priors": {
                "t0": None,
                "f_nickel": (0.02, 0.4),
                "mej": (1.0, 50.0),
                "p0": (1.0, 10.0),
                "bp": (0.1, 10.0),
                "vej": (5000.0, 15000.0),
            },
        },
        # log10 of ejecta mass (Msun), progenitor radius (cm), energy (erg).
        "shock_cooling": {
            "model": "shock_cooling_spectra",
            "t0_key": "t0",
            "fit_params": ["log10_mass", "log10_radius", "log10_energy", "vej"],
            "fixed": {
                "nn": 10.0,
                "delta": 1.1,
                "kappa": 0.2,
                "temperature_floor": 5000.0,
            },
            "priors": {
                "t0": None,
                "log10_mass": (-2.0, 1.0),
                "log10_radius": (12.0, 14.0),
                "log10_energy": (49.0, 51.0),
                "vej": (5000.0, 15000.0),
            },
        },
    }


def _dedupe_and_bin(
    rows: list[tuple[float, float, float, str]],
    max_dets: int = _MAX_UNBINNED_DETS,
    bin_days: float = _BIN_DAYS,
) -> list[tuple[float, float, float, str]]:
    """Collapse duplicate alert + forced-phot rows within ~86 s per band
    (keeping the smaller-error point), and inverse-variance bin dense (>200 pt)
    light curves into 0.5 d per-band bins."""
    import math

    deduped: list[tuple[float, float, float, str]] = []
    for row in sorted(rows, key=lambda r: (r[3], r[0])):
        if deduped and deduped[-1][3] == row[3] and abs(row[0] - deduped[-1][0]) <= _DEDUPE_DAYS:
            if row[2] < deduped[-1][2]:
                deduped[-1] = row
        else:
            deduped.append(row)
    if len(deduped) <= max_dets:
        return sorted(deduped, key=lambda r: r[0])

    buckets: dict[tuple[str, int], list[tuple[float, float, float]]] = {}
    for mjd, mag, err, band in deduped:
        buckets.setdefault((band, int(math.floor(mjd / bin_days))), []).append((mjd, mag, err))
    binned: list[tuple[float, float, float, str]] = []
    for (band, _), grp in buckets.items():
        if len(grp) == 1:
            t, m, e = grp[0]
            binned.append((t, m, e, band))
            continue
        ws = [1.0 / (max(e, 1e-4) ** 2) for _, _, e in grp]
        wsum = sum(ws)
        t = sum(ti * w for (ti, _, _), w in zip(grp, ws)) / wsum
        m = sum(mi * w for (_, mi, _), w in zip(grp, ws)) / wsum
        binned.append((t, m, 1.0 / math.sqrt(wsum), band))
    return sorted(binned, key=lambda r: r[0])


def _parse_photometry(payload: dict) -> tuple[list, list, list, list, int, float]:
    """SkyPortal photometry CSV -> flat (times_mjd, mags, magerrs, bands), plus
    (n_detections, min detection mjd). Detections only for now."""
    import numpy as np
    from astropy.table import Table

    table = Table.read(payload["photometry"], format="ascii.csv")
    cols = table.colnames
    NSIGMA = 5.0

    def _snr(row) -> float | None:
        """flux/fluxerr when present, else from magerr (SNR ~= 1.0857/magerr)."""
        if (
            "flux" in cols
            and "fluxerr" in cols
            and not (np.ma.is_masked(row["flux"]) or np.ma.is_masked(row["fluxerr"]))
        ):
            fl, fe = float(row["flux"]), float(row["fluxerr"])
            if np.isfinite(fl) and np.isfinite(fe) and fe > 0:
                return fl / fe
        if not np.ma.is_masked(row["magerr"]):
            me = float(row["magerr"])
            if np.isfinite(me) and me > 0:
                return 1.0857362 / me
        return None

    rows: list[tuple[float, float, float, str]] = []
    for row in table:
        mag, magerr = row["mag"], row["magerr"]
        if np.ma.is_masked(mag) or np.ma.is_masked(magerr):
            continue
        try:
            magf, errf = float(mag), float(magerr)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(magf) and np.isfinite(errf)):
            continue
        # Forced photometry writes a mag for sub-threshold noise; fit detections
        # only (this parser emits no upper limits), so require SNR >= NSIGMA.
        snr = _snr(row)
        if snr is None or snr < NSIGMA:
            continue
        b = _band(str(row["filter"]))
        if b not in _SUPPORTED:  # no bandpass for this filter -> skip
            continue
        rows.append((float(row["mjd"]), magf, errf, b))
    rows = _dedupe_and_bin(rows)
    times = [r[0] for r in rows]
    mags = [r[1] for r in rows]
    errs = [r[2] for r in rows]
    bands = [r[3] for r in rows]
    return times, mags, errs, bands, len(times), (min(times) if times else 0.0)


def _resolve_redshift(payload: dict) -> float | None:
    from astropy.table import Table

    src = payload.get("redshift")
    if src is None:
        return None
    try:
        table = Table.read(src, format="ascii.csv")
    except Exception:  # noqa: BLE001 — a bare value rather than a CSV
        try:
            return float(src)
        except (TypeError, ValueError):
            return None
    if len(table) == 0 or "redshift" not in table.colnames:
        return None
    import numpy as np

    v = table["redshift"][0]
    if np.ma.is_masked(v):
        return None
    try:
        z = float(v)
    except (TypeError, ValueError):
        return None
    return z if z > 0 else None


def count_detections(payload: dict) -> int:
    """Finite detections a redback fit would use — lets the wrapper fail fast."""
    return _parse_photometry(payload)[4]


def _prior_bounds(
    source: str,
    overrides: dict,
    min_mjd: float,
    trigger_time: float | None = None,
    t0_window: float = 1e-3,
) -> dict:
    """Uniform prior bounds per parameter. A known explosion time (MJD) can be
    supplied via ``trigger_time``: the epoch param (``t0_key``) is then pinned to
    a narrow window around it. redback-jax reads t0 from the *sampled* params and
    ignores a fixed one, so we fix it with a near-degenerate prior rather than by
    moving it to fixed_params. An explicit ``prior_ranges`` entry for t0 wins."""
    reg = _model_registry()[source]
    bounds: dict[str, tuple[float, float]] = {}
    for name, b in reg["priors"].items():
        if name in overrides:
            lo, hi = overrides[name]
        elif name == reg["t0_key"] and trigger_time is not None:
            lo, hi = trigger_time - t0_window, trigger_time + t0_window
        elif name == reg["t0_key"] and b is None:
            # Explosion precedes first detection; 30 d covers post-gap peak discoveries.
            lo, hi = min_mjd - 30.0, min_mjd
        else:
            lo, hi = b
        bounds[name] = (float(lo), float(hi))
    return bounds


def _build_source(reg: dict, fixed: dict, medians: dict):
    """Reconstruct the redback-jax spectra source at concrete params. Every
    ``*_spectra`` model returns (time, lambdas, spectra), so one builder covers
    the whole registry: the model's own explicit args (redshift, lum_dist, vej,
    temperature_floor) bind by name and the rest flow through as kwargs."""
    from redback_jax.models import MODEL_REGISTRY
    from redback_jax.sources import PrecomputedSpectraSource

    spectra_fn = MODEL_REGISTRY[reg["model"]]
    model_params = {k: v for k, v in fixed.items() if k not in ("redshift", "lum_dist")}
    model_params.update({p: float(medians[p]) for p in reg["fit_params"]})
    out = spectra_fn(redshift=fixed["redshift"], lum_dist=fixed["lum_dist"], **model_params)
    return PrecomputedSpectraSource(
        phases=out.time,
        wavelengths=out.lambdas,
        flux_grid=out.spectra,
        name=reg["model"],
        version="redback_jax",
    )


def _band_labels(payload: dict) -> dict[str, list[str]]:
    """Map each redback bandpass name back to the original SkyPortal filter
    name(s) present in the payload so overlays keep native keys (e.g. ztfi, lsstg)."""
    from astropy.table import Table

    table = Table.read(payload["photometry"], format="ascii.csv")
    labels: dict[str, list[str]] = {}
    for row in table:
        orig = str(row["filter"])
        mapped = _band(orig)
        if mapped not in _SUPPORTED:
            continue
        lst = labels.setdefault(mapped, [])
        if orig not in lst:
            lst.append(orig)
    return labels


def _model_lightcurve(
    source: str,
    fixed: dict,
    medians: dict,
    unique_bands,
    t_grid_days,
    samples: dict | None = None,
    n_samples: int = _CURVE_SAMPLES,
    mag_max: float = _MAX_OVERLAY_MAG,
    band_labels: dict[str, list[str]] | None = None,
) -> dict:
    """Per-filter median + 16/84 apparent-mag curves over ``t_grid_days`` (source
    days from t0), in the overlay shape {filter: [[mjd, med, lo, hi]]}. Draws up
    to ``n_samples`` posterior realizations when ``samples`` is supplied."""
    import numpy as np

    reg = _model_registry()[source]
    t0_key = reg["t0_key"]
    t0_med = float(medians.get(t0_key, 0.0))
    t_arr = np.asarray(t_grid_days, dtype=float)
    mjd_grid = t_arr + t0_med

    if samples and len(samples.get(t0_key, [])) >= 3:
        n = len(samples[t0_key])
        idx = np.linspace(0, n - 1, min(n_samples, n)).astype(int)
        acc: dict[str, list] = {f: [] for f in unique_bands}
        for i in idx:
            draw = {k: float(np.asarray(v)[i]) for k, v in samples.items()}
            src = _build_source(reg, fixed, draw)
            mjd_i = t_arr + float(draw.get(t0_key, t0_med))
            for filt in unique_bands:
                mags_i = np.asarray(src.bandmag({"amplitude": 1.0}, filt, t_grid_days), dtype=float)
                acc[filt].append(np.interp(mjd_grid, mjd_i, mags_i, left=np.nan, right=np.nan))
        curve: dict[str, list] = {}
        for filt, rows in acc.items():
            A = np.vstack(rows)
            valid = np.any(np.isfinite(A), axis=0)
            if not np.any(valid):
                continue
            A = A[:, valid]
            grid = mjd_grid[valid]
            med = np.nanmedian(A, axis=0)
            lo = np.nanpercentile(A, 16, axis=0)
            hi = np.nanpercentile(A, 84, axis=0)
            pts = [
                [
                    float(grid[i]),
                    float(med[i]),
                    float(min(lo[i], mag_max)),
                    float(min(hi[i], mag_max)),
                ]
                for i in range(len(grid))
                if np.isfinite(med[i]) and med[i] <= mag_max
            ]
            for key in (band_labels or {}).get(filt) or [filt]:
                curve[key] = pts
        return curve

    src = _build_source(reg, fixed, medians)
    curve = {}
    for filt in unique_bands:
        mags = np.asarray(src.bandmag({"amplitude": 1.0}, filt, t_grid_days))
        # Drop non-finite / unphysically faint points so the overlay stays clean.
        pts = [
            [float(m), float(mag), float(mag), float(mag)]
            for m, mag in zip(mjd_grid, mags)
            if np.isfinite(mag) and mag <= mag_max
        ]
        for key in (band_labels or {}).get(filt) or [filt]:
            curve[key] = pts
    return curve


def _fit_quality_error(
    samples: dict,
    times: list[float],
    mags: list[float],
    bands: list[str],
    curve: dict | None,
) -> str | None:
    """Reject collapsed posteriors (p16 == p84 across every parameter) or
    catastrophic magnitude mismatches instead of surfacing broken fits."""
    import numpy as np

    if samples:
        widths = []
        for vals in samples.values():
            arr = np.asarray(vals, dtype=float)
            if len(arr) >= 4:
                p16, p84 = np.nanpercentile(arr, [16, 84])
                widths.append(float(p84 - p16))
        if widths and all(w <= 0.0 for w in widths):
            return "redback fit collapsed onto a single point (degenerate posterior)."

    if curve:
        resids = []
        by_band = {
            f: (np.array([p[0] for p in pts]), np.array([p[1] for p in pts]))
            for f, pts in curve.items()
            if pts
        }
        for t, m, b in zip(times, mags, bands):
            if b not in by_band:
                continue
            ct, cm = by_band[b]
            if ct[0] <= t <= ct[-1]:
                resids.append(abs(float(np.interp(t, ct, cm)) - m))
        if resids and float(np.median(resids)) > _MAX_MEDIAN_RESIDUAL:
            med_r = float(np.median(resids))
            return f"redback fit diverged from photometry (median residual {med_r:.1f} mag)."
    return None


def _sample_posterior(loglike, bounds: dict, n_particles: int, seed: int):
    """Tempered SMC with differential-evolution moves, in logit space where a
    uniform prior is a standard logistic."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    names = list(bounds)
    lows, highs = np.array([bounds[n] for n in names]).T
    ndim = len(names)
    half = max(int(n_particles) // 2, 2 * ndim)
    n = 2 * half
    rng = np.random.default_rng(seed)

    batched = jax.jit(
        jax.vmap(lambda z: loglike(jnp.array(lows + jax.nn.sigmoid(z) * (highs - lows))))
    )

    def log_likelihood(z):
        values = np.asarray(batched(z), dtype=float)
        return np.where(np.isfinite(values), values, -1e30)

    def log_prior(z):
        return -(np.logaddexp(0, z) + np.logaddexp(0, -z)).sum(axis=1)

    def ess(delta, logl):
        w = np.exp(delta * (logl - logl.max()))
        return w.sum() ** 2 / (w**2).sum()

    halves = (slice(0, half), slice(half, n))
    z = rng.logistic(size=(n, ndim))
    logl = np.concatenate([log_likelihood(z[part]) for part in halves])
    temperature, log_evidence, variance, scale = 0.0, 0.0, 0.0, 1.0

    while temperature < 1.0:
        delta = 1.0 - temperature
        if ess(delta, logl) < 0.5 * n:
            low, high = -40.0, np.log(delta)
            for _ in range(40):
                middle = 0.5 * (low + high)
                if ess(np.exp(middle), logl) < 0.5 * n:
                    high = middle
                else:
                    low = middle
            delta = np.exp(low)
            temperature += delta
        else:
            temperature = 1.0
        peak = logl.max()
        weights = np.exp(delta * (logl - peak))
        log_evidence += delta * peak + np.log(weights.mean())
        variance += 1.0 / ess(delta, logl) - 1.0 / n

        cumulative = np.cumsum(weights / weights.sum())
        picks = np.searchsorted(cumulative, (rng.random() + np.arange(n)) / n).clip(0, n - 1)
        rng.shuffle(picks)
        z, logl = z[picks], logl[picks]
        logp = log_prior(z)

        moves = 0.0
        for _ in range(_MAX_MOVE_STEPS):
            accepted = 0.0
            for part, others in (halves, halves[::-1]):
                pool = z[others]
                i = rng.integers(half, size=half)
                j = (i + rng.integers(1, half, size=half)) % half
                gamma = np.where(rng.random(half) < 0.1, 1.0, scale * 2.38 / np.sqrt(2 * ndim))
                jitter = 1e-4 * pool.std(axis=0) * rng.normal(size=(half, ndim))
                proposal = z[part] + gamma[:, None] * (pool[i] - pool[j]) + jitter
                new_logl, new_logp = log_likelihood(proposal), log_prior(proposal)
                log_ratio = temperature * (new_logl - logl[part]) + new_logp - logp[part]
                accept = np.log(rng.random(half)) < log_ratio
                z[part] = np.where(accept[:, None], proposal, z[part])
                logl[part] = np.where(accept, new_logl, logl[part])
                logp[part] = np.where(accept, new_logp, logp[part])
                accepted += 0.5 * accept.mean()
            scale = float(np.clip(scale * np.exp(accepted - 0.25), 0.05, 2.0))
            moves += accepted
            if moves >= _MOVES_PER_STAGE:
                break

    theta = lows + (highs - lows) / (1.0 + np.exp(-z))
    samples = {name: theta[:, k] for k, name in enumerate(names)}
    return samples, float(log_evidence), float(np.sqrt(max(variance, 0.0)))


def run_from_skyportal_inputs(
    payload: dict[str, Any],
    *,
    outdir: Path | None = None,
    resource_id: str = "obj",
    seed: int = 42,
) -> dict[str, Any]:
    """Fit a redback-jax model with tempered SMC. Same return contract as
    fiesta_bridge.run_from_skyportal_inputs."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from redback_jax.inference import Likelihood, Prior, Uniform
    from redback_jax.transient import Transient
    from redback_jax.utils import luminosity_distance_cm

    # Records whether CUDA actually engaged (vs a silent CPU fallback) in the AP
    # .err. Never fatal: a failed CUDA init must fall back to CPU, not crash the fit.
    try:
        backend = jax.default_backend()
        devices = jax.devices()
    except Exception as e:  # noqa: BLE001 — diagnostic only
        backend, devices = "cpu", f"cuda init failed: {e}"
    print(f"redback_bridge: jax backend={backend} devices={devices}", file=sys.stderr)

    params = _params(payload)
    source = str(params["source"])
    if source not in _model_registry():
        return {
            "status": "failure",
            "source": source,
            "message": f"redback backend: unknown model {source!r}",
        }

    if outdir is None:
        outdir = Path(tempfile.mkdtemp(prefix="redback_osg_"))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    times, mags, errs, bands, n_det, min_mjd = _parse_photometry(payload)
    if n_det < 2:
        return {
            "status": "failure",
            "source": source,
            "n_detections": n_det,
            "message": f"Not enough detections to fit (need at least 2, have {n_det}).",
        }

    redshift = _resolve_redshift(payload) or float(params.get("redshift") or 0.0)
    if redshift <= 0:
        return {
            "status": "failure",
            "source": source,
            "n_detections": n_det,
            "message": "redback needs a redshift to set the distance, and the source has none.",
        }
    reg = _model_registry()[source]
    fixed = {**reg["fixed"], **(params.get("fixed_params") or {})}
    fixed["redshift"] = redshift
    fixed["lum_dist"] = float(luminosity_distance_cm(fixed["redshift"]))

    err_floor = float(params.get("error_budget", DEFAULTS["error_budget"]))
    y_err = np.hypot(np.array(errs, dtype=float), err_floor)
    transient = Transient(
        time=np.array(times),
        y=np.array(mags),
        y_err=y_err,
        bands=bands,
        data_mode="magnitude",
        name=str(resource_id),
        redshift=redshift,
    )
    # Honor an explicit explosion/trigger time (MJD) like fiesta does: pin the
    # epoch param to it instead of fitting it (see _prior_bounds).
    tt = params.get("trigger_time")
    try:
        trigger_time = float(tt) if tt is not None and str(tt).strip() != "" else None
    except (TypeError, ValueError):
        trigger_time = None
    t0_window = float(params.get("t0_window", 1e-3))
    bounds = _prior_bounds(
        source, params.get("prior_ranges") or {}, min_mjd, trigger_time, t0_window
    )
    prior = Prior([Uniform(lo, hi, name=n) for n, (lo, hi) in bounds.items()])
    likelihood = Likelihood(
        model=reg["model"],
        transient=transient,
        fixed_params=fixed,
        t0_key=reg["t0_key"],
    )
    samples, log_evidence, log_evidence_error = _sample_posterior(
        likelihood._make_log_likelihood(prior), bounds, int(params["n_particles"]), int(seed)
    )

    medians = {name: float(np.median(values)) for name, values in samples.items()}
    t_grid = jnp.linspace(0.1, 60.0, _CURVE_NPTS)
    unique_bands = list(dict.fromkeys(bands))

    out: dict[str, Any] = {
        "status": "success",
        "message": f"redback fit complete (model={source}, sampler=smc, jax={backend})"
        + (f", T0 fixed to MJD {trigger_time}" if trigger_time is not None else ""),
        "source": source,
        "n_detections": n_det,
        "posterior_medians": medians,
        "log_evidence": log_evidence,
        "log_evidence_error": log_evidence_error,
    }
    labels = _band_labels(payload)
    mag_cap = min(_MAX_OVERLAY_MAG, (max(mags) + 6.0) if mags else _MAX_OVERLAY_MAG)
    try:
        out["model_lightcurve"] = _model_lightcurve(
            source,
            fixed,
            medians,
            unique_bands,
            t_grid,
            samples=samples,
            mag_max=mag_cap,
            band_labels=labels,
        )
    except Exception as e:  # noqa: BLE001 — a fit can succeed even if the overlay fails
        out["model_lightcurve"] = None
        out["message"] += f" (overlay unavailable: {e})"
    fitted_labels = [labels[b][0] for b in bands]
    quality_err = _fit_quality_error(
        samples, times, mags, fitted_labels, out.get("model_lightcurve")
    )
    if quality_err:
        return {
            "status": "failure",
            "source": source,
            "n_detections": n_det,
            "message": quality_err,
        }
    out["posterior_samples"] = {name: values.tolist() for name, values in samples.items()}

    # The wrapper attaches this file as the SkyPortal "results" blob (same
    # contract as fiesta_bridge); without json_result_file the fit's numbers
    # never reach SkyPortal.
    result_file = outdir / "redback_result.json"
    result_file.write_text(
        json.dumps(
            {
                "source": source,
                "medians": medians,
                "log_evidence": out["log_evidence"],
                "log_evidence_error": out["log_evidence_error"],
                "n_detections": n_det,
            }
        )
    )
    out["json_result_file"] = str(result_file)
    return out
