"""
SkyPortal-AnalysisService → Fiesta bridge (pure Fiesta, no NMMA).

Takes a SkyPortal analysis payload (photometry + redshift + free-form
``analysis_parameters``), fits a Fiesta model — a surrogate (Bu2025_MLP, ...) or
an analytic model (AfterglowModel, ArnettModel, ...) — with Fiesta's native JAX
sampler (default ``blackjax-smc``), and returns a result dict including a
per-filter ``model_lightcurve`` for overlaying the fit on SkyPortal's photometry
plot. Runs inside the fiesta runtime image on an OSG worker.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

# numpy + astropy are imported lazily inside the functions that use them: this
# module is shipped to (and only runs in) the fiesta image, but the plugin's
# tests import it in a lightweight env without those deps.

# Defaults, overridable per-call via ``analysis_parameters`` in the payload.
DEFAULTS = {
    "source": "Bu2025_MLP",
    "sampler": "blackjax-smc",
    "tmin": 0.1,
    "tmax": 30.0,
    "t0_offset": 2.0,
}


def _params(payload: dict) -> dict:
    return {**DEFAULTS, **(payload.get("analysis_parameters") or {})}


def _resolve_redshift(payload: dict) -> float | None:
    src = payload.get("redshift")
    if src is None:
        return None
    from astropy.table import Table

    try:
        table = Table.read(src, format="ascii.csv")
    except Exception:  # noqa: BLE001 — bare scalar or empty string rather than CSV
        try:
            value = float(src)
        except (TypeError, ValueError):
            return None
        return None if value != value else value
    if len(table) == 0 or "redshift" not in table.colnames:
        return None
    # A missing/masked redshift comes through as a masked element, and float() of
    # it is NaN. Return None (not NaN) so callers fall back to a z=0 / fixed-distance
    # fit — otherwise NaN propagates into the observer-frame mjd and the
    # model_lightcurve comes back empty.
    try:
        value = float(table["redshift"][0])
    except (TypeError, ValueError):
        return None
    return None if value != value else value  # value != value is True only for NaN


_DEDUPE_DAYS = 1e-3  # ~86 s: collapse duplicate alert + forced-phot rows
_MAX_UNBINNED_DETS = 200
_BIN_DAYS = 0.5
_MAX_OVERLAY_MAG = 32.0


def _dedupe_detections(
    dets: list[tuple[float, str, float, float]],
) -> list[tuple[float, str, float, float]]:
    """Collapse same-epoch alert + forced-phot detections in the same filter,
    keeping the smaller-error measurement."""
    out: list[tuple[float, str, float, float]] = []
    for row in sorted(dets, key=lambda d: (d[1], d[0])):
        if out and out[-1][1] == row[1] and abs(row[0] - out[-1][0]) <= _DEDUPE_DAYS:
            if row[3] < out[-1][3]:
                out[-1] = row
        else:
            out.append(row)
    return sorted(out)


def _bin_dense_detections(
    dets: list[tuple[float, str, float, float]],
    max_dets: int = _MAX_UNBINNED_DETS,
    bin_days: float = _BIN_DAYS,
) -> list[tuple[float, str, float, float]]:
    """Inverse-variance bin very dense light curves (> max_dets) per filter so
    1000-point LSST/AGN sources don't spend hours in SMC."""
    if len(dets) <= max_dets:
        return dets
    import math

    buckets: dict[tuple[str, int], list[tuple[float, float, float]]] = {}
    for mjd, filt, mag, err in dets:
        buckets.setdefault((filt, int(math.floor(mjd / bin_days))), []).append((mjd, mag, err))
    binned: list[tuple[float, str, float, float]] = []
    for (filt, _), rows in buckets.items():
        if len(rows) == 1:
            mjd, mag, err = rows[0]
            binned.append((mjd, filt, mag, err))
            continue
        ws = [1.0 / (max(e, 1e-4) ** 2) for _, _, e in rows]
        wsum = sum(ws)
        mjd = sum(t * w for (t, _, _), w in zip(rows, ws)) / wsum
        mag = sum(m * w for (_, m, _), w in zip(rows, ws)) / wsum
        err = 1.0 / math.sqrt(wsum)
        binned.append((mjd, filt, mag, err))
    return sorted(binned)


def _write_data_file(payload: dict, outdir: Path) -> tuple[Path, float, list[str], int]:
    """Convert SkyPortal photometry to the `time filter mag magerr` data file
    fiesta's ``load_event_data`` reads. Detections are written with their error;
    selected upper limits are written as `mag=limiting_mag err=inf`, which fiesta
    treats as a censored (truncated-Gaussian) constraint. Returns
    (path, min detection mjd, distinct filters, n_detections)."""
    import numpy as np
    from astropy.table import Table
    from astropy.time import Time

    # SkyPortal flux zeropoint (µJy AB): mag = -2.5 log10(flux) + ZP. NSIGMA is
    # the fallback detection threshold used only when limiting_mag isn't exported.
    PHOT_ZP, NSIGMA = 23.9, 5.0

    table = Table.read(payload["photometry"], format="ascii.csv")
    cols = table.colnames

    def _limit_mag(row) -> float | None:
        """Upper-limit magnitude for a non-detection: prefer SkyPortal's
        limiting_mag, else derive it from fluxerr. None if neither is usable."""
        if "limiting_mag" in cols and not np.ma.is_masked(row["limiting_mag"]):
            v = float(row["limiting_mag"])
            if np.isfinite(v):
                return v
        if "fluxerr" in cols and not np.ma.is_masked(row["fluxerr"]):
            fe = float(row["fluxerr"])
            if np.isfinite(fe) and fe > 0:
                return -2.5 * np.log10(NSIGMA * fe) + PHOT_ZP
        return None

    def _snr(row) -> float | None:
        """Detection significance: flux/fluxerr when present, else from magerr
        (SNR ~= 1.0857/magerr). None if neither is usable."""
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

    # A row has a finite mag whenever it is measured, but forced photometry writes
    # one for sub-threshold noise too — so a detection also needs SNR >= NSIGMA.
    # Sub-threshold points fall through to become upper limits, not detections.
    dets: list[tuple[float, str, float, float]] = []
    nondets: list[tuple[float, str, float]] = []
    for row in table:
        filt, mjd = str(row["filter"]), float(row["mjd"])
        if filt.lower().endswith("mhz"):  # fiesta only reads radio bands named in GHz
            continue
        mag, magerr = row["mag"], row["magerr"]
        if not (np.ma.is_masked(mag) or np.ma.is_masked(magerr)):
            try:
                magf, errf = float(mag), float(magerr)
            except (TypeError, ValueError):
                magf = errf = float("nan")
            snr = _snr(row)
            if np.isfinite(magf) and np.isfinite(errf) and snr is not None and snr >= NSIGMA:
                dets.append((mjd, filt, magf, errf))
                continue
        lim = _limit_mag(row)
        if lim is not None:
            nondets.append((mjd, filt, lim))

    dets = _bin_dense_detections(_dedupe_detections(dets))

    # Keep the single most-recent upper limit before the first detection (pins
    # the explosion epoch — "not there yet") plus every upper limit within the
    # detection window; drop the rest (older pre-detection / post-peak limits add
    # little and would just inflate the fit).
    kept: list[tuple[float, str, float]] = []
    if dets:
        first_det = min(d[0] for d in dets)
        last_det = max(d[0] for d in dets)
        # Only in bands we actually fit: a lone UL in an otherwise-undetected
        # band can't constrain its amp_mag/base_mag and just yields a garbage
        # model curve, so restrict upper limits to filters that have detections.
        det_filters = {d[1] for d in dets}
        usable = [n for n in nondets if n[1] in det_filters]
        pre = [n for n in usable if n[0] < first_det]
        if pre:
            kept.append(max(pre, key=lambda n: n[0]))
        kept += [n for n in usable if first_det <= n[0] <= last_det]

    data_path = outdir / "data.dat"
    filters: list[str] = []
    with data_path.open("w") as fh:
        for mjd, filt, mag, err in sorted(dets):
            if filt not in filters:
                filters.append(filt)
            fh.write(f"{Time(mjd, format='mjd').isot} {filt} {mag} {err}\n")
        for mjd, filt, lim in sorted(kept):
            if filt not in filters:
                filters.append(filt)
            fh.write(f"{Time(mjd, format='mjd').isot} {filt} {lim} inf\n")

    min_det_mjd = min((d[0] for d in dets), default=0.0)
    return data_path, min_det_mjd, filters, len(dets)


def count_detections(payload: dict) -> int:
    """Number of finite detections fiesta would actually fit from a SkyPortal
    payload — lets callers fail a request fast (and once) when there are none."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="fiesta_det_") as d:
        _, _, _, n_det = _write_data_file(payload, Path(d))
    return n_det


# Supernova analytical models whose blackbody SED cools without a floor by
# default in fiestaEM, causing optical mags to plunge to ~70 mag at late times.
_SN_TEMPERATURE_FLOOR_MODELS = {
    "ArnettModel",
    "NickelCobaltModel",
    "MagnetarPoweredSNModel",
    "CSMInteractionModel",
}

_DEFAULT_T0_SHIFT_RANGE = (-30.0, -0.1)


def _truthy(val: Any) -> bool:
    return str(val or "").strip().lower() in ("true", "1", "yes", "t")


class _TimeShiftedModel:
    """Wraps an analytic model without an internal epoch param so explosion
    offset ``t0`` (days relative to trigger_time) is sampled instead of pinned
    to ``first_det - 2 d``."""

    returns_observer_times = True

    def __init__(self, inner):
        self._inner = inner
        self.name = getattr(inner, "name", type(inner).__name__)
        self.filters = list(inner.filters)
        self.Filters = getattr(inner, "Filters", [])
        self.times = inner.times
        self.parameter_names = [*inner.parameter_names, "t0"]

    def predict_observer(self, x):
        t_src, mag_app = self._inner.predict(x)
        z = x.get("redshift", 0.0)
        t_obs = t_src * (1.0 + z) + x["t0"]
        return t_obs, {f: mag_app[f] for f in self.filters if f in mag_app}

    def predict(self, x):
        import jax.numpy as jnp

        t_obs, mag_app = self.predict_observer(x)
        # Two flat dark guard points keep EMLikelihood's linear left-extrapolation
        # at 99 mag before explosion regardless of whether the model rises or falls.
        t_pad = jnp.concatenate([jnp.stack([t_obs[0] - 1.0, t_obs[0] - 1e-3]), t_obs])
        faint = jnp.array([99.0, 99.0], dtype=t_obs.dtype)
        mags_pad = {f: jnp.concatenate([faint, m]) for f, m in mag_app.items()}
        return t_pad, mags_pad


def _default_param_range(
    name: str, mag_bright: float | None = None, mag_faint: float | None = None
) -> tuple[float, float]:
    """Analytic-model parameter ranges by name pattern. Kept physical (wide flat
    priors let the sampler wander and never constrain); the apparent-magnitude
    amplitudes are anchored to the observed data when available. Overridable via
    analysis_parameters['prior_ranges']."""
    nl = name.lower()
    if "amp_mag" in nl:  # peak apparent magnitude — near the brightest detection
        if mag_bright is not None:
            return (mag_bright - 1.5, mag_faint + 1.5)
        return (14.0, 26.0)
    if "base_mag" in nl:  # host-subtracted photometry -> faint/negligible baseline
        if mag_faint is not None:
            return (mag_faint + 1.5, mag_faint + 6.0)
        return (22.0, 30.0)
    # ArnettModel / SN analytical physical scales (must precede generic patterns).
    if nl == "tau_m":
        return (1.0, 40.0)  # positive Arnett diffusion timescale (days)
    if nl == "log10_mni":
        return (-2.5, 0.3)  # ~0.003-2 M_sun of 56Ni
    if nl == "v_phot":
        return (0.3, 3.0)  # 1e9 cm/s -> 3000-30000 km/s
    if nl == "f_nickel":
        return (0.02, 0.9)
    if nl == "t_0":
        return (1.0, 100.0)  # gamma-ray trapping timescale (days)
    if nl == "t_0_turn":
        return (0.5, 50.0)  # TDE fallback turn-on time (days)
    # EvolvingBlackbody physical scales (log10 K / log10 cm / days).
    if "log10_temperature" in nl:
        return (3.3, 4.6)  # ~2000-40000 K
    if "log10_radius" in nl:
        return (13.0, 16.0)  # ~1e13-1e16 cm
    if "peak_time" in nl:
        return (0.0, 30.0)  # days
    # Physical timescales in log10 days (after Villar et al.): rise ~0.3-16 d,
    # fall ~2-160 d — far tighter than a blanket [-3, 2].
    if "log10" in nl and "rise" in nl:
        return (-0.5, 1.2)
    if "log10" in nl and "fall" in nl:
        return (0.3, 2.2)
    if "log10" in nl:
        return (-1.5, 2.0)
    # Peak time relative to the trigger; the old [-1, 5] railed against the prior
    # for anything but the fastest transients.
    if "t0" in nl:
        return (-5.0, 30.0)
    if "time" in nl or nl.startswith("t_") or "tau" in nl:
        return (-1.0, 5.0)
    if "alpha" in nl or "beta" in nl or "index" in nl or "gamma" in nl:
        return (0.0, 3.0)
    if "temp" in nl:
        return (3000.0, 15000.0)
    return (0.01, 1.0)


def _build_fiesta_model(source, em_transient_class, filters):
    """Resolve `source` to a fiesta model: an analytic class by name, else a
    surrogate (BullaFlux for KN, AfterglowFlux for GRB). Returns (model, kind)."""
    import importlib

    from fiesta.inference.analytical_models.base import AnalyticalModel
    from fiesta.inference.analytical_models.phenomenological_models import (
        PhenomenologicalModel,
    )

    for mod in (
        "phenomenological_models",
        "kilonova_models",
        "supernova_models",
        "tde_models",
        "shock_powered_models",
    ):
        m = importlib.import_module(f"fiesta.inference.analytical_models.{mod}")
        cls = getattr(m, source, None)
        if (
            isinstance(cls, type)
            and issubclass(cls, AnalyticalModel)
            and cls is not AnalyticalModel
        ):
            # Only amp_mag-based PhenomenologicalModel subclasses (Bazin/Villar/
            # ...) skip distance; physics models — including EvolvingBlackbody,
            # which lives in the phenomenological module but computes L+R through
            # a blackbody SED — need a distance.
            kind = "phenomenological" if issubclass(cls, PhenomenologicalModel) else "analytic"
            return cls(filters=filters), kind

    from fiesta.inference.lightcurve_model import AfterglowFlux, BullaFlux

    if (em_transient_class or "") == "fiesta_grb":
        return AfterglowFlux(name=source, filters=filters), "surrogate"
    return BullaFlux(name=source, filters=filters), "surrogate"


def _build_fiesta_prior(
    model, kind, overrides, sample_distance, band_mags=None, global_mags=(None, None)
):
    from fiesta.inference.prior import ConstrainedPrior, Sine, Uniform

    def make(name, lo, hi):
        lo, hi = overrides.get(name, (lo, hi))
        cls = Sine if "inclination" in name.lower() else Uniform
        return cls(xmin=float(lo), xmax=float(hi), naming=[name])

    def mags_for(name):
        # amp_mag_{band}/base_mag_{band} anchor to that band's own observed span
        # (a band that doesn't sample the faint tail otherwise has a degenerate
        # amplitude/baseline); fall back to the global span.
        for prefix in ("amp_mag_", "base_mag_"):
            if name.startswith(prefix):
                return (band_mags or {}).get(name[len(prefix) :], global_mags)
        return (None, None)

    pl = []
    if kind == "surrogate":
        fm = getattr(model, "fiesta_model", model)
        for name, dist in getattr(fm, "parameter_distributions", {}).items():
            pl.append(make(name, float(dist[0]), float(dist[1])))
    else:
        for name in model.parameter_names:
            if name in ("redshift", "luminosity_distance"):
                continue
            if name == "t0" and getattr(model, "returns_observer_times", False):
                pl.append(make(name, *_DEFAULT_T0_SHIFT_RANGE))
            else:
                pl.append(make(name, *_default_param_range(name, *mags_for(name))))
    if sample_distance:
        pl.append(make("luminosity_distance", 1.0, 1500.0))
    return ConstrainedPrior(pl)


def _fiesta_model_lightcurve(
    model, posterior, fixed, filters, trigger_time, n_samples=50, mag_max=_MAX_OVERLAY_MAG
):
    """Per-filter median + 16/84 apparent-mag curves on an MJD grid, via the
    model's own predict() over posterior samples (for the photometry overlay)."""
    import numpy as np

    keys = [k for k in posterior if k not in ("log_prob", "log_likelihood")]
    n = len(posterior[keys[0]])
    idx = np.linspace(0, n - 1, min(n_samples, n)).astype(int)
    z = float(fixed.get("redshift", 0.0))
    observer_times = getattr(model, "returns_observer_times", False)
    if observer_times:
        # Each posterior draw has its own explosion offset t0, so interpolate
        # every draw onto a common observer-frame MJD grid before taking quantiles.
        draws: list[tuple[Any, dict[str, Any]]] = []
        for i in idx:
            x = {k: float(np.asarray(posterior[k])[i]) for k in keys}
            x.update(fixed)
            t_obs, mags = model.predict_observer(x)
            draws.append((trigger_time + np.asarray(t_obs, dtype=float), mags))
        if not draws:
            return {}
        med_t0 = float(np.median(np.asarray(posterior["t0"])))
        t_src = np.asarray(model.times, dtype=float)
        mjd_grid = trigger_time + t_src * (1.0 + z) + med_t0
        out: dict[str, list] = {}
        for f in filters:
            samples = [
                np.interp(
                    mjd_grid, mjd_i, np.asarray(mags[f], dtype=float), left=np.nan, right=np.nan
                )
                for mjd_i, mags in draws
                if f in mags
            ]
            if not samples:
                continue
            A = np.vstack(samples)
            valid = np.any(np.isfinite(A), axis=0)
            if not np.any(valid):
                continue
            A = A[:, valid]
            grid = mjd_grid[valid]
            med = np.nanmedian(A, axis=0)
            lo = np.nanpercentile(A, 16, axis=0)
            hi = np.nanpercentile(A, 84, axis=0)
            out[f] = [
                [float(grid[i]), float(med[i]), float(lo[i]), float(hi[i])]
                for i in range(len(grid))
                if np.isfinite(med[i])
            ]
        return out

    acc: dict[str, list] = {f: [] for f in filters}
    times = None
    for i in idx:
        x = {k: float(np.asarray(posterior[k])[i]) for k in keys}
        x.update(fixed)
        t, mags = model.predict(x)  # (source-frame times, {filter: apparent mag})
        times = np.asarray(t)
        for f in filters:
            if f in mags:
                acc[f].append(np.asarray(mags[f], dtype=float))
    out = {}
    if times is None:
        return out
    mjd = trigger_time + times * (1.0 + z)  # source -> observer frame
    for f, samples in acc.items():
        if not samples:
            continue
        A = np.vstack(samples)
        med = np.nanmedian(A, axis=0)
        lo = np.nanpercentile(A, 16, axis=0)
        hi = np.nanpercentile(A, 84, axis=0)
        out[f] = [
            [
                float(mjd[i]),
                float(med[i]),
                float(min(lo[i], mag_max)),
                float(min(hi[i], mag_max)),
            ]
            for i in range(len(times))
            if np.isfinite(med[i]) and med[i] <= mag_max
        ]
    return out


def _drop_unsupported_filters(data: dict) -> dict:
    """Drop filters unrecognized by fiesta's Filter registry so a stray band
    (e.g. gotol or an unknown radio/survey filter) does not abort the fit."""
    from fiesta.filters import Filter

    kept: dict = {}
    for filt, rows in data.items():
        try:
            Filter(filt)
        except Exception:  # noqa: BLE001 — unrecognized bandpass; skip cleanly
            continue
        kept[filt] = rows
    return kept


def run_from_skyportal_inputs(
    payload: dict[str, Any], *, outdir: Path | None = None, resource_id: str = "obj", seed: int = 42
) -> dict[str, Any]:
    """Fit a fiesta model with its native JAX sampler (default blackjax-smc).
    Returns {status, message, model_lightcurve, posterior_medians, json_result_file}."""
    import jax
    import numpy as np
    from fiesta.inference.fiesta import Fiesta
    from fiesta.inference.likelihood import EMLikelihood
    from fiesta.utils import load_event_data

    # Records whether CUDA actually engaged (vs a silent CPU fallback). Never fatal.
    try:
        backend = jax.default_backend()
    except Exception as e:  # noqa: BLE001 — diagnostic only
        backend = "cpu"
        print(f"fiesta_bridge: cuda init failed: {e}", file=sys.stderr)

    params = _params(payload)
    source = str(params["source"])
    if outdir is None:
        outdir = Path(tempfile.mkdtemp(prefix="fiesta_osg_"))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data_path, t0, _, n_det = _write_data_file(payload, outdir)
    # A fit needs at least 2 finite detections (all upper limits / NaN /
    # negative flux don't count): fail immediately with a clear message rather
    # than letting each model error out on too-little data.
    if n_det < 2:
        return {
            "status": "failure",
            "message": f"Not enough detections to fit (need at least 2, have {n_det}).",
            "source": source,
            "n_detections": n_det,
        }
    data = _drop_unsupported_filters(load_event_data(str(data_path)))
    filters = list(data.keys())
    if not filters:
        return {
            "status": "failure",
            "message": "No filters supported by fiesta.",
            "source": source,
            "n_detections": 0,
        }
    model, kind = _build_fiesta_model(source, params.get("em_transient_class"), filters)
    if source in _SN_TEMPERATURE_FLOOR_MODELS and getattr(model, "temperature_floor", None) is None:
        tf = params.get("temperature_floor", 5000.0)
        if tf is not None:
            model.temperature_floor = float(5000.0 if str(tf).strip() == "" else tf)

    raw_params = payload.get("analysis_parameters") or {}
    explicit_trigger = (
        "trigger_time" in raw_params
        and raw_params["trigger_time"] is not None
        and str(raw_params["trigger_time"]).strip() != ""
    )
    if (
        kind == "analytic"
        and not explicit_trigger
        and not any(p in model.parameter_names for p in ("t0", "temp_peak_time"))
    ):
        model = _TimeShiftedModel(model)

    # Observed apparent-magnitude span per band (detections have finite error;
    # upper limits are inf) — used to anchor each band's amp/base priors.
    band_mags: dict = {}
    for _f, _arr in data.items():
        _ms = [float(r[1]) for r in np.asarray(_arr) if np.isfinite(r[2])]
        if _ms:
            band_mags[_f] = (min(_ms), max(_ms))
    _all = [m for bm in band_mags.values() for m in bm]
    global_mags = (min(_all), max(_all)) if _all else (None, None)

    redshift = _resolve_redshift(payload)
    have_z = redshift is not None and redshift > 0
    if kind != "phenomenological" and _truthy(params.get("require_redshift")) and not have_z:
        return {
            "status": "failure",
            "message": f"{source} requires a redshift, and the source has none.",
            "source": source,
            "n_detections": n_det,
        }
    # With no measured redshift we can't fix the distance, so SAMPLE over it: the
    # prior then includes luminosity_distance (1-1500 Mpc) as a free parameter and
    # model.predict() scales each posterior draw by the sampled distance. An explicit
    # analysis_parameters['sample_distance'] still wins. Redshift is fixed to 0 in
    # this case (z=0 observer frame for the mjd grid); the distance carries the fit.
    # Phenomenological models use apparent-mag amplitudes directly and have no
    # distance parameter; sampling one just adds an unconstrained nuisance
    # dimension that wrecks convergence. Only non-phenomenological models sample.
    sample_distance = kind != "phenomenological" and bool(params.get("sample_distance", not have_z))
    fixed: dict[str, float] = {
        "redshift": float(redshift) if have_z else float(params.get("redshift", 0.0))
    }
    # Physics models need a distance (phenomenological use amp_mag directly). When
    # sampling distance we leave luminosity_distance out of `fixed` so it stays free.
    if not sample_distance:
        if have_z:
            from astropy.cosmology import Planck18 as cosmo

            fixed["luminosity_distance"] = float(cosmo.luminosity_distance(redshift).value)
        else:
            fixed["luminosity_distance"] = float(params.get("luminosity_distance", 100.0))

    prior_overrides = params.get("prior_ranges") or {}
    prior = _build_fiesta_prior(
        model,
        kind,
        prior_overrides,
        sample_distance,
        band_mags,
        global_mags,
    )
    time_shifted = getattr(model, "returns_observer_times", False)
    if time_shifted:
        trigger_time = float(t0)
    else:
        trigger_time = float(params.get("trigger_time", t0 - float(params.get("t0_offset", 2.0))))
    sampler = str(params.get("sampler", "blackjax-smc"))

    # Clamp the fit window to where the model is valid in the observer frame
    # (e.g. ShockCooling is only defined to ~3.5 d); otherwise EMLikelihood
    # errors on data points past the model's time array.
    if time_shifted:
        t0_lo = float(prior_overrides.get("t0", _DEFAULT_T0_SHIFT_RANGE)[0])
        raw_tmin = raw_params.get("tmin")
        data_tmin = (
            float(raw_tmin) if raw_tmin is not None and str(raw_tmin).strip() != "" else t0_lo - 1.0
        )
        raw_tmax = raw_params.get("tmax")
        explicit_tmax = (
            float(raw_tmax) if raw_tmax is not None and str(raw_tmax).strip() != "" else None
        )
        try:
            z = float(fixed.get("redshift", 0.0))
            mt_max = float(np.asarray(model.times).max()) * (1.0 + z)
            data_tmax = min(explicit_tmax, mt_max) if explicit_tmax is not None else mt_max
        except Exception:  # noqa: BLE001 — fall back to the requested window
            data_tmax = explicit_tmax if explicit_tmax is not None else 60.0
    else:
        data_tmin = float(params.get("tmin", 0.1))
        data_tmax = float(params.get("tmax", 30.0))
        try:
            mt = np.asarray(model.times) * (1.0 + float(fixed.get("redshift", 0.0)))
            data_tmin = max(data_tmin, float(mt.min()))
            data_tmax = min(data_tmax, float(mt.max()))
        except Exception:  # noqa: BLE001 — fall back to the requested window
            pass

    # Systematic error added in quadrature to each point. Surrogate (kilonova)
    # models want ~0.3 mag for model inadequacy; the analytic/phenomenological
    # SN fits trust ZTF's ~0.1 mag data far more.
    default_error_budget = 0.3 if kind == "surrogate" else 0.05
    likelihood = EMLikelihood(
        model,
        data,
        trigger_time=trigger_time,
        data_tmin=data_tmin,
        data_tmax=data_tmax,
        fixed_params=fixed,
        error_budget=float(params.get("error_budget", default_error_budget)),
    )
    # Memory-heavy models (e.g. CSMInteraction, with a 500-pt internal grid)
    # can OOM the GPU at the 8000-particle default; expose n_particles to dial down.
    sampler_kwargs = {}
    if sampler == "blackjax-smc" and params.get("n_particles"):
        sampler_kwargs["n_particles"] = int(params["n_particles"])
    fiesta = Fiesta(
        likelihood,
        prior,
        outdir=str(outdir),
        sampler=sampler,
        seed=int(params.get("seed", seed)),
        **sampler_kwargs,
    )
    fiesta.sample(jax.random.PRNGKey(int(params.get("seed", seed))))
    posterior = fiesta.posterior_samples

    try:
        n_detections = int(sum(len(v) for v in data.values()))
    except Exception:  # noqa: BLE001
        n_detections = None
    result: dict[str, Any] = {
        "status": "success",
        "message": f"fiesta fit complete (model={source}, sampler={sampler}, jax={backend})",
        "source": source,  # the fitted model name (for SkyPortal's per-model overlay label)
        "sampler": sampler,
        "n_detections": n_detections,  # detections the fit used (for run versioning)
        "outdir": str(outdir),
    }
    try:
        mag_cap = min(
            _MAX_OVERLAY_MAG, (global_mags[1] + 6.0) if global_mags[1] else _MAX_OVERLAY_MAG
        )
        result["model_lightcurve"] = _fiesta_model_lightcurve(
            model, posterior, fixed, filters, trigger_time, mag_max=mag_cap
        )
    except Exception as e:  # noqa: BLE001 — overlay data is best-effort
        result["model_lightcurve_error"] = repr(e)
    # Thinned posterior samples for SkyPortal's client-side Plotly corner plot
    # ({param: [values]}). No arviz/netCDF — the frontend renders the scatter
    # matrix. Capped at 400 draws + rounded to keep the stored blob small (one
    # joblib file per analysis accumulates on the shared volume).
    try:
        pkeys = [k for k in posterior if k not in ("log_prob", "log_likelihood")]
        n = len(np.asarray(posterior[pkeys[0]]))
        idx = np.linspace(0, n - 1, min(400, n)).astype(int)
        result["posterior_samples"] = {
            k: [round(float(x), 5) for x in np.asarray(posterior[k])[idx]] for k in pkeys
        }
    except Exception as e:  # noqa: BLE001 — corner data is best-effort
        result["posterior_samples_error"] = repr(e)
    try:
        result["posterior_medians"] = {
            k: float(np.median(np.asarray(v)))
            for k, v in posterior.items()
            if k not in ("log_prob", "log_likelihood")
        }
        rf = outdir / f"{resource_id}_{source}_fiesta_result.json"
        rf.write_text(
            json.dumps(
                {
                    "model": source,
                    "sampler": sampler,
                    "posterior_medians": result["posterior_medians"],
                    "n_posterior": int(len(posterior[next(iter(posterior))])),
                }
            )
        )
        result["json_result_file"] = str(rf)
    except Exception:  # noqa: BLE001
        pass
    return result
