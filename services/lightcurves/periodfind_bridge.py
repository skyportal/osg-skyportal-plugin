"""
periodfind bridge — rotation-period finding for (solar-system) sources.

Shares SkyPortal's analysis payload with the fiesta/redback bridges: a
photometry CSV (``mjd, mag, magerr, filter``) plus ``analysis_parameters``. Runs
a period search (Conditional Entropy by default; AOV / Lomb-Scargle optional)
over the detrended light curve and returns the best period, a phase-folded plot,
and a ``period`` annotation so the source page can fold on it.

``algorithm=dense_nights`` searches each night with >=15 detections on its own
(per-band offsets and a trend fitted with a multiband Fourier series) and only
confirms a period that repeats on two nights.

Asteroid notes:
- Apparent magnitude carries a slow trend from changing observing geometry
  (helio/geo distance, phase angle). When a predicted/ephemeris magnitude is in
  the CSV we search the residual (obs - predicted); otherwise we subtract each
  band's median, which removes the band offset but not the geometry — so pass a
  predicted mag for clean results.
- Asteroid light curves are usually double-peaked (two extrema per rotation), so
  the rotation period is the folding period or twice it; we report the folding
  period and note the 2x alternative rather than blindly doubling.
- Bad difference-image points show up as multi-mag residuals and seed spurious
  peaks, so we sigma-clip the detrended residual before searching.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np

# Default grid: periods from ~1 h to ~1 day (asteroid rotation). Overridable via
# analysis_parameters (min_period / max_period in days, samples_per_peak).
_DEFAULT_MIN_PERIOD = 0.04
_DEFAULT_MAX_PERIOD = 1.0
_DEFAULT_SAMPLES_PER_PEAK = 8.0

# Predicted/ephemeris magnitude column, under a few possible names.
_PRED_COLS = ("predicted_mag", "ssmagnr", "ephem_mag")


# Frequency bands (cycles/day) removed in large-scale ZTF period analysis:
# yearly and seasonal harmonics, the ~monthly (lunar) window, and daily
# harmonics. A candidate whose frequency falls in any band is a sampling alias.
_ZTF_ALIAS_FREQS = [
    [0.0025, 0.003],  # 1 yr
    [0.00125, 0.0015],  # 2 yr
    [0.000833, 0.001],  # 3 yr
    [0.000625, 0.00075],  # 4 yr
    [0.0005, 0.0006],  # 5 yr
    [0.005, 0.006],  # 0.5 yr
    [3e-2, 4e-2],  # 30 d
    [3.95, 4.05],  # 0.25 d
    [2.95, 3.05],  # 0.33 d
    [1.95, 2.05],  # 0.5 d
    [0.95, 1.05],  # 1 d
    [0.48, 0.52],  # 2 d
    [0.32, 0.34],  # 3 d
]


def _is_daily_alias(period: float, df_tol: float = 0.0, n_harmonics: int = 0) -> bool:
    """True if the period's frequency (cycles/day) lands in a ZTF alias band."""
    if period <= 0:
        return False
    freq = 1.0 / period
    return any(lo <= freq <= hi for lo, hi in _ZTF_ALIAS_FREQS)


def _num(params: dict, key: str, default, cast=float):
    val = params.get(key)
    if val in (None, ""):
        return default
    try:
        return cast(val)
    except (TypeError, ValueError):
        return default


def _parse_photometry(payload: dict):
    """SkyPortal photometry CSV -> (mjd, mag, magerr, band, predicted) arrays,
    detections only. ``predicted`` is NaN where absent."""
    from astropy.table import Table

    table = Table.read(payload["photometry"], format="ascii.csv")
    pred_col = next((c for c in _PRED_COLS if c in table.colnames), None)
    mjd, mag, err, band, pred = [], [], [], [], []
    for row in table:
        m, e = row["mag"], row["magerr"]
        if np.ma.is_masked(m) or np.ma.is_masked(e):
            continue
        try:
            mf, ef = float(m), float(e)
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(mf) and np.isfinite(ef)):
            continue
        mjd.append(float(row["mjd"]))
        mag.append(mf)
        err.append(ef)
        band.append(str(row["filter"]))
        if pred_col is not None and not np.ma.is_masked(row[pred_col]):
            pred.append(float(row[pred_col]))
        else:
            pred.append(np.nan)
    return (
        np.array(mjd),
        np.array(mag),
        np.array(err),
        np.array(band, dtype=object),
        np.array(pred),
    )


def _detrend(mag, band, pred, color_correct=True):
    """Remove the slow geometric trend so only rotation modulation is left.

    Prefers the ephemeris residual (obs - predicted) when enough predicted mags
    are present; otherwise subtracts each band's median.
    """
    resid = np.asarray(mag, dtype=float).copy()
    have = np.isfinite(pred)
    if have.sum() >= max(5, int(0.5 * len(mag))):
        resid[have] = mag[have] - pred[have]
        for b in np.unique(band[~have]):
            sel = (~have) & (band == b)
            if sel.any():
                resid[sel] = mag[sel] - np.median(mag[sel])
        # Zero each band's median: the predicted mag is V but obs are g/r, so a
        # color step survives the residual and beats against the g/r cadence.
        if color_correct:
            for b in np.unique(band):
                sel = band == b
                resid[sel] -= np.median(resid[sel])
        return resid, "ephemeris-residual"
    for b in np.unique(band):
        sel = band == b
        resid[sel] = mag[sel] - np.median(mag[sel])
    return resid, "band-median"


def _finder(algorithm: str):
    """(finder, canonical name). Conditional Entropy is the shape-agnostic
    default; AOV and Lomb-Scargle are available for sinusoidal-ish curves."""
    import periodfind

    algo = (algorithm or "conditional_entropy").lower()
    if algo == "aov":
        return periodfind.AOV(n_phase=10), "aov"
    if algo in ("lombscargle", "ls"):
        return periodfind.LombScargle(), "lomb_scargle"
    return periodfind.ConditionalEntropy(n_phase=10, n_mag=10), "conditional_entropy"


_NIGHT_GAP_DAYS = 0.25
_MIN_NIGHT_POINTS = 15
_MAX_FREQ = 2000.0


def _night_groups(mjd):
    order = np.argsort(mjd)
    groups = np.split(order, np.where(np.diff(mjd[order]) > _NIGHT_GAP_DAYS)[0] + 1)
    return [g for g in groups if len(g) >= _MIN_NIGHT_POINTS]


def _offsets_basis(t, labels, trend_groups):
    """Per-label offsets plus a quadratic trend per group of points."""
    cols = [(labels == k).astype(float) for k in np.unique(labels)]
    for g in np.unique(trend_groups):
        sel = trend_groups == g
        if np.ptp(t[sel]) > 0:
            u = np.where(sel, (t - t[sel].mean()) / np.ptp(t[sel]), 0.0)
            cols += [u, u**2]
    return np.stack(cols, axis=1)


def _fit_offsets(B, y, w):
    sw = np.sqrt(w)
    return y - B @ np.linalg.lstsq(B * sw[:, None], y * sw, rcond=None)[0]


def _harmonic_fit(t, B, y, w, freqs, nterms):
    """Weighted chi2 and coefficients of offsets + Fourier series at each frequency."""
    nk = B.shape[1] + 2 * nterms
    chi, beta = np.empty(len(freqs)), np.empty((len(freqs), nk))
    for s in range(0, len(freqs), 256):
        f = freqs[s : s + 256]
        cols = [np.broadcast_to(B[None, :, j], (len(f), len(t))) for j in range(B.shape[1])]
        for h in range(1, nterms + 1):
            ph = 2 * np.pi * h * f[:, None] * t[None, :]
            cols += [np.cos(ph), np.sin(ph)]
        X = np.stack(cols, axis=2)
        XtW = X * w[None, :, None]
        A = np.einsum("fnk,fnl->fkl", XtW, X) + 1e-10 * np.eye(nk)
        b = np.linalg.solve(A, np.einsum("fnk,n->fk", XtW, y)[..., None])[..., 0]
        chi[s : s + 256] = np.sum(w * (y - np.einsum("fnk,fk->fn", X, b)) ** 2, axis=1)
        beta[s : s + 256] = b
    return chi, beta


def _baluev_fap(z, t, fmax):
    n = len(t)
    nh, nk = n - 1, n - 3
    teff = np.sqrt(4 * np.pi * np.var(t))
    g = np.sqrt(2 / nh) * np.exp(math.lgamma(nh / 2) - math.lgamma((nh - 1) / 2))
    tau = g * fmax * teff * (1 - z) ** (0.5 * (nk - 1)) * np.sqrt(0.5 * nh * z)
    return float(1 - (1 - (1 - z) ** (0.5 * (n - 3))) * np.exp(-tau))


def _clean_night(t, mag, err, band):
    """Keep bands with >=5 points and clip outliers against per-band offsets plus a trend."""
    keep = np.isin(band, [b for b in np.unique(band) if (band == b).sum() >= 5])
    t, mag, err, band = t[keep], mag[keep], err[keep], band[keep]
    for _ in range(2):
        if len(t) < _MIN_NIGHT_POINTS:
            return None
        w = 1 / (err**2 + 0.01**2)
        r = _fit_offsets(_offsets_basis(t, band, np.zeros(len(t))), mag, w)
        dev = np.abs(r - np.median(r))
        keep = dev < max(5 * 1.4826 * np.median(dev), 4 * np.median(err))
        t, mag, err, band = t[keep], mag[keep], err[keep], band[keep]
    return (t, mag, err, band) if len(t) >= _MIN_NIGHT_POINTS else None


def _search_night(mjd, mag, err, band):
    cleaned = _clean_night(mjd, mag, err, band)
    if cleaned is None:
        return None
    mjd, mag, err, band = cleaned
    t = mjd - mjd.min()
    span, dt = np.ptp(t), np.median(np.diff(np.sort(t)))
    fmin, fmax = 2 / max(span, 1e-6), min(0.5 / max(dt, 1e-6), _MAX_FREQ)
    if span * 24 < 0.33 or fmax <= fmin:
        return None
    w = 1 / (err**2 + 0.01**2)
    B = _offsets_basis(t, band, np.zeros(len(t)))
    chi0 = float(np.sum(w * _fit_offsets(B, mag, w) ** 2))
    freqs = np.arange(fmin, fmax, 0.1 / span)
    power = 1 - _harmonic_fit(t, B, mag, w, freqs, 1)[0] / chi0
    i = int(np.argmax(power))
    frot = freqs[i] / 2
    beta = _harmonic_fit(t, B, mag, w, np.array([frot]), 2)[1][0]
    nb = B.shape[1]
    model = sum(
        beta[nb + 2 * h] * np.cos(2 * np.pi * (h + 1) * frot * t)
        + beta[nb + 2 * h + 1] * np.sin(2 * np.pi * (h + 1) * frot * t)
        for h in range(2)
    )
    return {
        "data": (mjd, mag, err, band),
        "period": 1 / frot,
        "span": span,
        "amp": float(np.percentile(model, 97.5) - np.percentile(model, 2.5)),
        "fap": _baluev_fap(float(np.clip(power[i], 1e-12, 1 - 1e-12)), t, fmax),
        "cover": len(np.unique(((t * frot) % 1 * 20).astype(int))) / 20,
        "near_nyquist": bool(freqs[i] > 0.8 * fmax),
        "med_err": float(np.median(err)),
    }


def _night_passes(r):
    return (
        r["fap"] < 1e-5
        and r["amp"] >= max(0.1, 4 * r["med_err"])
        and r["cover"] >= 0.8
        and not r["near_nyquist"]
        and r["span"] >= 1.5 * r["period"]
    )


def _joint_fit(nights, p0):
    """Refine the period on the agreeing nights with per-night, per-band offsets."""
    mjd = np.concatenate([r["data"][0] for r in nights])
    mag = np.concatenate([r["data"][1] for r in nights])
    err = np.concatenate([r["data"][2] for r in nights])
    band = np.concatenate([r["data"][3] for r in nights])
    night = np.concatenate([np.full(len(r["data"][0]), k) for k, r in enumerate(nights)])
    t = mjd - mjd.min()
    w = 1 / (err**2 + 0.01**2)
    B = _offsets_basis(t, np.char.add(night.astype(str), band.astype(str)), night)
    step = min(0.0005, 0.1 / max(np.ptp(t), 1e-6))
    freqs = np.arange(1 / (1.08 * p0), 1 / (0.92 * p0), step)
    chi, beta = _harmonic_fit(t, B, mag, w, freqs, 3)
    i = int(np.argmin(chi))
    red = float(chi[i]) / max(1, len(t) - B.shape[1] - 6)
    ok = freqs[chi - chi[i] < max(1.0, red)]
    period = 1 / freqs[i]
    period_err = max((1 / ok.min() - 1 / ok.max()) / 2, step * period**2)
    nb = B.shape[1]
    resid = mag - B @ beta[i][:nb]
    grid = np.linspace(0, 1, 400)
    curve = sum(
        beta[i][nb + 2 * h] * np.cos(2 * np.pi * (h + 1) * grid)
        + beta[i][nb + 2 * h + 1] * np.sin(2 * np.pi * (h + 1) * grid)
        for h in range(3)
    )
    fold = ((t / period) % 1, resid, err, band, grid, curve)
    return period, period_err, float(np.ptp(curve)), fold


def _dense_fold_plot(fold, period, status, resource_id):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    phase, resid, err, band, grid, curve = fold
    fig, ax = plt.subplots(figsize=(7, 5))
    for b in np.unique(band):
        sel = band == b
        ax.errorbar(phase[sel], resid[sel], err[sel], fmt="o", ms=3, alpha=0.7, label=str(b))
    ax.plot(grid, curve, "k-")
    ax.invert_yaxis()
    ax.set_xlabel("rotational phase")
    ax.set_ylabel("relative mag")
    ax.set_title(f"{resource_id}  P_rot={period * 1440:.2f} min  ({status})")
    ax.legend(fontsize=8)
    out = Path(tempfile.gettempdir()) / f"periodfind_{resource_id}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


def _dense_night_search(mjd, mag, err, band, resource_id):
    """Search each dense night on its own and keep periods that repeat on two nights."""
    nights = [
        r
        for idx in _night_groups(mjd)
        if (r := _search_night(mjd[idx], mag[idx], err[idx], band[idx])) is not None
    ]
    good = [r for r in nights if _night_passes(r)]
    agree = max(
        ([b for b in good if abs(b["period"] / a["period"] - 1) < 0.03] for a in good),
        key=len,
        default=[],
    )
    if len(agree) >= 2:
        status = "confirmed"
    elif good:
        status = "single_night" if len(good) == 1 else "inconsistent"
        agree = [min(good, key=lambda r: r["fap"])]
    else:
        return {
            "status": "success",
            "message": f"No significant period in {len(nights)} dense nights",
            "results": {"period_status": "none", "n_dense_nights": len(nights)},
            "annotations": [
                {
                    "origin": "periodfind",
                    "data": {"period_algorithm": "dense_nights", "period_status": "none"},
                }
            ],
        }

    p0 = float(np.median([r["period"] for r in agree]))
    period, period_err, amp, fold = _joint_fit(agree, p0)
    return {
        "status": "success",
        "message": f"P={period * 1440:.2f} min ({status}, {len(agree)} nights)",
        "results": {
            "period_status": status,
            "period_days": period,
            "period_minutes": period * 1440,
            "period_err_minutes": period_err * 1440,
            "amplitude_mag": amp,
            "fap_best": min(r["fap"] for r in agree),
            "n_dense_nights": len(nights),
            "n_nights_agree": len(agree),
        },
        "annotations": [
            {
                "origin": "periodfind",
                "data": {
                    "period": period,
                    "period_algorithm": "dense_nights",
                    "period_status": status,
                    "period_nights": len(agree),
                    "period_amplitude": amp,
                },
            }
        ],
        "plot_file": str(p) if (p := _dense_fold_plot(fold, period, status, resource_id)) else None,
    }


def insufficient_data_reason(payload: dict) -> str | None:
    """Why no period search can run on this payload, or None."""
    params = payload.get("analysis_parameters") or {}
    if str(params.get("algorithm", "")).lower() == "dense_nights":
        mjd = _parse_photometry(payload)[0]
        if not _night_groups(mjd):
            return f"Need a night with >={_MIN_NIGHT_POINTS} detections for a period."
        return None
    n = count_detections(payload)
    return f"Need >=10 detections for a period; have {n}." if n < 10 else None


def run_from_skyportal_inputs(inputs: dict, resource_id: str = "obj") -> dict:
    params = inputs.get("analysis_parameters") or {}
    reason = insufficient_data_reason(inputs)
    if reason:
        return {"status": "failure", "message": reason}
    mjd, mag, err, band, pred = _parse_photometry(inputs)
    if str(params.get("algorithm", "")).lower() == "dense_nights":
        return _dense_night_search(mjd, mag, err, band, resource_id)

    cc = str(params.get("color_correct", "true")).strip().lower() not in ("false", "0", "no")
    resid, detrend_method = _detrend(mag, band, pred, color_correct=cc)

    # Drop gross photometric outliers (bad subtractions show up as multi-mag
    # residuals) that otherwise seed spurious CE minima.
    med = np.median(resid)
    mad = float(np.median(np.abs(resid - med))) * 1.4826
    if mad > 0:
        keep = np.abs(resid - med) <= _num(params, "clip_sigma", 5.0) * mad
        mjd, resid, band = mjd[keep], resid[keep], band[keep]

    import periodfind

    periodfind.set_device(str(params.get("device", "cpu")))
    finder, algo = _finder(str(params.get("algorithm", "conditional_entropy")))

    min_p = _num(params, "min_period", _DEFAULT_MIN_PERIOD)
    max_p = _num(params, "max_period", _DEFAULT_MAX_PERIOD)
    # Uniform in frequency with resolution tied to the baseline (SCoPe convention):
    # df = 1/(samples_per_peak * baseline). Even resolution, no long-period pileup.
    baseline = float(np.max(mjd) - np.min(mjd)) or 1.0
    spp = _num(params, "samples_per_peak", _DEFAULT_SAMPLES_PER_PEAK)
    f_lo, f_hi = 1.0 / max_p, 1.0 / min_p
    df = 1.0 / (spp * baseline)
    freqs = f_lo + df * np.arange(int(np.ceil((f_hi - f_lo) / df)))
    periods = (1.0 / freqs).astype(np.float32)
    period_dts = np.array([0.0], dtype=np.float32)

    times = [np.asarray(mjd, dtype=np.float32)]
    mags = [np.asarray(resid, dtype=np.float32)]

    # Peaks come back best-first, so peaks[0] is the top period regardless of
    # whether the statistic is maximised (AOV/LS) or minimised (CE). Pull many so
    # a real peak survives after alias rejection.
    peaks = finder.calc(times, mags, periods, period_dts, output="peaks", n_peaks=64, center=True)
    curve_peaks = peaks[0] if peaks else []
    if not curve_peaks:
        return {"status": "failure", "message": "No period peaks found."}

    # Drop sidereal/solar-day aliases unless masking is disabled; keep the best
    # surviving peak. Fall back to the raw best if everything is aliased.
    if str(params.get("mask_aliases", "true")).strip().lower() not in ("false", "0", "no"):
        tol = _num(params, "alias_tol", 0.02)
        kept = [p for p in curve_peaks if not _is_daily_alias(float(p.params[0]), tol)]
        curve_peaks = kept or curve_peaks

    best = curve_peaks[0]
    # The best phase-folding period. An asteroid light curve is usually
    # double-peaked, so the rotation period is this one (folds both maxima) or,
    # if the fit locked onto a single peak, twice it. Report the folding period;
    # note the 2x alternative rather than blindly doubling.
    period = float(best.params[0])

    plot_file = _phase_fold_plot(mjd, resid, band, period, resource_id, algo)

    results = {
        "period_days": period,
        "period_hours": period * 24.0,
        "period_double_peaked_hours": 2.0 * period * 24.0,
        "statistic_value": float(best.value),
        "algorithm": algo,
        "detrend": detrend_method,
        "n_detections": int(len(mjd)),
        "period_range_days": [min_p, max_p],
        "top_periods_days": [float(p.params[0]) for p in curve_peaks[:5]],
    }
    # The source page folds on an annotation whose data has a `period` key (days).
    annotations = [
        {
            "origin": "periodfind",
            "data": {
                "period": period,
                "period_algorithm": algo,
                "period_statistic": float(best.value),
            },
        }
    ]
    return {
        "status": "success",
        "message": f"P={period * 24:.3f} h ({algo})",
        "results": results,
        "annotations": annotations,
        "plot_file": str(plot_file) if plot_file else None,
    }


def _phase_fold_plot(mjd, resid, band, period, resource_id, algo):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    phase = (np.asarray(mjd) % period) / period
    fig, ax = plt.subplots(figsize=(7, 5))
    for b in np.unique(band):
        sel = band == b
        # Two cycles, for readability of the folded shape.
        ax.plot(
            np.concatenate([phase[sel], phase[sel] + 1.0]),
            np.concatenate([resid[sel], resid[sel]]),
            "o",
            ms=3,
            alpha=0.7,
            label=str(b),
        )
    ax.invert_yaxis()  # brighter up
    ax.set_xlabel("phase")
    ax.set_ylabel("detrended mag")
    ax.set_title(f"{resource_id}  P_rot={period * 24:.3f} h  ({algo})")
    ax.legend(fontsize=8)
    out = Path(tempfile.gettempdir()) / f"periodfind_{resource_id}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out


def count_detections(payload: dict) -> int:
    """Finite-magnitude detection count (mirrors the fiesta bridge's guard)."""
    return int(len(_parse_photometry(payload)[0]))
