"""GW-kilonova physics coupling and pragmatic IRLS hyperbolic noise weighting.

Kept self-contained with lazy numpy/scipy/jax imports so the plugin's host-side
tests can import this module in a lightweight environment.
"""

from __future__ import annotations

import math
from typing import Any

# GPS epoch (1980-01-06T00:00:00 UTC) as MJD + 18 leap seconds (valid 2017+).
_GPS_EPOCH_MJD = 44244.0
_GPS_LEAP_SECONDS = 18.0
_C_KM_S = 299792.458
_H0_PLANCK18 = 67.4
_OMEGA_M_PLANCK18 = 0.315
_Q0 = (1.5 * _OMEGA_M_PLANCK18) - 1.0

DEFAULT_EJECTA_BOUNDS: dict[str, tuple[float, float]] = {
    "log10_mej_dyn": (-4.0, -1.30103),
    "v_ej_dyn": (0.12, 0.35),
    "log10_mej_wind": (-4.0, -0.5502),
}


def gps_to_mjd(gps: float) -> float:
    """Convert GPS seconds to UTC MJD."""
    return _GPS_EPOCH_MJD + (float(gps) - _GPS_LEAP_SECONDS) / 86400.0


def luminosity_distance_to_redshift(d_L_mpc: Any) -> Any:
    """Low-z Hubble-law inverse z(d_L) accurate to <1% for BNS distances (<500 Mpc)."""
    import jax.numpy as jnp

    d_H = _C_KM_S / _H0_PLANCK18
    x = jnp.maximum(d_L_mpc, 0.0) / d_H
    c1 = 0.5 * (1.0 - _Q0)
    return jnp.where(
        c1 != 0.0,
        (-1.0 + jnp.sqrt(jnp.maximum(1.0 + 4.0 * c1 * x, 0.0))) / (2.0 * c1),
        x,
    )


def inclination_gw_to_em(iota: Any) -> Any:
    """Fold GW orbital inclination iota in [0, pi] onto KN viewing angle [0, pi/2]."""
    import jax.numpy as jnp

    return jnp.minimum(iota, jnp.pi - iota)


def love_c_compactness(lam: Any) -> Any:
    """Yagi & Yunes (2017) quasi-universal C(Lambda) fit."""
    import jax.numpy as jnp

    ln_l = jnp.log(jnp.clip(lam, 1.0, 1e6))
    c = 0.360 - 0.0355 * ln_l + 0.000705 * ln_l * ln_l
    return jnp.clip(c, 0.08, 0.35)


def bns_ejecta_from_gw(
    M_c: Any,
    q: Any,
    lambda_1: Any,
    lambda_2: Any,
    *,
    alpha_disk: Any = 0.3,
    c_wind_floor: float = 1e-4,
) -> dict[str, Any]:
    """Krüger & Foucart (2020) BNS dynamical and disk-wind ejecta scaling relations."""
    import jax.numpy as jnp

    eta = q / ((1.0 + q) ** 2)
    m_tot = M_c / jnp.power(jnp.maximum(eta, 1e-6), 0.6)
    m1 = m_tot / (1.0 + q)
    m2 = m1 * q

    c1 = love_c_compactness(lambda_1)
    c2 = love_c_compactness(lambda_2)

    a, b, c, n_exp = -9.3335, 114.17, -337.56, 1.5465
    t1 = m1 * (a / c1 + b * ((m2 / m1) ** n_exp) + c * c1)
    t2 = m2 * (a / c2 + b * ((m1 / m2) ** n_exp) + c * c2)
    m_dyn = jnp.maximum(1e-3 * (t1 + t2), 1e-5)

    v_rho = -0.219479 * (m1 / m2) * (1.0 + (-0.444836) * c1) + (
        -0.219479 * (m2 / m1) * (1.0 + (-0.444836) * c2)
    )
    v_dyn = jnp.clip(jnp.sqrt(jnp.maximum(v_rho**2 + 0.15**2, 0.01)), 0.12, 0.35)

    m_disk = m1 * jnp.power(jnp.maximum(5.0 * c1 - 0.5425, 1e-4), -3.0) * 1e-3
    m_disk = jnp.clip(m_disk, 5e-4, 0.3)
    m_wind = jnp.maximum(alpha_disk * m_disk, c_wind_floor)

    return {
        "log10_mej_dyn": jnp.log10(m_dyn),
        "v_ej_dyn": v_dyn,
        "log10_mej_wind": jnp.log10(m_wind),
    }


def couple_extrinsic(p: dict[str, Any], *, fixed_redshift: float | None = None) -> dict[str, Any]:
    """Map shared (d_L, iota) + free KN ejecta parameters to FIESTA inputs."""
    import jax.numpy as jnp

    out = dict(p)
    d_L = p["d_L"]
    out["luminosity_distance"] = d_L
    out["inclination_EM"] = inclination_gw_to_em(p["iota"])
    z_dl = luminosity_distance_to_redshift(d_L)
    if fixed_redshift is None:
        out["redshift"] = z_dl
    else:
        fz = jnp.asarray(fixed_redshift, dtype=jnp.asarray(d_L).dtype)
        out["redshift"] = jnp.where(fz > 0.0, fz, z_dl)
    return out


def couple_bns_ejecta(
    p: dict[str, Any],
    *,
    fixed_redshift: float | None = None,
    ejecta_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Couple both extrinsic (d_L, iota) and intrinsic BNS (M_c, q, Lambda) -> KN ejecta."""
    import jax.numpy as jnp

    out = couple_extrinsic(p, fixed_redshift=fixed_redshift)
    ej = bns_ejecta_from_gw(
        p["M_c"],
        p["q"],
        p["lambda_1"],
        p["lambda_2"],
        alpha_disk=p.get("alpha_disk", 0.3),
    )
    bounds = ejecta_bounds or DEFAULT_EJECTA_BOUNDS
    for k, val in ej.items():
        if k in bounds:
            lo, hi = bounds[k]
            val = jnp.clip(val, lo, hi)
        out[k] = val
    return out


# ---------------------------------------------------------------------------
# Pragmatic fixed-shape IRLS hyperbolic noise model (zero-mod gwsl effective PSD)
# ---------------------------------------------------------------------------


def log_kve_half_int(n: int, x: Any) -> Any:
    """Exact log(exp(x) * K_{n + 1/2}(x)) via finite polynomial in 1/x (no SciPy/GSL)."""
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    inv_2x = 0.5 / np.maximum(x, 1e-300)
    poly = np.ones_like(x)
    term = np.ones_like(x)
    for k in range(1, n + 1):
        term = term * ((n + k) * (n - k + 1) / float(k)) * inv_2x
        poly = poly + term
    return 0.5 * math.log(0.5 * math.pi) - 0.5 * np.log(np.maximum(x, 1e-300)) + np.log(poly)


def build_segments(n_freq: int, nsegs: int) -> list[Any]:
    """Split ``n_freq`` frequency bins into ``nsegs`` contiguous index arrays."""
    import numpy as np

    if nsegs < 1 or nsegs > n_freq:
        raise ValueError(f"nsegs must be in [1, {n_freq}], got {nsegs}")
    return [np.asarray(s, dtype=np.int64) for s in np.array_split(np.arange(n_freq), nsegs)]


def exact_hyperbolic_logl_from_yy(
    yy: Any,
    alpha: Any,
    delta: Any,
    seg_indices: list[Any],
    *,
    per_detector: bool = True,
) -> float:
    """Exact multi-segment hyperbolic noise log-likelihood (HyperWave / 2D-GH model)."""
    import numpy as np

    yy = np.asarray(yy, dtype=np.float64)
    a = np.asarray(alpha, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64)
    if yy.ndim == 1:
        yy = yy[None, :]
        a = a[None, :]
        d = d[None, :]
    n_det = yy.shape[0]
    total = 0.0
    for s_i, idx in enumerate(seg_indices):
        n_s = len(idx)
        for i in range(n_det if per_detector else 1):
            ai = float(a[i, s_i])
            di = float(d[i, s_i])
            ad = ai * di
            yy_seg = yy[i, idx] if per_detector else yy[:, idx]
            total += n_s * (2.0 * math.log(ai) + ad - math.log(2.0 * math.pi) - math.log(1.0 + ad))
            total += float(-ai * np.sum(np.sqrt(di * di + yy_seg)))
    return float(total)


def fit_hyperbolic_shape_1d(yy_seg: Any, *, max_ad: float = 500.0) -> tuple[float, float]:
    """MLE for fixed-shape hyperbolic parameters ``(alpha, delta)`` on one segment."""
    import numpy as np
    from scipy.optimize import minimize

    yy_seg = np.asarray(yy_seg, dtype=np.float64)
    n = yy_seg.size
    mean_yy = float(np.mean(yy_seg))

    def nll(theta: Any) -> float:
        a = math.exp(float(theta[0]))
        d = math.exp(float(theta[1]))
        ad = a * d
        if ad > 1e6 or a > 1e6 or d > 1e6:
            return 1e30
        ll = n * (2.0 * math.log(a) + ad - math.log(1.0 + ad)) - a * float(
            np.sum(np.sqrt(d * d + yy_seg))
        )
        return -ll

    inits = [
        (math.log(1.0 / max(math.sqrt(mean_yy), 1e-3)), math.log(1.0)),
        (math.log(2.0), math.log(10.0)),
        (math.log(10.0), math.log(20.0)),
    ]
    best = None
    for x0 in inits:
        res = minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 400, "xatol": 1e-4})
        if best is None or res.fun < best.fun:
            best = res

    a_hat = math.exp(float(best.x[0]))
    d_hat = math.exp(float(best.x[1]))
    if a_hat * d_hat > max_ad:
        s2 = max(0.5 * mean_yy, 1e-12)
        d_hat = math.sqrt(max_ad * s2)
        a_hat = max_ad / d_hat
    return float(a_hat), float(d_hat)


def fit_fixed_shapes(yy0: Any, nsegs: int = 4) -> tuple[Any, Any, list[Any]]:
    """Fit ``(alpha, delta)`` per detector and frequency segment on fiducial residuals."""
    import numpy as np

    yy0 = np.asarray(yy0, dtype=np.float64)
    if yy0.ndim == 1:
        yy0 = yy0[None, :]
    n_det, n_freq = yy0.shape
    seg_indices = build_segments(n_freq, nsegs)
    alpha = np.empty((n_det, nsegs), dtype=np.float64)
    delta = np.empty((n_det, nsegs), dtype=np.float64)
    for i in range(n_det):
        for s_i, idx in enumerate(seg_indices):
            alpha[i, s_i], delta[i, s_i] = fit_hyperbolic_shape_1d(yy0[i, idx])
    return alpha, delta, seg_indices


def irls_weights_and_effective_psd(
    yy0: Any,
    psd: Any,
    alpha: Any,
    delta: Any,
    seg_indices: list[Any],
) -> tuple[Any, Any]:
    """Compute 1st-order IRLS weights ``2*w1 = alpha / sqrt(delta^2 + yy0)`` and ``S_eff``."""
    import numpy as np

    yy0 = np.asarray(yy0, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    squeezed = yy0.ndim == 1
    if squeezed:
        yy0 = yy0[None, :]
        psd = psd[None, :]
    a = np.asarray(alpha, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
        d = d[None, :]

    two_w1 = np.empty_like(yy0)
    for i in range(yy0.shape[0]):
        for s_i, idx in enumerate(seg_indices):
            ai = a[i, s_i]
            di = d[i, s_i]
            two_w1[i, idx] = ai / np.sqrt(di * di + yy0[i, idx])

    psd_eff = psd / np.maximum(two_w1, 1e-30)
    if squeezed:
        return two_w1[0], psd_eff[0]
    return two_w1, psd_eff


def importance_reweight_ess(logl_exact: Any, logl_approx: Any) -> tuple[Any, float, float]:
    """Normalized importance weights and Kish ESS fraction for exact hyperbolic reweighting."""
    import numpy as np

    log_w = np.asarray(logl_exact, dtype=np.float64) - np.asarray(logl_approx, dtype=np.float64)
    log_w = log_w - float(np.max(log_w))
    w = np.exp(log_w)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or not math.isfinite(w_sum):
        return np.full_like(w, 1.0 / w.size), 0.0, float("nan")
    w = w / w_sum
    ess = 1.0 / float(np.sum(w * w))
    log_z_shift = float(np.max(np.asarray(logl_exact) - np.asarray(logl_approx))) + math.log(
        w_sum / w.size
    )
    return w, ess / w.size, log_z_shift


def make_gwsl_irls_fd(
    fd: Any,
    detectors: list[str],
    h0_by_det: dict[str, Any],
    *,
    nsegs: int = 4,
) -> tuple[Any, Any, Any, list[Any]]:
    """Return a ``gwsl.data.FrequencyData`` copy with IRLS hyperbolic effective PSDs."""
    import numpy as np
    from gwsl.data import FrequencyData

    n_freq = len(fd.f)
    yy0 = np.empty((len(detectors), n_freq), dtype=np.float64)
    psd_arr = np.empty((len(detectors), n_freq), dtype=np.float64)
    for i, det in enumerate(detectors):
        r = np.asarray(fd.data[det], dtype=np.complex128) - np.asarray(
            h0_by_det[det], dtype=np.complex128
        )
        s = np.asarray(fd.psd[det], dtype=np.float64)
        psd_arr[i] = s
        yy0[i] = 4.0 * float(fd.df) * ((r.conj() * r).real / s)

    alpha, delta, seg_indices = fit_fixed_shapes(yy0, nsegs=nsegs)
    _, psd_eff_arr = irls_weights_and_effective_psd(yy0, psd_arr, alpha, delta, seg_indices)
    psd_eff = {det: psd_eff_arr[i] for i, det in enumerate(detectors)}
    fd_eff = FrequencyData(fd.f, fd.df, fd.data, psd_eff, fd.t_start)
    return fd_eff, alpha, delta, seg_indices
