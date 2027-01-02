"""SkyPortal-AnalysisService -> joint GW + kilonova inference bridge.

Combines ``gw-speed-limit`` (Rung 8 compiled aligned-spin relative-binning
``CompiledLikelihood`` for IMRPhenomD_NRTidalv2, fixed candidate RA/Dec) with
FIESTA's neural kilonova surrogate (``Bu2026_MLP``) inside ``gwsl.latent`` (or
``blackjax``) nested sampling. Outputs joint posteriors, coincidence Bayes
factor ``ln B_assoc = ln Z_joint - (ln Z_GW + ln Z_KN)``, and a per-filter
``model_lightcurve`` for SkyPortal's photometry plot.

Heavy dependencies (``jax``, ``gwsl``, ``fiesta``, ``astropy``, ``gwpy``) are
imported lazily so this module loads in the plugin's lightweight test env.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

DEFAULTS: dict[str, Any] = {
    "source": "Bu2026_MLP",
    "surrogate_dir": None,
    "detectors": ["H1", "L1", "V1"],
    # "gwdatafind" fetches IGWN frames over OSDF (needs IGWN AP + scitoken);
    # "gwosc" fetches public open data via gwpy.
    "data_source": "gwdatafind",
    "gwdatafind_host": "datafind.igwn.org",
    "frametype": None,
    "channel": None,
    "time_format": "gps",
    "duration": 128.0,
    "psd_seconds": 512.0,
    "f_min": 23.0,
    "f_max": 1024.0,
    "f_ref": 20.0,
    "sample_rate": 4096,
    "waveform": "IMRPhenomD_NRTidalv2",
    "epsilon": 0.3,
    "df_max": 4.0,
    "coupling": "extrinsic",  # "extrinsic" or "coupled" (Kruger & Foucart 2020)
    "sampler": "latent",  # "latent" or "blackjax"
    "n_live": 1024,
    "n_delete": 512,
    "dlogz": 0.2,
    "single_precision": True,
    # Radiative-transfer kilonova models carry ~0.5-1.0 mag zero-point systematics.
    "error_budget": 0.75,
    "tmin": 0.3,
    "tmax": 10.0,
    "irls_hyperbolic": False,
    "irls_nsegs": 4,
    "compute_bayes_factor": True,
    "calibration": False,
    "seed": 1,
    # Default BNS prior bounds when not using gwsl's published catalogue entry.
    "m_c_min": 1.15,
    "m_c_max": 1.25,
    "q_min": 0.5,
    "chi_max": 0.05,
    "lambda_max": 5000.0,
    "d_l_min": 1.0,
    "d_l_max": 300.0,
    # SkyPortal truncates GCN dateobs to whole seconds, so allow +/-1 s by default
    # and run gwsl's matched-filter search across that window to center the fiducial.
    "t_c_window": 1.0,
    "search_fiducial": True,
}


def _truthy(v: Any) -> bool:
    return v is True or str(v).strip().lower() in ("true", "t", "1", "yes")


def _enable_x64_ctx():
    import jax

    return jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64


def _params(payload: dict[str, Any]) -> dict[str, Any]:
    req = payload.get("analysis_parameters") or {}
    params = {**DEFAULTS, **req}
    gcn = payload.get("gcn_event") or {}
    if gcn.get("gps") is not None and params.get("trigger_time") is None:
        params["trigger_time"] = float(gcn["gps"])
        params["time_format"] = "gps"
    if params.get("trigger_time") is None and (params.get("gcn_dateobs") or gcn.get("dateobs")):
        import datetime as dt
        import re

        raw = str(params.get("gcn_dateobs") or gcn.get("dateobs")).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        raw = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1) + "000000")[:6], raw, count=1)
        try:
            parsed = dt.datetime.fromisoformat(raw)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            gps_epoch = dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)
            params["trigger_time"] = (parsed - gps_epoch).total_seconds() + 18.0
            params["time_format"] = "gps"
        except ValueError:
            pass
    if gcn.get("ra") is not None:
        params.setdefault("ra", gcn["ra"])
    if gcn.get("dec") is not None:
        params.setdefault("dec", gcn["dec"])
    # SkyPortal object payloads may carry top-level ra/dec in degrees.
    for key in ("ra", "dec"):
        if params.get(key) is None and payload.get(key) is not None:
            params[key] = payload[key]
    return params


def _sky_radians(params: dict[str, Any]) -> tuple[float | None, float | None]:
    """Return ``(ra_rad, dec_rad)``; interprets SkyPortal degree inputs by default."""
    ra = params.get("ra")
    dec = params.get("dec")
    if ra is None or dec is None:
        return None, None
    ra_f, dec_f = float(ra), float(dec)
    units = str(params.get("sky_units", "deg")).strip().lower()
    if units == "rad":
        return ra_f, dec_f
    return math.radians(ra_f), math.radians(dec_f)


def _to_gps(value: float, time_format: str) -> float:
    if str(time_format).lower() == "mjd":
        from astropy.time import Time

        return float(Time(float(value), format="mjd").gps)
    return float(value)


def insufficient_data_reason(inputs: dict[str, Any]) -> str | None:
    """Fast submit-side preflight: fail early if photometry or GW trigger is missing."""
    params = _params(inputs)
    if _truthy(params.get("dry_run", False)):
        return None
    gcn = inputs.get("gcn_event") or {}
    has_trigger = (
        params.get("trigger_time") is not None
        or params.get("gcn_dateobs") is not None
        or gcn.get("dateobs") is not None
    )
    if not has_trigger:
        return "gw_kn requires analysis_parameters.trigger_time, gcn_dateobs, or gcn_event.gps."
    # Multi-candidate batch mode validates candidates list instead of top-level photometry.
    candidates = inputs.get("candidates")
    if isinstance(candidates, list):
        if not candidates:
            return "gw_kn batch mode requires a non-empty candidates list."
        return None
    stage_from_sp = _truthy(params.get("stage_from_skyportal", True))
    ra_rad, dec_rad = _sky_radians(params)
    if (ra_rad is None or dec_rad is None) and not (stage_from_sp and inputs.get("resource_id")):
        return "gw_kn requires candidate sky coordinates (ra, dec)."
    phot = inputs.get("photometry")
    if not phot:
        return "gw_kn requires candidate photometry."
    return None


@dataclass(frozen=True)
class KNParamPrior:
    """Uniform 1D prior over a kilonova parameter."""

    name: str
    low: float
    high: float

    def log_prior(self, x: Any) -> Any:
        import jax.numpy as jnp

        val = -math.log(self.high - self.low)
        in_bounds = (x >= self.low) & (x <= self.high)
        return jnp.where(in_bounds, val, -jnp.inf)

    def sample(self, rng: Any, n: int) -> Any:
        return rng.uniform(self.low, self.high, size=n)


DEFAULT_BU2026_EXTRINSIC_PRIORS: tuple[KNParamPrior, ...] = (
    KNParamPrior("log10_mej_dyn", -4.0, -1.30103),
    KNParamPrior("v_ej_dyn", 0.12, 0.35),
    KNParamPrior("Ye_dyn", 0.15, 0.35),
    KNParamPrior("log10_mej_wind", -4.0, -0.5502),
    KNParamPrior("v_ej_wind", 0.05, 0.15),
    KNParamPrior("Ye_wind", 0.20, 0.40),
)

DEFAULT_BU2026_COUPLED_PRIORS: tuple[KNParamPrior, ...] = (
    KNParamPrior("Ye_dyn", 0.15, 0.35),
    KNParamPrior("v_ej_wind", 0.05, 0.15),
    KNParamPrior("Ye_wind", 0.20, 0.40),
    KNParamPrior("alpha_disk", 0.10, 0.50),
)


class JointPrior:
    """``gwsl``-compatible product prior over GW coordinates and KN parameters."""

    def __init__(self, gw_prior: Any, kn_priors: tuple[KNParamPrior, ...]):
        self.gw_prior = gw_prior
        self.kn_priors = tuple(kn_priors)
        self._kn_names = tuple(p.name for p in self.kn_priors)
        self.gw_sampled = tuple(gw_prior.sampled)
        self.sampled = list(self.gw_sampled) + list(self._kn_names)
        self.weights = getattr(gw_prior, "weights", None)

    def box(self, d_hat_max: float = 2000.0) -> dict[str, tuple[float, float]]:
        box_attr = getattr(self.gw_prior, "box")
        b = dict(box_attr(d_hat_max) if callable(box_attr) else box_attr)
        for spec in self.kn_priors:
            b[spec.name] = (spec.low, spec.high)
        return b

    def _split(self, c: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        gw_c = {k: c[k] for k in self.gw_sampled}
        kn_c = {k: c[k] for k in self._kn_names}
        return gw_c, kn_c

    def to_physical(self, c: dict[str, Any], shift: Any = None) -> dict[str, Any]:
        gw_c, kn_c = self._split(c)
        phys = (
            self.gw_prior.to_physical(gw_c)
            if shift is None
            else self.gw_prior.to_physical(gw_c, shift=shift)
        )
        return {**phys, **kn_c}

    def log_prior(self, c: dict[str, Any], shift: Any = None) -> Any:
        gw_c, kn_c = self._split(c)
        lp = (
            self.gw_prior.log_prior(gw_c) if shift is None else self.gw_prior.log_prior(gw_c, shift)
        )
        for spec in self.kn_priors:
            lp = lp + spec.log_prior(kn_c[spec.name])
        return lp

    def sample(self, rng: Any, n: int) -> dict[str, Any]:
        gw_s = self.gw_prior.sample(rng, n)
        for spec in self.kn_priors:
            gw_s[spec.name] = spec.sample(rng, n)
        return gw_s


class KNOnlyPrior:
    """Marginalized KN-only prior over ``(d_L, iota)`` + KN parameters for ``ln Z_KN``."""

    def __init__(self, d_l_bounds: tuple[float, float], kn_priors: tuple[KNParamPrior, ...]):
        self.d_l_bounds = (float(d_l_bounds[0]), float(d_l_bounds[1]))
        self.kn_priors = tuple(kn_priors)
        self.sampled = ["d_L", "iota"] + [p.name for p in self.kn_priors]
        self._log_norm_d_l = math.log((self.d_l_bounds[1] ** 3 - self.d_l_bounds[0] ** 3) / 3.0)

    def box(self) -> dict[str, tuple[float, float]]:
        b = {"d_L": self.d_l_bounds, "iota": (0.0, math.pi)}
        for spec in self.kn_priors:
            b[spec.name] = (spec.low, spec.high)
        return b

    def to_physical(self, c: dict[str, Any]) -> dict[str, Any]:
        return dict(c)

    def log_prior(self, c: dict[str, Any]) -> Any:
        import jax.numpy as jnp

        d_l = c["d_L"]
        iota = c["iota"]
        lo, hi = self.d_l_bounds
        ok = (d_l >= lo) & (d_l <= hi) & (iota >= 0.0) & (iota <= math.pi)
        lp_d = 2.0 * jnp.log(jnp.maximum(d_l, 1e-30)) - self._log_norm_d_l
        lp_i = jnp.log(jnp.maximum(0.5 * jnp.sin(iota), 1e-30))
        lp = jnp.where(ok, lp_d + lp_i, -jnp.inf)
        for spec in self.kn_priors:
            lp = lp + spec.log_prior(c[spec.name])
        return lp


class JointLikelihood:
    """Sum of a ``gwsl`` GW likelihood and a FIESTA kilonova likelihood."""

    def __new__(
        cls,
        gw_likelihood: Callable,
        kn_likelihood: Callable,
        couple_fn: Callable[[dict], dict],
        *,
        kn_x64: bool = False,
    ):
        if cls is JointLikelihood and hasattr(gw_likelihood, "with_shift"):
            return super().__new__(_ShiftedJointLikelihood)
        return super().__new__(cls)

    def __init__(
        self,
        gw_likelihood: Callable,
        kn_likelihood: Callable,
        couple_fn: Callable[[dict], dict],
        *,
        kn_x64: bool = False,
    ):
        self.gw_likelihood = gw_likelihood
        self.kn_likelihood = kn_likelihood
        self.couple_fn = couple_fn
        self.kn_x64 = bool(kn_x64)

    def _eval_kn(self, p: dict[str, Any], target_dtype: Any) -> Any:
        import jax.numpy as jnp

        enable_x64 = _enable_x64_ctx()
        with enable_x64(self.kn_x64):
            kn_dtype = jnp.float64 if self.kn_x64 else jnp.float32
            p_kn = {k: jnp.asarray(v, dtype=kn_dtype) for k, v in p.items()}
            ll_kn = self.kn_likelihood(self.couple_fn(p_kn))
        return jnp.asarray(ll_kn, dtype=target_dtype)

    def __call__(self, p: dict[str, Any]) -> Any:
        import jax.numpy as jnp

        ll_gw = self.gw_likelihood(p)
        return ll_gw + self._eval_kn(p, jnp.asarray(ll_gw).dtype)


class _ShiftedJointLikelihood(JointLikelihood):
    """Exposes ``with_shift`` when wrapping ``gwsl.kernels.aligned.CompiledLikelihood``."""

    def with_shift(self, p: dict[str, Any]) -> tuple[Any, Any]:
        import jax.numpy as jnp

        ll_gw, shift = self.gw_likelihood.with_shift(p)
        p_shifted = {**p, "t_c": p["t_c"] + shift} if "t_c" in p else p
        return ll_gw + self._eval_kn(p_shifted, jnp.asarray(ll_gw).dtype), shift


def _strain_to_frequency_data(
    strain_by_det: dict[str, Any],
    *,
    trigger_gps: float,
    duration: float,
    f_min: float,
    f_max: float,
    sample_rate: int,
    post_trigger: float = 2.0,
) -> Any:
    """Window and FFT time-domain GW strain + Welch PSD into ``gwsl.data.FrequencyData``."""
    import numpy as np
    from gwsl.data import FrequencyData
    from scipy.signal import welch
    from scipy.signal.windows import tukey

    t_start = trigger_gps + post_trigger - duration
    t_end = t_start + duration
    n_seg = int(round(duration * sample_rate))
    dt = 1.0 / sample_rate
    freqs_full = np.fft.rfftfreq(n_seg, d=dt)
    mask = (freqs_full >= f_min) & (freqs_full <= f_max)
    f = freqs_full[mask]
    df = 1.0 / duration
    win = tukey(n_seg, alpha=min(0.4 / duration, 0.1))

    data_fd: dict[str, Any] = {}
    psd_fd: dict[str, Any] = {}
    for det, ts in strain_by_det.items():
        if int(round(ts.sample_rate.value)) != sample_rate:
            ts = ts.resample(sample_rate)
        seg = ts.crop(t_start, t_end).value[:n_seg]
        if len(seg) < n_seg:
            raise ValueError(f"{det} strain segment too short ({len(seg)} < {n_seg})")
        h_f = np.fft.rfft(seg * win) * dt
        data_fd[det] = h_f[mask]
        # Welch PSD across the full fetched window (4 s segments, median-mean via scipy).
        nperseg = min(int(4 * sample_rate), len(ts.value) // 2)
        fp, sp = welch(ts.value, fs=sample_rate, nperseg=nperseg, average="median")
        psd_fd[det] = np.interp(f, fp, sp)

    return FrequencyData(f, df, data_fd, psd_fd, t_start)


def _weighted_median(values: Any, weights: Any) -> float:
    """Weighted 50th percentile of 1D samples."""
    import numpy as np

    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    if x.size == 0:
        raise ValueError("cannot compute weighted median of empty array")
    if x.size == 1:
        return float(x[0])
    order = np.argsort(x)
    x_s = x[order]
    w_s = w[order]
    w_sum = float(np.sum(w_s))
    if w_sum <= 0.0:
        return float(np.median(x_s))
    # Midpoint CDF matches unbiased weighted quantiles for both uniform and skewed weights.
    cdf = (np.cumsum(w_s) - 0.5 * w_s) / w_sum
    return float(np.interp(0.5, cdf, x_s))


def _load_gw_fd(params: dict[str, Any], outdir: Path) -> dict[str, Any]:
    """Fetch GW strain once for a trigger and return FrequencyData + trigger metadata."""
    from gwsl.prior import Bounds

    data_source = str(params["data_source"]).strip().lower()
    f_ref = float(params["f_ref"])
    detectors = list(params["detectors"])
    trigger_gps = _to_gps(float(params["trigger_time"]), str(params["time_format"]))
    duration = float(params["duration"])
    psd_seconds = float(params["psd_seconds"])
    sample_rate = int(params["sample_rate"])
    t_c_window = float(params["t_c_window"])
    post_trigger = max(2.0, t_c_window + 1.0)
    fetch_start = trigger_gps + post_trigger - max(duration, psd_seconds)
    fetch_end = trigger_gps + max(16.0, post_trigger + 4.0)
    strain_by_det: dict[str, Any] = {}

    if data_source == "gwdatafind":
        from gwpy.timeseries import TimeSeries

        try:
            from . import igwn_strain
        except ImportError:
            import igwn_strain  # shipped per-job

        frame_dir = outdir / "frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        for det in detectors:
            ft = igwn_strain.per_ifo(params, "frametype", "{ifo}_HOFT_C00", det)
            ch = igwn_strain.per_ifo(params, "channel", "{ifo}:GDS-CALIB_STRAIN", det)
            local_files = igwn_strain.fetch_frames(
                det[0],
                ft,
                fetch_start,
                fetch_end,
                frame_dir,
                host=str(params["gwdatafind_host"]),
            )
            if not local_files:
                continue
            strain_by_det[det] = TimeSeries.read(local_files, ch, start=fetch_start, end=fetch_end)
    elif data_source == "gwosc":
        from gwpy.timeseries import TimeSeries

        for det in detectors:
            strain_by_det[det] = TimeSeries.fetch_open_data(det, fetch_start, fetch_end, cache=True)
    else:
        raise ValueError(f"Unsupported data_source: {data_source!r}")

    if not strain_by_det:
        raise RuntimeError(f"No GW strain available for {detectors} around GPS {trigger_gps:.2f}")
    detectors = list(strain_by_det.keys())
    fd = _strain_to_frequency_data(
        strain_by_det,
        trigger_gps=trigger_gps,
        duration=duration,
        f_min=float(params["f_min"]),
        f_max=float(params["f_max"]),
        sample_rate=sample_rate,
        post_trigger=post_trigger,
    )
    bounds = Bounds(
        M_c=(float(params["m_c_min"]), float(params["m_c_max"])),
        q_min=float(params["q_min"]),
        a_max=float(params["chi_max"]),
        d_L=(float(params["d_l_min"]), float(params["d_l_max"])),
        t_c=(-t_c_window, t_c_window),
    )
    lambda_max = float(params["lambda_max"])
    if _truthy(params.get("search_fiducial", True)):
        import numpy as np
        from gwsl.search import matched_filter, template_bank

        # BNS-tuned bank (fine M_c grid, non-spinning); keep only the loudest detector's
        # arrival time so weak detectors cannot lock onto noise peaks.
        q_grid = (0.9,) if bounds.q_min <= 0.9 else (float(bounds.q_min),)
        bank = template_bank(bounds.M_c, bounds.q_min, step=1e-4, q=q_grid, chi=(0.0,))
        mf = matched_filter(
            fd,
            detectors,
            trigger_gps - fd.t_start,
            f_ref,
            window=t_c_window + 0.05,
            f_max=1024.0,
            batch=32,
        )
        rho2, arrival = (np.asarray(x) for x in mf(*bank))
        j = int(np.argmax(rho2.sum(axis=1)))
        loudest_idx = int(np.argmax(rho2[j]))
        fiducial = {
            "M_c": float(params.get("fiducial_m_c", bank[0][j])),
            "q": float(params.get("fiducial_q", bank[1][j])),
            "chi_1": float(bank[2][j]),
            "chi_2": float(bank[2][j]),
            "lambda_1": 0.0,
            "lambda_2": 0.0,
        }
        loudest_arrival = (detectors[loudest_idx], float(arrival[j, loudest_idx]))
    else:
        mc_mid = 0.5 * (float(params["m_c_min"]) + float(params["m_c_max"]))
        fiducial = {
            "M_c": float(params.get("fiducial_m_c", mc_mid)),
            "q": float(params.get("fiducial_q", 0.9)),
            "chi_1": 0.0,
            "chi_2": 0.0,
            "lambda_1": 0.0,
            "lambda_2": 0.0,
        }
        loudest_arrival = None

    return {
        "fd": fd,
        "detectors": detectors,
        "trigger_gps": trigger_gps,
        "f_ref": f_ref,
        "fiducial": fiducial,
        "bounds": bounds,
        "lambda_max": lambda_max,
        "calibration": None,
        "data_source": data_source,
        "loudest_arrival": loudest_arrival,
    }


def _build_gw_for_sky(
    gw_data: dict[str, Any],
    params: dict[str, Any],
    ra_rad: float | None,
    dec_rad: float | None,
):
    """Build ``(gw_like, gw_coords, ra_rad, dec_rad, meta)`` for one candidate sky location."""
    import jax.numpy as jnp
    import numpy as np
    from gwsl.coordinates import SamplingCoordinates, linear_free_shift, network_weights
    from gwsl.detectors import detector, response, sidereal_time
    from gwsl.kernels.aligned import binned_likelihood as compiled_binned_likelihood
    from gwsl.prior import TidalPrior
    from gwsl.waveforms import AMPLITUDE_PHASE

    try:
        from .gw_kn_physics import make_gwsl_irls_fd
    except ImportError:
        from gw_kn_physics import make_gwsl_irls_fd  # shipped per-job

    fd = gw_data["fd"]
    detectors = gw_data["detectors"]
    trigger_gps = gw_data["trigger_gps"]
    f_ref = gw_data["f_ref"]
    fiducial = gw_data["fiducial"]
    waveform = str(params["waveform"])

    if ra_rad is None or dec_rad is None:
        raise ValueError("ra and dec are required to build GW likelihood")

    gmst = sidereal_time(trigger_gps)
    delays = {
        det: float(response(detector(det), ra_rad, dec_rad, 0.0, gmst)[2]) for det in detectors
    }
    if gw_data.get("loudest_arrival") is not None:
        loudest_det, loudest_t = gw_data["loudest_arrival"]
        t_geo = loudest_t - delays[loudest_det]
    else:
        t_geo = trigger_gps - fd.t_start
    t_detectors = {det: float(t_geo + delays[det]) for det in detectors}

    meta: dict[str, Any] = {"detectors": detectors, "data_source": gw_data["data_source"]}
    fd_active = fd
    if _truthy(params.get("irls_hyperbolic", False)):
        amp, psi = AMPLITUDE_PHASE[waveform](jnp.asarray(fd.f), fiducial, f_ref)
        h_unit = np.array(amp, dtype=float) * np.exp(1j * np.array(psi, dtype=float))
        h0_by_det = {}
        for det in detectors:
            h_shift = h_unit * np.exp(-2j * np.pi * fd.f * t_detectors[det])
            d_arr, s_arr = fd.data[det], fd.psd[det]
            hh = float(4.0 * fd.df * np.sum((h_shift.conj() * h_shift).real / s_arr))
            dh = complex(4.0 * fd.df * np.sum(h_shift.conj() * d_arr / s_arr))
            h0_by_det[det] = (dh / max(hh, 1e-300)) * h_shift
        fd_active, alpha, delta, _ = make_gwsl_irls_fd(
            fd, detectors, h0_by_det, nsegs=int(params["irls_nsegs"])
        )
        meta["irls_min_alpha_delta"] = {
            d: round(float(np.min(alpha[i] * delta[i])), 3) for i, d in enumerate(detectors)
        }

    gw_like = compiled_binned_likelihood(
        fd_active,
        detectors,
        trigger_gps,
        f_ref,
        fiducial,
        t_detectors,
        epsilon=float(params["epsilon"]),
        df_max=float(params["df_max"]),
        waveform=waveform,
        calibration=gw_data["calibration"],
    )
    prior = TidalPrior(gw_data["bounds"], gw_data["lambda_max"], ra_rad, dec_rad)
    weights = network_weights(fd_active, detectors)
    shift = linear_free_shift(**gw_like.linear_free, waveform=waveform, f_ref=f_ref)
    coords = SamplingCoordinates(prior, weights, gmst, shift)
    return gw_like, coords, ra_rad, dec_rad, meta


def _fetch_gw_stage(params: dict[str, Any], outdir: Path):
    """Build ``(gw_like, gw_coords, trigger_gps, ra_rad, dec_rad, meta)``."""
    gw_data = _load_gw_fd(params, outdir)
    ra_rad, dec_rad = _sky_radians(params)
    gw_like, coords, ra_rad, dec_rad, meta = _build_gw_for_sky(gw_data, params, ra_rad, dec_rad)
    return gw_like, coords, gw_data["trigger_gps"], ra_rad, dec_rad, meta


_DET_BUCKET_MIN = 64
_UL_BUCKET_MIN = 32
_SURROGATE_CACHE: dict[tuple, Any] = {}
_JOINT_SAMPLER_CACHE: dict[tuple, tuple[Any, Any]] = {}
_KN_SAMPLER_CACHE: dict[tuple, tuple[Any, Any]] = {}


class _AlreadyCompiled:
    def __init__(self, compiled: Any):
        self._compiled = compiled

    def compile(self) -> Any:
        return self._compiled


class _CachingLowered:
    def __init__(self, lowered: Any, cache: dict[tuple, Any], key: tuple):
        self._lowered = lowered
        self._cache = cache
        self._key = key

    def compile(self) -> Any:
        compiled = self._lowered.compile()
        self._cache[self._key] = compiled
        return compiled


class _CachedJit:
    """In-process wrapper around a jax.jit callable for ``gwsl.de._compile``.

    Reuses already-compiled XLA executables across candidates in the same process
    (0 s recompile) while still calling ``.lower().compile()`` on cold starts so
    ``JAX_COMPILATION_CACHE_DIR`` hits across separate jobs.
    """

    def __init__(self, fn: Any):
        self._fn = fn
        self._cache: dict[tuple, Any] = {}

    def lower(self, *args: Any, **static: Any) -> Any:
        key = (
            tuple((getattr(a, "shape", ()), getattr(a, "dtype", type(a))) for a in args),
            tuple(sorted(static.items())),
        )
        compiled = self._cache.get(key)
        if compiled is not None:
            return _AlreadyCompiled(compiled)
        return _CachingLowered(self._fn.lower(*args, **static), self._cache, key)


def _bucket_size(n: int, minimum: int) -> int:
    size = minimum
    while size < n:
        size *= 2
    return size


def _get_surrogate(
    source: str,
    filters: tuple[str, ...],
    surrogate_dir: str | None,
    *,
    single_precision: bool,
) -> Any:
    """Load and cache a FIESTA ``FluxSurrogate`` for ``(source, filters, precision)``."""
    key = (source, surrogate_dir, tuple(filters), bool(single_precision))
    model = _SURROGATE_CACHE.get(key)
    if model is not None:
        return model
    from fiesta.models import FluxSurrogate

    enable_x64 = _enable_x64_ctx()
    with enable_x64(not single_precision):
        model = FluxSurrogate(name=source, filters=list(filters), directory=surrogate_dir)
    _SURROGATE_CACHE[key] = model
    return model


def _pack_em_data(
    em_data: dict[str, Any],
    filters: tuple[str, ...],
    *,
    trigger_mjd: float,
    tmin: float,
    tmax: float,
    error_budget: float,
    det_bucket: int | None = None,
    ul_bucket: int | None = None,
    dtype: Any = None,
) -> tuple[Any, ...]:
    """Pack multi-band photometry into fixed-shape padded JAX arrays with masks."""
    import jax.numpy as jnp
    import numpy as np

    if dtype is None:
        dtype = jnp.float32
    np_dtype = np.float32 if dtype == jnp.float32 else np.float64

    per_filt_det: list[tuple[Any, Any, Any]] = []
    per_filt_ul: list[tuple[Any, Any]] = []
    max_nd = 0
    max_nu = 0
    for filt in filters:
        raw = em_data.get(filt)
        if raw is None or len(raw) == 0:
            per_filt_det.append((np.empty(0), np.empty(0), np.empty(0)))
            per_filt_ul.append((np.empty(0), np.empty(0)))
            continue
        times, mags, errs = np.asarray(raw, dtype=float).T
        rel_t = times - float(trigger_mjd)
        in_win = (rel_t > float(tmin)) & (rel_t < float(tmax))
        rel_t, mags, errs = rel_t[in_win], mags[in_win], errs[in_win]
        if np.any(np.isneginf(errs) | np.isnan(errs)):
            raise ValueError(f"Invalid magnitude uncertainties in filter {filt!r}")
        is_ul = np.isposinf(errs)
        nd = int(np.sum(~is_ul))
        nu = int(np.sum(is_ul))
        max_nd = max(max_nd, nd)
        max_nu = max(max_nu, nu)
        per_filt_det.append((rel_t[~is_ul], mags[~is_ul], errs[~is_ul]))
        per_filt_ul.append((rel_t[is_ul], mags[is_ul]))

    if max_nd == 0:
        raise ValueError("No detections found in the data within [tmin, tmax].")

    n_filt = len(filters)
    n_det_pad = det_bucket or _bucket_size(max_nd, _DET_BUCKET_MIN)
    n_ul_pad = ul_bucket or _bucket_size(max_nu, _UL_BUCKET_MIN)

    t_det = np.ones((n_filt, n_det_pad), dtype=np_dtype)
    mag_det = np.full((n_filt, n_det_pad), 20.0, dtype=np_dtype)
    err_det = np.ones((n_filt, n_det_pad), dtype=np_dtype)
    mask_det = np.zeros((n_filt, n_det_pad), dtype=bool)
    t_ul = np.ones((n_filt, n_ul_pad), dtype=np_dtype)
    mag_ul = np.full((n_filt, n_ul_pad), 22.0, dtype=np_dtype)
    mask_ul = np.zeros((n_filt, n_ul_pad), dtype=bool)

    for i, ((td, md, ed), (tu, mu)) in enumerate(zip(per_filt_det, per_filt_ul)):
        if td.size:
            t_det[i, : td.size] = td
            mag_det[i, : md.size] = md
            err_det[i, : ed.size] = ed
            mask_det[i, : td.size] = True
        if tu.size:
            t_ul[i, : tu.size] = tu
            mag_ul[i, : mu.size] = mu
            mask_ul[i, : tu.size] = True

    return (
        jnp.asarray(t_det, dtype),
        jnp.asarray(mag_det, dtype),
        jnp.asarray(err_det, dtype),
        jnp.asarray(mask_det),
        jnp.asarray(t_ul, dtype),
        jnp.asarray(mag_ul, dtype),
        jnp.asarray(mask_ul),
        jnp.asarray(float(error_budget), dtype),
    )


def _eval_padded_kn_ll(
    kn_model: Any, filters: tuple[str, ...], theta: dict[str, Any], em_packed: tuple
) -> Any:
    """Evaluate FIESTA's exact Gaussian + upper-limit log-likelihood on dynamic padded arrays."""
    import jax
    import jax.numpy as jnp

    times, mag_app = kn_model.predict(theta)
    mag_grid = jnp.stack([mag_app[f] for f in filters], axis=0)
    t_det, mag_det, err_det, mask_det, t_ul, mag_ul, mask_ul, err_budget = em_packed
    mag_est_det = jax.vmap(
        lambda t, m: jnp.interp(t, times, m, left="extrapolate", right="extrapolate")
    )(t_det, mag_grid)
    sigma = jnp.sqrt(err_det**2 + err_budget**2)
    ll_det = jnp.sum(
        jnp.where(
            mask_det,
            -0.5 * ((mag_det - mag_est_det) ** 2) / (sigma**2)
            - 0.5 * jnp.log(2.0 * jnp.pi * sigma**2),
            0.0,
        )
    )
    mag_est_ul = jax.vmap(
        lambda t, m: jnp.interp(t, times, m, left="extrapolate", right="extrapolate")
    )(t_ul, mag_grid)
    ll_ul = jnp.sum(
        jnp.where(
            mask_ul,
            jax.scipy.stats.norm.logsf(mag_ul, mag_est_ul, err_budget),
            0.0,
        )
    )
    return ll_det + ll_ul


def _get_cached_joint_latent_fns(
    *,
    source: str,
    kn_model: Any,
    filters: tuple[str, ...],
    coupling: str,
    gw_keys: tuple[str, ...],
    kn_names: tuple[str, ...],
    n_live: int,
    n_delete: int,
    max_iter: int,
    gw_target: str,
    gw_static_attrs: tuple[tuple[str, Any], ...],
) -> tuple[_CachedJit, _CachedJit]:
    """Return cached ``(run, density)`` with all event and candidate data dynamic."""
    key = (
        source,
        filters,
        coupling,
        gw_keys,
        kn_names,
        int(n_live),
        int(n_delete),
        int(max_iter),
        gw_target,
        gw_static_attrs,
    )
    cached = _JOINT_SAMPLER_CACHE.get(key)
    if cached is not None:
        return cached

    import types

    import jax
    import jax.numpy as jnp
    from gwsl.latent import BLOCK, HEAD, N_BLOCKS, N_CANDIDATES, N_MODES, _sampler

    try:
        from .gw_kn_physics import couple_bns_ejecta, couple_extrinsic
    except ImportError:
        from gw_kn_physics import couple_bns_ejecta, couple_extrinsic  # shipped per-job

    n_gw = len(gw_keys)
    ndim = n_gw + len(kn_names)
    mode_mask = [1.0 if k == "iota" else 0.0 for k in (*gw_keys, *kn_names)]
    attrs_dict = dict(gw_static_attrs)
    chart_stub = types.SimpleNamespace(ndim=ndim)

    def _make_log_density(
        gw_chart,
        gw_arrays,
        det_tensors,
        det_weights,
        sky_scalars,
        chart_lo,
        chart_width,
        em_packed,
        fixed_z,
    ):
        @jax.custom_batching.custom_vmap
        def _gw_dens_point(u_gw):
            out = jax.ShapeDtypeStruct((1,), jnp.float32)
            return jax.ffi.ffi_call(gw_target, out, vmap_method="sequential")(
                u_gw[None].astype(jnp.float32), gw_chart, *gw_arrays, **attrs_dict
            )[0]

        @_gw_dens_point.def_vmap
        def _gw_dens_vmap(axis_size, in_batched, u_gw):
            if not in_batched[0]:
                u_gw = jnp.broadcast_to(u_gw, (axis_size,) + u_gw.shape)
            out = jax.ShapeDtypeStruct((u_gw.shape[0],), jnp.float32)
            return (
                jax.ffi.ffi_call(gw_target, out, vmap_method="sequential")(
                    u_gw.astype(jnp.float32), gw_chart, *gw_arrays, **attrs_dict
                ),
                True,
            )

        gmst, ra, dec = sky_scalars[0], sky_scalars[1], sky_scalars[2]
        phi = ra - gmst
        theta = jnp.float32(0.5 * math.pi) - dec
        u_vec = jnp.array(
            [jnp.cos(phi) * jnp.cos(theta), jnp.cos(theta) * jnp.sin(phi), -jnp.sin(theta)],
            dtype=jnp.float32,
        )
        v_vec = jnp.array([-jnp.sin(phi), jnp.cos(phi), jnp.float32(0.0)], dtype=jnp.float32)

        def log_density(u):
            u32 = u.astype(jnp.float32)
            gw_d = _gw_dens_point(u32[:n_gw])
            c_all = chart_lo + chart_width * u32
            c_gw = {k: c_all[i] for i, k in enumerate(gw_keys)}
            c_kn = {k: c_all[n_gw + i] for i, k in enumerate(kn_names)}
            psi = c_gw["psi"]
            iota = c_gw["iota"]
            m_vec = -u_vec * jnp.sin(psi) - v_vec * jnp.cos(psi)
            n_vec = -u_vec * jnp.cos(psi) + v_vec * jnp.sin(psi)
            fp = jnp.einsum(
                "dij,ij->d", det_tensors, jnp.outer(m_vec, m_vec) - jnp.outer(n_vec, n_vec)
            )
            fc = jnp.einsum(
                "dij,ij->d", det_tensors, jnp.outer(m_vec, n_vec) + jnp.outer(n_vec, m_vec)
            )
            cos_i = jnp.cos(iota)
            r_net = jnp.sqrt(
                jnp.maximum(
                    jnp.sum(det_weights * ((fp * 0.5 * (1.0 + cos_i**2)) ** 2 + (fc * cos_i) ** 2)),
                    jnp.float32(1e-30),
                )
            )
            d_l = c_gw["d_hat"] * (c_gw["M_c"] ** jnp.float32(5.0 / 6.0)) * r_net
            phys = {
                "M_c": c_gw["M_c"],
                "q": jnp.exp(c_gw["lnq"]),
                "lambda_1": c_gw["lambda_1"],
                "lambda_2": c_gw["lambda_2"],
                "d_L": d_l,
                "iota": iota,
                **c_kn,
            }
            mapped = (
                couple_extrinsic(phys, fixed_redshift=fixed_z)
                if coupling == "extrinsic"
                else couple_bns_ejecta(phys, fixed_redshift=fixed_z)
            )
            ll_kn = _eval_padded_kn_ll(kn_model, filters, mapped, em_packed)
            # Uniform KN priors on the unit cube satisfy ln(pi_KN * V_KN) = 0 inside [0, 1].
            return jnp.where(jnp.isfinite(gw_d) & jnp.isfinite(ll_kn), gw_d + ll_kn, -jnp.inf)

        return log_density

    @jax.jit
    def _density(
        u,
        gw_chart,
        gw_arrays,
        det_tensors,
        det_weights,
        sky_scalars,
        chart_lo,
        chart_width,
        em_packed,
        fixed_z,
    ):
        ld = _make_log_density(
            gw_chart,
            gw_arrays,
            det_tensors,
            det_weights,
            sky_scalars,
            chart_lo,
            chart_width,
            em_packed,
            fixed_z,
        )
        return jax.vmap(ld)(u)

    @jax.jit
    def _run(
        rng_key,
        u,
        logl,
        logx0,
        gw_chart,
        gw_arrays,
        det_tensors,
        det_weights,
        sky_scalars,
        chart_lo,
        chart_width,
        em_packed,
        fixed_z,
        dlogz_arr,
    ):
        ld = _make_log_density(
            gw_chart,
            gw_arrays,
            det_tensors,
            det_weights,
            sky_scalars,
            chart_lo,
            chart_width,
            em_packed,
            fixed_z,
        )
        run_fn, _ = _sampler(
            ld,
            chart_stub,
            n_live,
            n_delete,
            jnp.float32,
            HEAD,
            BLOCK,
            N_BLOCKS,
            None,
            N_CANDIDATES,
            2.0,
            1.0,
            N_MODES,
            mode_mask,
            None,
            dlogz_arr,
            max_iter,
            None,
        )
        return run_fn(rng_key, u, logl, logx0)

    pair = (_CachedJit(_run), _CachedJit(_density))
    _JOINT_SAMPLER_CACHE[key] = pair
    return pair


def _get_cached_kn_latent_fns(
    *,
    source: str,
    kn_model: Any,
    filters: tuple[str, ...],
    kn_names: tuple[str, ...],
    n_live: int,
    n_delete: int,
    max_iter: int,
) -> tuple[_CachedJit, _CachedJit]:
    """Return cached ``(_CachedJit(run), _CachedJit(density))`` for extrinsic KN-only evidence."""
    key = (source, filters, kn_names, int(n_live), int(n_delete), int(max_iter))
    cached = _KN_SAMPLER_CACHE.get(key)
    if cached is not None:
        return cached

    import types

    import jax
    import jax.numpy as jnp
    from gwsl.latent import BLOCK, HEAD, N_BLOCKS, N_CANDIDATES, N_MODES, _sampler

    try:
        from .gw_kn_physics import couple_extrinsic
    except ImportError:
        from gw_kn_physics import couple_extrinsic  # shipped per-job

    ndim = 2 + len(kn_names)
    mode_mask = [1.0 if k == "iota" else 0.0 for k in ("d_L", "iota", *kn_names)]
    chart_stub = types.SimpleNamespace(ndim=ndim)

    def _make_log_density(chart_lo, chart_width, d_l_log_norm, log_vol_dl_iota, em_packed, fixed_z):
        def log_density(u):
            u32 = u.astype(jnp.float32)
            c_all = chart_lo + chart_width * u32
            d_l = c_all[0]
            iota = c_all[1]
            kn_c = {k: c_all[2 + i] for i, k in enumerate(kn_names)}
            lp_dl = 2.0 * jnp.log(jnp.maximum(d_l, jnp.float32(1e-30))) - d_l_log_norm
            lp_iota = jnp.log(jnp.maximum(jnp.float32(0.5) * jnp.sin(iota), jnp.float32(1e-30)))
            mapped = couple_extrinsic({"d_L": d_l, "iota": iota, **kn_c}, fixed_redshift=fixed_z)
            ll = _eval_padded_kn_ll(kn_model, filters, mapped, em_packed)
            val = ll + lp_dl + lp_iota + log_vol_dl_iota
            return jnp.where(jnp.isfinite(val), val, -jnp.inf)

        return log_density

    @jax.jit
    def _density(u, chart_lo, chart_width, d_l_log_norm, log_vol_dl_iota, em_packed, fixed_z):
        ld = _make_log_density(
            chart_lo, chart_width, d_l_log_norm, log_vol_dl_iota, em_packed, fixed_z
        )
        return jax.vmap(ld)(u)

    @jax.jit
    def _run(
        rng_key,
        u,
        logl,
        logx0,
        chart_lo,
        chart_width,
        d_l_log_norm,
        log_vol_dl_iota,
        em_packed,
        fixed_z,
        dlogz_arr,
    ):
        ld = _make_log_density(
            chart_lo, chart_width, d_l_log_norm, log_vol_dl_iota, em_packed, fixed_z
        )
        run_fn, _ = _sampler(
            ld,
            chart_stub,
            n_live,
            n_delete,
            jnp.float32,
            HEAD,
            BLOCK,
            N_BLOCKS,
            None,
            N_CANDIDATES,
            2.0,
            1.0,
            N_MODES,
            mode_mask,
            None,
            dlogz_arr,
            max_iter,
            None,
        )
        return run_fn(rng_key, u, logl, logx0)

    pair = (_CachedJit(_run), _CachedJit(_density))
    _KN_SAMPLER_CACHE[key] = pair
    return pair


def _build_joint_bound_args(
    gw_likelihood: Any,
    gw_prior: Any,
    joint_prior: JointPrior,
    joint_box: dict[str, tuple[float, float]],
    d_hat_max: float,
    em_packed: tuple,
    fixed_redshift: float | None,
) -> tuple[Any, ...]:
    """Assemble dynamic float32 JAX array arguments for the cached joint sampler."""
    import jax.numpy as jnp
    import numpy as np
    from gwsl.detectors import detector
    from gwsl.kernels.sampling import chart_array

    gw_box = gw_prior.box(d_hat_max)
    gw_chart = jnp.asarray(chart_array(gw_prior, gw_box), jnp.float32)
    gw_arrays = tuple(jnp.asarray(a) for a in gw_likelihood.stage_arrays)
    det_names = list(gw_prior.weights.keys())
    det_tensors = jnp.asarray(np.stack([detector(d).tensor for d in det_names]), dtype=jnp.float32)
    det_weights = jnp.asarray([float(gw_prior.weights[d]) for d in det_names], dtype=jnp.float32)
    sky_scalars = jnp.asarray(
        [float(gw_prior.gmst), float(gw_prior.prior.ra), float(gw_prior.prior.dec)],
        dtype=jnp.float32,
    )
    chart_lo = jnp.asarray([joint_box[k][0] for k in joint_prior.sampled], dtype=jnp.float32)
    chart_width = jnp.asarray(
        [joint_box[k][1] - joint_box[k][0] for k in joint_prior.sampled], dtype=jnp.float32
    )
    fixed_z = jnp.asarray(float(fixed_redshift or 0.0), dtype=jnp.float32)
    return (
        gw_chart,
        gw_arrays,
        det_tensors,
        det_weights,
        sky_scalars,
        chart_lo,
        chart_width,
        em_packed,
        fixed_z,
    )


def run_joint_pe(
    gw_likelihood: Any,
    gw_prior: Any,
    kn_likelihood: Any,
    kn_priors: tuple[KNParamPrior, ...],
    *,
    coupling: str = "extrinsic",
    fixed_redshift: float | None = None,
    sampler: str = "latent",
    n_live: int = 1024,
    n_delete: int = 512,
    dlogz: float = 0.2,
    max_iter: int = 1000,
    d_hat_max: float = 2000.0,
    seed: int = 1,
    single_precision: bool = True,
    compute_bayes_factor: bool = True,
    log: Callable | None = print,
    _kn_model: Any = None,
    _kn_source: str | None = None,
    _filters: tuple[str, ...] | None = None,
    _em_packed: tuple | None = None,
) -> dict[str, Any]:
    """Run joint GW+KN nested sampling and optional GW-only/KN-only evidence runs."""
    import jax.numpy as jnp

    try:
        from .gw_kn_physics import couple_bns_ejecta, couple_extrinsic
    except ImportError:
        from gw_kn_physics import couple_bns_ejecta, couple_extrinsic  # shipped per-job

    if coupling == "extrinsic":
        couple_fn = lambda p: couple_extrinsic(p, fixed_redshift=fixed_redshift)  # noqa: E731
    elif coupling == "coupled":
        couple_fn = lambda p: couple_bns_ejecta(p, fixed_redshift=fixed_redshift)  # noqa: E731
    else:
        raise ValueError(f"coupling must be 'extrinsic' or 'coupled'; got {coupling!r}")

    joint_prior = JointPrior(gw_prior, kn_priors)
    joint_like = JointLikelihood(
        gw_likelihood, kn_likelihood, couple_fn=couple_fn, kn_x64=not single_precision
    )

    use_cached_latent = (
        sampler == "latent"
        and single_precision
        and hasattr(gw_likelihood, "stage_arrays")
        and _kn_model is not None
        and _filters is not None
        and _em_packed is not None
    )

    if use_cached_latent:
        from gwsl.de import nested_run
        from gwsl.kernels.library import register
        from gwsl.kernels.sampling import (
            _static,
        )
        from gwsl.kernels.sampling import (
            latent_nested_sampling as compiled_gw_latent_ns,
        )

        register()
        joint_box = joint_prior.box(d_hat_max)
        gw_target = f"{gw_likelihood.prefix}_density"
        gw_static_attrs = _static(gw_likelihood.stage_attributes)
        run_jit, dens_jit = _get_cached_joint_latent_fns(
            source=str(_kn_source or "kn"),
            kn_model=_kn_model,
            filters=tuple(_filters),
            coupling=coupling,
            gw_keys=tuple(gw_prior.sampled),
            kn_names=tuple(p.name for p in kn_priors),
            n_live=n_live,
            n_delete=n_delete,
            max_iter=max_iter,
            gw_target=gw_target,
            gw_static_attrs=gw_static_attrs,
        )
        bound = _build_joint_bound_args(
            gw_likelihood, gw_prior, joint_prior, joint_box, d_hat_max, _em_packed, fixed_redshift
        )
        dlogz_arr = jnp.asarray(float(dlogz), jnp.float32)

        def _make_joint(_ld, _chart):
            return (run_jit, (*bound, dlogz_arr), {}), (dens_jit, bound, {})

        joint_res = nested_run(
            _make_joint,
            joint_like,
            joint_prior,
            joint_box,
            n_live,
            n_delete,
            seed,
            dlogz,
            max_iter,
            jnp.float32,
            False,
            log,
            {"sampler": "latent slice, cached joint", "coupling": coupling},
        )

        gw_res = kn_res = None
        if compute_bayes_factor:
            gw_box = gw_prior.box(d_hat_max)
            gw_res = compiled_gw_latent_ns(
                gw_likelihood,
                gw_prior,
                gw_box,
                n_live=n_live,
                n_delete=n_delete,
                mode_keys=["iota"],
                mirrors=False,
                seed=seed,
                dlogz=dlogz,
                max_iter=max_iter,
                log=log,
            )
            if coupling == "extrinsic":
                d_l_bounds = getattr(getattr(gw_prior, "prior", gw_prior), "bounds").d_L
                kn_prior = KNOnlyPrior(d_l_bounds, kn_priors)
                kn_box = kn_prior.box()
                kn_run_jit, kn_dens_jit = _get_cached_kn_latent_fns(
                    source=str(_kn_source or "kn"),
                    kn_model=_kn_model,
                    filters=tuple(_filters),
                    kn_names=tuple(p.name for p in kn_priors),
                    n_live=n_live,
                    n_delete=n_delete,
                    max_iter=max_iter,
                )
                kn_lo = jnp.asarray([kn_box[k][0] for k in kn_prior.sampled], jnp.float32)
                kn_width = jnp.asarray(
                    [kn_box[k][1] - kn_box[k][0] for k in kn_prior.sampled], jnp.float32
                )
                d_l_log_norm = jnp.asarray(kn_prior._log_norm_d_l, jnp.float32)
                log_vol_dl_iota = jnp.asarray(
                    math.log((d_l_bounds[1] - d_l_bounds[0]) * math.pi), jnp.float32
                )
                fixed_z_arr = jnp.asarray(float(fixed_redshift or 0.0), jnp.float32)
                kn_bound = (kn_lo, kn_width, d_l_log_norm, log_vol_dl_iota, _em_packed, fixed_z_arr)

                def _make_kn(_ld, _chart):
                    return (kn_run_jit, (*kn_bound, dlogz_arr), {}), (kn_dens_jit, kn_bound, {})

                kn_res = nested_run(
                    _make_kn,
                    lambda p: joint_like._eval_kn(p, jnp.float32),
                    kn_prior,
                    kn_box,
                    n_live,
                    n_delete,
                    seed,
                    dlogz,
                    max_iter,
                    jnp.float32,
                    False,
                    log,
                    {"sampler": "latent slice, cached kn"},
                )
            else:
                from gwsl.latent import latent_nested_sampling

                kn_res = latent_nested_sampling(
                    lambda p: joint_like._eval_kn(p, jnp.float32),
                    joint_prior,
                    joint_box,
                    n_live=n_live,
                    n_delete=n_delete,
                    mode_keys=["iota"],
                    mirrors=False,
                    seed=seed,
                    dlogz=dlogz,
                    max_iter=max_iter,
                    dtype=jnp.float32,
                    double_density=True,
                    log=log,
                )

        return {
            "joint": joint_res,
            "gw_only": gw_res,
            "kn_only": kn_res,
            "couple_fn": couple_fn,
        }

    def _run_one(like, prior, box, mode_keys):
        if sampler == "latent":
            from gwsl.latent import latent_nested_sampling

            dtype = jnp.float32 if single_precision else jnp.float64
            return latent_nested_sampling(
                like,
                prior,
                box,
                n_live=n_live,
                n_delete=n_delete,
                mode_keys=mode_keys,
                mirrors=False,
                seed=seed,
                dlogz=dlogz,
                max_iter=max_iter,
                dtype=dtype,
                double_density=single_precision,
                log=log,
            )
        if sampler == "blackjax":
            from gwsl.sampler import nested_sampling

            return nested_sampling(
                like, prior, n_live=n_live, n_delete=n_delete, seed=seed, log=log
            )
        raise ValueError(f"sampler must be 'latent' or 'blackjax'; got {sampler!r}")

    joint_res = _run_one(joint_like, joint_prior, joint_prior.box(d_hat_max), mode_keys=["iota"])

    gw_res = kn_res = None
    if compute_bayes_factor:
        box_attr = getattr(gw_prior, "box")
        gw_box = box_attr(d_hat_max) if callable(box_attr) else dict(box_attr)
        gw_res = _run_one(gw_likelihood, gw_prior, gw_box, mode_keys=["iota"])
        kn_dtype = jnp.float32 if single_precision else jnp.float64
        if coupling == "extrinsic":
            d_l_bounds = getattr(getattr(gw_prior, "prior", gw_prior), "bounds").d_L
            kn_prior = KNOnlyPrior(d_l_bounds, kn_priors)
            kn_res = _run_one(
                lambda p: joint_like._eval_kn(p, kn_dtype),
                kn_prior,
                kn_prior.box(),
                mode_keys=["iota"],
            )
        else:
            kn_res = _run_one(
                lambda p: joint_like._eval_kn(p, kn_dtype),
                joint_prior,
                joint_prior.box(d_hat_max),
                mode_keys=["iota"],
            )

    return {
        "joint": joint_res,
        "gw_only": gw_res,
        "kn_only": kn_res,
        "couple_fn": couple_fn,
    }


def run_from_skyportal_inputs(
    payload: dict[str, Any],
    *,
    outdir: Path | None = None,
    resource_id: str = "obj",
    seed: int = 1,
    _gw_data: dict[str, Any] | None = None,
    _batch_filters: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run joint GW+KN PE from a SkyPortal analysis payload."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from fiesta.inference.likelihood import EMLikelihood
    from fiesta.utils import load_event_data

    try:
        from services.lightcurves import fiesta_bridge
    except ImportError:
        import fiesta_bridge  # shipped per-job
    try:
        from .gw_kn_physics import gps_to_mjd
    except ImportError:
        from gw_kn_physics import gps_to_mjd  # shipped per-job

    try:
        backend = jax.default_backend()
    except Exception as e:  # noqa: BLE001
        backend = "cpu"
        print(f"gw_kn_bridge: cuda init failed: {e}", file=sys.stderr)

    params = _params(payload)
    source = str(params["source"])
    coupling = str(params["coupling"]).strip().lower()
    if outdir is None:
        outdir = Path(tempfile.mkdtemp(prefix="gw_kn_osg_"))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data_path, _t0, _filters, n_det = fiesta_bridge._write_data_file(payload, outdir)
    if n_det < 2:
        return {
            "status": "failure",
            "message": f"Not enough detections to fit (need at least 2, have {n_det}).",
            "source": source,
            "n_detections": n_det,
        }

    if _gw_data is not None:
        ra_rad, dec_rad = _sky_radians(params)
        gw_like, gw_coords, ra_rad, dec_rad, gw_meta = _build_gw_for_sky(
            _gw_data, params, ra_rad, dec_rad
        )
        trigger_gps = _gw_data["trigger_gps"]
    else:
        gw_like, gw_coords, trigger_gps, ra_rad, dec_rad, gw_meta = _fetch_gw_stage(params, outdir)
    trigger_mjd = gps_to_mjd(trigger_gps)
    redshift = fiesta_bridge._resolve_redshift(payload)
    fixed_z = float(redshift) if (redshift is not None and redshift > 0) else None
    if fixed_z is None and params.get("redshift") is not None:
        z_val = float(params["redshift"])
        fixed_z = z_val if z_val > 0 else None

    em_data = fiesta_bridge._drop_unsupported_filters(load_event_data(str(data_path)))
    data_filters = tuple(sorted(em_data.keys()))
    if not data_filters:
        return {
            "status": "failure",
            "message": "No filters supported by fiesta.",
            "source": source,
            "n_detections": 0,
        }
    model_filters = (
        tuple(sorted(set(_batch_filters) | set(data_filters))) if _batch_filters else data_filters
    )
    single_precision = _truthy(params.get("single_precision", True))
    enable_x64 = _enable_x64_ctx()
    # Keep FIESTA surrogate and filter bandpass grids in FP32 so GPU runs use FP32 pipes.
    kn_model = _get_surrogate(
        source, model_filters, params.get("surrogate_dir"), single_precision=single_precision
    )
    with enable_x64(not single_precision):
        kn_like = EMLikelihood(
            kn_model,
            em_data,
            trigger_time=trigger_mjd,
            data_tmin=float(params["tmin"]),
            data_tmax=float(params["tmax"]),
            error_budget=float(params["error_budget"]),
        )
        em_packed = _pack_em_data(
            em_data,
            model_filters,
            trigger_mjd=trigger_mjd,
            tmin=float(params["tmin"]),
            tmax=float(params["tmax"]),
            error_budget=float(params["error_budget"]),
            dtype=jnp.float32 if single_precision else jnp.float64,
        )

    kn_priors = (
        DEFAULT_BU2026_EXTRINSIC_PRIORS
        if coupling == "extrinsic"
        else DEFAULT_BU2026_COUPLED_PRIORS
    )
    run_out = run_joint_pe(
        gw_like,
        gw_coords,
        kn_like,
        kn_priors,
        coupling=coupling,
        fixed_redshift=fixed_z,
        sampler=str(params["sampler"]),
        n_live=int(params["n_live"]),
        n_delete=int(params["n_delete"]),
        dlogz=float(params["dlogz"]),
        seed=int(params.get("seed", seed)),
        single_precision=single_precision,
        compute_bayes_factor=_truthy(params.get("compute_bayes_factor", True)),
        _kn_model=kn_model,
        _kn_source=source,
        _filters=model_filters,
        _em_packed=em_packed,
    )
    joint = run_out["joint"]
    gw_only = run_out["gw_only"]
    kn_only = run_out["kn_only"]

    w = np.asarray(joint.weights, dtype=float)
    w = w / np.sum(w)
    rng = np.random.default_rng(int(params.get("seed", seed)))
    n_draw = min(400, len(w))
    draw_idx = rng.choice(len(w), size=n_draw, replace=True, p=w)
    pkeys = list(joint.samples.keys())
    posterior_samples = {
        k: [round(float(np.asarray(joint.samples[k])[i]), 5) for i in draw_idx] for k in pkeys
    }
    posterior_medians = {k: _weighted_median(joint.samples[k], w) for k in pkeys}

    log_bf = None
    log_bf_err = None
    if gw_only is not None and kn_only is not None:
        log_bf = float(joint.log_evidence - (gw_only.log_evidence + kn_only.log_evidence))
        log_bf_err = float(
            math.sqrt(
                joint.log_evidence_error**2
                + gw_only.log_evidence_error**2
                + kn_only.log_evidence_error**2
            )
        )

    # Generate per-filter joint-fit model lightcurve on MJD for SkyPortal's photometry plot.
    model_lightcurve: dict[str, list] = {}
    try:
        couple_fn = run_out["couple_fn"]
        with enable_x64(not single_precision):
            kn_post = {
                k: [] for k in kn_model.parameter_names + ["luminosity_distance", "redshift"]
            }
            for i in draw_idx[:50]:
                pt = {k: float(np.asarray(joint.samples[k])[i]) for k in pkeys}
                mapped = couple_fn(pt)
                for mk in kn_post:
                    if mk in mapped:
                        kn_post[mk].append(float(mapped[mk]))
            fixed_overlay = {"redshift": fixed_z or 0.0}
            model_lightcurve = fiesta_bridge._fiesta_model_lightcurve(
                kn_model, kn_post, fixed_overlay, list(data_filters), trigger_mjd, n_samples=50
            )
    except Exception as e:  # noqa: BLE001 — overlay is best-effort
        print(f"gw_kn_bridge: lightcurve overlay failed: {e}", file=sys.stderr)

    summary = {
        "model": f"gw_kn:{source}:{coupling}",
        "source": source,
        "coupling": coupling,
        "sampler": str(params["sampler"]),
        "jax_backend": backend,
        "trigger_gps": trigger_gps,
        "trigger_mjd": trigger_mjd,
        "ra_rad": ra_rad,
        "dec_rad": dec_rad,
        "log_z_joint": float(joint.log_evidence),
        "log_z_joint_err": float(joint.log_evidence_error),
        "ess_joint": float(joint.ess),
        "time_sampling_joint_s": float(joint.time_sampling),
        "time_compile_joint_s": float(joint.time_compile),
        "posterior_medians": posterior_medians,
        **gw_meta,
    }
    if gw_only is not None and kn_only is not None:
        summary["log_z_gw"] = float(gw_only.log_evidence)
        summary["log_z_gw_err"] = float(gw_only.log_evidence_error)
        summary["log_z_kn"] = float(kn_only.log_evidence)
        summary["log_z_kn_err"] = float(kn_only.log_evidence_error)
        summary["log_bayes_factor_assoc"] = log_bf
        summary["log_bayes_factor_assoc_err"] = log_bf_err

    rf = outdir / f"{resource_id}_gw_kn_result.json"
    rf.write_text(json.dumps(summary, indent=2))

    msg = f"gw_kn fit complete (model={source}, coupling={coupling}, jax={backend})"
    if log_bf is not None:
        msg += f", ln B_assoc={log_bf:.2f}"
    return {
        "status": "success",
        "message": msg,
        "source": f"gw_kn_{source}",
        "log_bayes_factor": log_bf,
        "posterior_medians": posterior_medians,
        "posterior_samples": posterior_samples,
        "model_lightcurve": model_lightcurve,
        "n_detections": n_det,
        "json_result_file": str(rf),
        "outdir": str(outdir),
    }


def run_batch_from_skyportal_inputs(
    payload: dict[str, Any],
    *,
    outdir: Path | None = None,
    seed: int = 1,
) -> dict[str, Any]:
    """Score multiple optical candidates against one GW trigger in a single GPU job.

    Fetches the IGWN/GWOSC strain once and reuses JAX's compilation cache
    across every candidate in ``payload['candidates']``, returning a summary ranked
    descending by ``log_bayes_factor_assoc``.
    """
    params = _params(payload)
    source = str(params["source"])
    coupling = str(params["coupling"]).strip().lower()
    candidates = payload.get("candidates") or []
    if not candidates:
        return {"status": "failure", "message": "No candidates provided for gw_kn batch."}

    if outdir is None:
        outdir = Path(tempfile.mkdtemp(prefix="gw_kn_batch_"))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gw_data = _load_gw_fd(params, outdir)

    # Compute the union of filters across all batch candidates so every candidate
    # shares one FluxSurrogate and one compiled XLA executable.
    batch_filters: tuple[str, ...] | None = None
    try:
        from fiesta.utils import load_event_data

        try:
            from services.lightcurves import fiesta_bridge
        except ImportError:
            import fiesta_bridge  # shipped per-job

        all_filts: set[str] = set()
        for idx, cand in enumerate(candidates):
            if not cand.get("photometry"):
                continue
            p_dir = outdir / f"_probe_{idx}"
            p_dir.mkdir(parents=True, exist_ok=True)
            dp, _, _, _ = fiesta_bridge._write_data_file(
                {"photometry": cand["photometry"], "analysis_parameters": params}, p_dir
            )
            all_filts.update(
                fiesta_bridge._drop_unsupported_filters(load_event_data(str(dp))).keys()
            )
        if all_filts:
            batch_filters = tuple(sorted(all_filts))
    except Exception:  # noqa: BLE001 — optional optimization; fall back to per-candidate filters
        batch_filters = None

    entries: list[dict[str, Any]] = []
    for idx, cand in enumerate(candidates):
        rid = str(cand.get("resource_id") or f"cand_{idx}")
        c_dir = outdir / rid
        c_dir.mkdir(parents=True, exist_ok=True)
        c_params = {**params, **(cand.get("analysis_parameters") or {})}
        for key in ("ra", "dec", "redshift"):
            if cand.get(key) is not None:
                c_params[key] = cand[key]
        sub_payload = {
            **payload,
            "resource_id": rid,
            "photometry": cand.get("photometry"),
            "redshift": cand.get("redshift"),
            "analysis_parameters": c_params,
        }
        try:
            run_kwargs: dict[str, Any] = {
                "outdir": c_dir,
                "resource_id": rid,
                "seed": seed,
                "_gw_data": gw_data,
            }
            if batch_filters is not None:
                run_kwargs["_batch_filters"] = batch_filters
            res = run_from_skyportal_inputs(sub_payload, **run_kwargs)
            entry = {
                "resource_id": rid,
                "status": res.get("status", "failure"),
                "message": res.get("message", ""),
                "log_bayes_factor_assoc": res.get("log_bayes_factor"),
                "posterior_medians": res.get("posterior_medians"),
                "n_detections": res.get("n_detections"),
            }
            if res.get("json_result_file") and Path(res["json_result_file"]).exists():
                detail = json.loads(Path(res["json_result_file"]).read_text())
                for k in ("log_z_joint", "log_z_gw", "log_z_kn", "log_bayes_factor_assoc_err"):
                    if k in detail:
                        entry[k] = detail[k]
            entries.append(entry)
        except Exception as e:  # noqa: BLE001 — isolate per-candidate failures
            entries.append({"resource_id": rid, "status": "failure", "message": repr(e)})

    ranked = sorted(
        entries,
        key=lambda e: (
            e.get("log_bayes_factor_assoc") is not None,
            e.get("log_bayes_factor_assoc")
            if e.get("log_bayes_factor_assoc") is not None
            else float("-inf"),
        ),
        reverse=True,
    )
    rf = outdir / "gw_kn_batch_result.json"
    rf.write_text(
        json.dumps(
            {
                "model": f"gw_kn:{source}:{coupling}",
                "trigger_gps": gw_data["trigger_gps"],
                "detectors": gw_data["detectors"],
                "n_candidates": len(ranked),
                "n_succeeded": sum(1 for e in ranked if e.get("status") == "success"),
                "ranked_candidates": ranked,
            },
            indent=2,
        )
    )
    top = ranked[0] if ranked else {}
    msg = f"gw_kn batch complete ({len(ranked)} candidates, top={top.get('resource_id')})"
    if top.get("log_bayes_factor_assoc") is not None:
        msg += f", top ln B_assoc={top['log_bayes_factor_assoc']:.2f}"
    return {
        "status": "success",
        "message": msg,
        "source": f"gw_kn_{source}",
        "log_bayes_factor": top.get("log_bayes_factor_assoc"),
        "json_result_file": str(rf),
        "outdir": str(outdir),
    }


def prewarm_jax_cache(
    cache_dir: str | Path,
    *,
    source: str = "Bu2026_MLP",
    surrogate_dir: str | None = None,
    filters: list[str] | None = None,
    coupling: str = "extrinsic",
    n_live: int = 1024,
    n_delete: int = 512,
    max_iter: int = 1000,
    single_precision: bool = True,
) -> Path:
    """Populate a persistent ``JAX_COMPILATION_CACHE_DIR`` for ``gw_kn`` GPU jobs.

    Compiles (via ``.lower().compile()`` without running sampling iterations) the
    exact production dynamic-argument joint and KN-only ``gwsl.latent`` loops on
    standard 128 s H1+L1+V1 shapes so subsequent OSG jobs hit the on-disk XLA cache
    and never raise ``IterationLimit``.
    """
    import os

    cache_path = Path(cache_dir).resolve()
    cache_path.mkdir(parents=True, exist_ok=True)
    os.environ["JAX_COMPILATION_CACHE_DIR"] = str(cache_path)

    import jax
    import jax.numpy as jnp
    import numpy as np
    from gwsl.coordinates import SamplingCoordinates, linear_free_shift, network_weights
    from gwsl.data import FrequencyData
    from gwsl.detectors import detector, response, sidereal_time
    from gwsl.injections import design_psd
    from gwsl.kernels.aligned import binned_likelihood as compiled_binned_likelihood
    from gwsl.kernels.library import register
    from gwsl.kernels.sampling import _static
    from gwsl.prior import PUBLISHED, TidalPrior
    from jax.experimental.compilation_cache import compilation_cache as _cc

    try:
        from .gw_kn_physics import gps_to_mjd
    except ImportError:
        from gw_kn_physics import gps_to_mjd  # shipped per-job

    if hasattr(_cc, "reset_cache"):
        _cc.reset_cache()
    _cc.set_cache_dir(str(cache_path))
    jax.config.update("jax_compilation_cache_dir", str(cache_path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    register()

    trigger_gps = 1187008882.43
    duration = 128.0
    df = 1.0 / duration
    f = np.arange(23.0, 1024.0 + 0.5 * df, df)
    t_start = trigger_gps + 2.0 - duration
    t_trigger = trigger_gps - t_start
    detectors = ["H1", "L1", "V1"]
    pub = PUBLISHED["GW170817"]
    ra, dec = float(pub["ra"]), float(pub["dec"])
    gmst = sidereal_time(trigger_gps)

    psd = {}
    data = {}
    t_detectors = {}
    for det in detectors:
        fp, sp = design_psd(det)
        psd[det] = 5.0 * np.exp(np.interp(np.log(f), np.log(fp), np.log(sp)))
        data[det] = np.zeros(f.size, dtype=complex)
        _, _, delay = response(detector(det), ra, dec, 0.0, gmst)
        t_detectors[det] = float(t_trigger + float(delay))
    fd = FrequencyData(f, df, data, psd, t_start)
    fiducial = {
        "M_c": 1.1975,
        "q": 0.9,
        "chi_1": 0.0,
        "chi_2": 0.0,
        "lambda_1": 0.0,
        "lambda_2": 0.0,
    }
    gw_like = compiled_binned_likelihood(
        fd,
        detectors,
        trigger_gps,
        20.0,
        fiducial,
        t_detectors,
        epsilon=0.3,
        df_max=4.0,
        waveform="IMRPhenomD_NRTidalv2",
        calibration=None,
    )
    prior = TidalPrior(pub["bounds"], float(pub["lambda_max"]), ra, dec)
    weights = network_weights(fd, detectors)
    shift = linear_free_shift(**gw_like.linear_free, waveform="IMRPhenomD_NRTidalv2", f_ref=20.0)
    coords = SamplingCoordinates(prior, weights, gmst, shift)

    band_tuple = tuple(sorted(filters or ["ps1::g", "ps1::r", "ps1::i", "ps1::z"]))
    t_mjd = gps_to_mjd(trigger_gps)
    em_data = {
        b: np.array([[t_mjd + 1.0, 18.0, 0.1], [t_mjd + 2.0, 18.8, 0.1]]) for b in band_tuple
    }
    kn_model = _get_surrogate(source, band_tuple, surrogate_dir, single_precision=single_precision)
    enable_x64 = _enable_x64_ctx()
    dtype = jnp.float32 if single_precision else jnp.float64
    with enable_x64(not single_precision):
        em_packed = _pack_em_data(
            em_data,
            band_tuple,
            trigger_mjd=t_mjd,
            tmin=0.3,
            tmax=10.0,
            error_budget=0.75,
            dtype=dtype,
        )

    kn_priors = (
        DEFAULT_BU2026_EXTRINSIC_PRIORS
        if coupling == "extrinsic"
        else DEFAULT_BU2026_COUPLED_PRIORS
    )
    joint_prior = JointPrior(coords, kn_priors)
    joint_box = joint_prior.box(2000.0)
    gw_target = f"{gw_like.prefix}_density"
    gw_static_attrs = _static(gw_like.stage_attributes)
    run_jit, dens_jit = _get_cached_joint_latent_fns(
        source=source,
        kn_model=kn_model,
        filters=band_tuple,
        coupling=coupling,
        gw_keys=tuple(coords.sampled),
        kn_names=tuple(p.name for p in kn_priors),
        n_live=n_live,
        n_delete=n_delete,
        max_iter=max_iter,
        gw_target=gw_target,
        gw_static_attrs=gw_static_attrs,
    )
    bound = _build_joint_bound_args(
        gw_like, coords, joint_prior, joint_box, 2000.0, em_packed, fixed_redshift=None
    )
    dlogz_arr = jnp.asarray(float(DEFAULTS["dlogz"]), dtype)
    d_joint = len(joint_prior.sampled)
    with enable_x64(not single_precision):
        key_run = jax.random.key(1)
        u_init = jnp.zeros((4 * n_live, d_joint), dtype)
        dens_jit.lower(u_init, *bound).compile()
        run_jit.lower(
            key_run,
            u_init[:n_live],
            jnp.zeros(n_live, dtype),
            jnp.zeros((), dtype),
            *bound,
            dlogz_arr,
        ).compile()

        if coupling == "extrinsic":
            d_l_bounds = pub["bounds"].d_L
            kn_prior = KNOnlyPrior(d_l_bounds, kn_priors)
            kn_box = kn_prior.box()
            kn_run_jit, kn_dens_jit = _get_cached_kn_latent_fns(
                source=source,
                kn_model=kn_model,
                filters=band_tuple,
                kn_names=tuple(p.name for p in kn_priors),
                n_live=n_live,
                n_delete=n_delete,
                max_iter=max_iter,
            )
            kn_lo = jnp.asarray([kn_box[k][0] for k in kn_prior.sampled], dtype)
            kn_width = jnp.asarray([kn_box[k][1] - kn_box[k][0] for k in kn_prior.sampled], dtype)
            d_l_log_norm = jnp.asarray(kn_prior._log_norm_d_l, dtype)
            log_vol_dl_iota = jnp.asarray(
                math.log((d_l_bounds[1] - d_l_bounds[0]) * math.pi), dtype
            )
            fixed_z_arr = jnp.asarray(0.0, dtype)
            kn_bound = (kn_lo, kn_width, d_l_log_norm, log_vol_dl_iota, em_packed, fixed_z_arr)
            d_kn = len(kn_prior.sampled)
            u_kn = jnp.zeros((4 * n_live, d_kn), dtype)
            kn_dens_jit.lower(u_kn, *kn_bound).compile()
            kn_run_jit.lower(
                key_run,
                u_kn[:n_live],
                jnp.zeros(n_live, dtype),
                jnp.zeros((), dtype),
                *kn_bound,
                dlogz_arr,
            ).compile()

    return cache_path
