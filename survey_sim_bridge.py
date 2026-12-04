"""survey-sim bridge — runs survey efficiency and population simulations on OSG.

Supports two modes under one wrapper:
  * ``gcn_efficiency`` (auto-selected when ``gcn_event`` or a skymap is present):
    loads staged or inline skymap + observations, computes 2D/3D skymap coverage
    via ``survey_sim.Skymap``, and runs ``SimulationPipeline`` on the observed
    pointings to estimate transient detection efficiency.
  * ``population_sim`` (default when no ``gcn_event`` is present):
    loads a survey store (inline/staged observations, ``ztf_boom``, ``rubin``,
    ``ztf_csv``, ``argus_csv``, or ``argus``), builds one or more transient
    populations + Rust-native lightcurve models + ``DetectionCriteria``, runs
    ``SimulationPipeline``, and optionally computes ``KilonovaImposterAnalysis``.

Stdlib only at import time so tests run without the survey-sim container.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

# Canonical filenames staged by survey_sim_staging.py.
SKYMAP_FILE = "survey_sim_skymap.npz"
OBSERVATIONS_FILE = "survey_sim_observations.json"

VALID_MODES = ("auto", "gcn_efficiency", "population_sim")
VALID_SURVEYS = ("ztf_boom", "rubin", "ztf_csv", "argus_csv", "argus")

# Normalized key -> (survey_sim population class name, TransientType Display key, default model).
POPULATION_SPECS: dict[str, tuple[str, str, str]] = {
    "kilonova": ("KilonovaPopulation", "Kilonova", "metzger_kn"),
    "fixed_metzger_kn": ("FixedMetzgerKilonovaPopulation", "Kilonova", "metzger_kn"),
    "snia": ("SupernovaIaPopulation", "SNIa", "bazin"),
    "snii": ("SupernovaIIPopulation", "SNII", "bazin"),
    "sniib": ("SupernovaIIbPopulation", "SNIIb", "bazin"),
    "sniax": ("SupernovaIaxPopulation", "SNIax", "bazin"),
    "csm": ("CsmInteractionPopulation", "CSMInteraction", "bazin"),
    "cocoon": ("ShockedCocoonPopulation", "ShockedCocoon", "bazin"),
    "tde": ("TdePopulation", "TDE", "tde"),
    "fbot": ("FbotPopulation", "FBOT", "bazin"),
    "grb": ("GrbPopulation", "Afterglow", "blastwave"),
    "on_axis_grb": ("OnAxisGrbPopulation", "Afterglow", "blastwave"),
    "off_axis_grb": ("OffAxisGrbPopulation", "Afterglow", "blastwave"),
}

VALID_MODELS = (
    "auto",
    "metzger_kn",
    "blastwave",
    "parametric",
    "bazin",
    "villar",
    "tde",
    "arnett",
    "afterglow",
)

# Approximate rectangular FoV half-widths (deg) when not provided explicitly.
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

DEFAULTS: dict[str, Any] = {
    "mode": "auto",
    "population": "kilonova",
    "populations": None,
    "model": "auto",
    "n_transients": 10000,
    "seed": 42,
    "nside": 64,
    "rate": None,
    "z_max": None,
    "peak_abs_mag": -16.0,
    "fade_rate_mag_per_day": 0.0,
    "min_detections": 2,
    "min_bands": 1,
    "min_per_band": 1,
    "max_timespan_days": 30.0,
    "snr_threshold": 5.0,
    "require_fast_transient": False,
    "run_simulation": True,
    "n_samples_3d": 2000,
    "hw_ra": None,
    "hw_dec": None,
    "analyze_imposters": False,
    "signal_type": "Kilonova",
    "imposter_sys_err": 0.20,
    "followup_budget": None,
    "ztf_start": "202401",
    "ztf_end": "202403",
}

_MJD_EPOCH = dt.datetime(1858, 11, 17, tzinfo=dt.timezone.utc)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "1", "yes", "t")


def _as_float(value: Any, default: float | None = None) -> float | None:
    if value is None or value == "":
        return default
    return float(value)


def _as_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    return int(float(value))


def _iso_to_mjd(value: Any) -> float | None:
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


def _params(payload: dict) -> dict:
    return {**DEFAULTS, **(payload.get("analysis_parameters") or {})}


def resolve_mode(payload: dict) -> str:
    params = _params(payload)
    mode = str(params.get("mode") or "auto").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"unknown survey_sim mode {mode!r}; expected one of {VALID_MODES}")
    if mode != "auto":
        return mode
    if payload.get("gcn_event") or params.get("skymap") or params.get("skymap_path"):
        return "gcn_efficiency"
    return "population_sim"


def _requested_populations(params: dict) -> list[str]:
    raw = params.get("populations")
    if raw is None or raw == "":
        raw = [params.get("population") or "kilonova"]
    elif isinstance(raw, str):
        raw = [s.strip() for s in raw.split(",") if s.strip()]
    out = [str(p).strip().lower() for p in raw]
    if not out:
        raise ValueError("at least one transient population must be specified")
    for p in out:
        if p not in POPULATION_SPECS:
            raise ValueError(
                f"unknown population {p!r}; expected one of {sorted(POPULATION_SPECS)}"
            )
    return out


def insufficient_data_reason(payload: dict) -> str | None:
    """Fast submit-time precheck: reject invalid parameters before queuing on OSG."""
    try:
        mode = resolve_mode(payload)
        params = _params(payload)
        pops = _requested_populations(params)
        model = str(params.get("model") or "auto").strip().lower()
        if model not in VALID_MODELS:
            return f"unknown survey_sim model {model!r}; expected one of {VALID_MODELS}"
        if any(p in ("grb", "on_axis_grb", "off_axis_grb") for p in pops) and not params.get(
            "grb_catalog_path"
        ):
            return "GRB populations require analysis_parameters.grb_catalog_path"
        survey = params.get("survey")
        if survey and str(survey).strip().lower() not in VALID_SURVEYS:
            return f"unknown survey {survey!r}; expected one of {VALID_SURVEYS}"
        if (
            mode == "population_sim"
            and not survey
            and not params.get("observations")
            and not params.get("observations_file")
            and not params.get("observation_plan_id")
            and not _as_bool(params.get("stage_observations"), False)
        ):
            return (
                "population_sim requires 'survey' (e.g. 'ztf_boom'), 'observations', "
                "'observations_file', or 'observation_plan_id'"
            )
        return None
    except ValueError as e:
        return str(e)


def _load_observations(params: dict, workdir: Path) -> tuple[list[dict], dict[str, Any]]:
    meta: dict[str, Any] = {}
    if params.get("observations"):
        raw = params["observations"]
        if isinstance(raw, str):
            raw = json.loads(raw)
        return list(raw), meta

    path_str = params.get("observations_file")
    path = Path(path_str) if path_str else (workdir / OBSERVATIONS_FILE)
    if path.is_file():
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            obs = list(data.get("observations") or [])
            meta = {k: v for k, v in data.items() if k != "observations"}
            return obs, meta
        if isinstance(data, list):
            return data, meta
    return [], meta


def _load_skymap(survey_sim: Any, params: dict, workdir: Path) -> Any | None:
    import numpy as np

    inline = params.get("skymap")
    if isinstance(inline, dict):
        return survey_sim.Skymap.from_arrays(
            int(inline["nside"]),
            [float(x) for x in inline["prob"]],
            [float(x) for x in inline["distmu"]] if inline.get("distmu") is not None else None,
            [float(x) for x in inline["distsigma"]]
            if inline.get("distsigma") is not None
            else None,
            [float(x) for x in inline["distnorm"]] if inline.get("distnorm") is not None else None,
        )

    path_str = params.get("skymap_path")
    path = Path(path_str) if path_str else (workdir / SKYMAP_FILE)
    if not path.is_file():
        return None
    if path.suffix.lower() in (".h5", ".hdf5"):
        return survey_sim.Skymap.from_hdf5(str(path))
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            return survey_sim.Skymap.from_arrays(
                int(data["nside"]),
                data["prob"].astype(float).tolist(),
                data["distmu"].astype(float).tolist() if "distmu" in data else None,
                data["distsigma"].astype(float).tolist() if "distsigma" in data else None,
                data["distnorm"].astype(float).tolist() if "distnorm" in data else None,
            )
    raise ValueError(f"unsupported skymap file format: {path}")


def _resolve_fov(params: dict, obs_meta: dict) -> tuple[float, float]:
    hw_ra = _as_float(params.get("hw_ra"), _as_float(obs_meta.get("hw_ra")))
    hw_dec = _as_float(params.get("hw_dec"), _as_float(obs_meta.get("hw_dec")))
    if hw_ra is not None and hw_dec is not None:
        return hw_ra, hw_dec
    instrument = str(
        params.get("instrument_name")
        or params.get("instrument")
        or obs_meta.get("instrument")
        or ""
    ).lower()
    for name, dims in INSTRUMENT_FOV_HALF_WIDTHS.items():
        if name in instrument:
            return hw_ra or dims[0], hw_dec or dims[1]
    return hw_ra or 3.43, hw_dec or 3.43


def _build_survey_store(survey_sim: Any, params: dict, observations: list[dict]) -> tuple[Any, int]:
    import numpy as np

    nside = _as_int(params.get("nside"), 64)
    if observations:
        mjd = np.asarray([float(o["mjd"]) for o in observations], dtype=np.float64)
        ra = np.asarray([float(o["ra"]) for o in observations], dtype=np.float64)
        dec = np.asarray([float(o["dec"]) for o in observations], dtype=np.float64)
        depth = np.asarray(
            [float(o.get("five_sigma_depth", o.get("limmag", 20.5))) for o in observations],
            dtype=np.float64,
        )
        bands = [str(o.get("band", o.get("filt", "r"))) for o in observations]
        store = survey_sim.SurveyStore.from_arrays(mjd, ra, dec, depth, bands, nside=nside)
        return store, len(observations)

    survey = str(params.get("survey") or "").strip().lower()
    if survey == "ztf_boom":
        store = survey_sim.load_ztf_survey(
            start=str(params.get("ztf_start") or "202401"),
            end=str(params.get("ztf_end") or "202403"),
            nside=nside,
        )
        return store, int(getattr(store, "n_observations", 0))
    if survey == "rubin":
        path = params.get("survey_path")
        if not path:
            raise ValueError("survey='rubin' requires analysis_parameters.survey_path")
        store = survey_sim.SurveyStore.from_rubin(str(path), nside=nside)
        return store, int(getattr(store, "n_observations", 0))
    if survey == "ztf_csv":
        path = params.get("survey_path")
        if not path:
            raise ValueError("survey='ztf_csv' requires analysis_parameters.survey_path")
        store = survey_sim.SurveyStore.from_ztf(str(path), nside=nside)
        return store, int(getattr(store, "n_observations", 0))
    if survey == "argus_csv":
        path = params.get("survey_path")
        if not path:
            raise ValueError("survey='argus_csv' requires analysis_parameters.survey_path")
        store = survey_sim.SurveyStore.from_argus_csv(str(path), nside=nside)
        return store, int(getattr(store, "n_observations", 0))
    if survey == "argus":
        paths = params.get("survey_paths") or (
            [params["survey_path"]] if params.get("survey_path") else None
        )
        if not paths:
            raise ValueError("survey='argus' requires analysis_parameters.survey_paths")
        store = survey_sim.SurveyStore.from_argus(
            [str(p) for p in paths],
            band=str(params.get("band") or "g"),
            nside=nside,
            stack_window_s=_as_float(params.get("stack_window_s")),
        )
        return store, int(getattr(store, "n_observations", 0))
    raise ValueError("no observations staged or provided, and no survey preset specified")


def _build_population(survey_sim: Any, name: str, params: dict) -> tuple[Any, str, str]:
    cls_name, transient_type, default_model = POPULATION_SPECS[name]
    cls = getattr(survey_sim, cls_name)
    kwargs: dict[str, Any] = {}
    if _as_float(params.get("rate")) is not None:
        kwargs["rate"] = float(params["rate"])
    if _as_float(params.get("z_max")) is not None:
        kwargs["z_max"] = float(params["z_max"])

    if name in ("grb", "on_axis_grb", "off_axis_grb"):
        catalog_path = params.get("grb_catalog_path")
        if not catalog_path:
            raise ValueError(f"population {name!r} requires grb_catalog_path")
        return cls(str(catalog_path), **kwargs), transient_type, default_model
    if name == "fixed_metzger_kn":
        for key in ("mej", "vej", "kappa"):
            val = _as_float(params.get(key))
            if val is not None:
                kwargs[key] = val
        return cls(**kwargs), transient_type, default_model
    if name in ("kilonova", "snia", "snii", "sniib", "tde") and params.get("peak_abs_mag") not in (
        None,
        "",
    ):
        # Only override peak_abs_mag when user explicitly set it or for default KN.
        if name == "kilonova" or "peak_abs_mag" in (params.get("_explicit_keys") or set()):
            kwargs["peak_abs_mag"] = float(params["peak_abs_mag"])
    return cls(**kwargs), transient_type, default_model


def _build_model(survey_sim: Any, model_name: str, params: dict) -> Any:
    if model_name == "metzger_kn":
        return survey_sim.MetzgerKNModel(
            peak_abs_mag=float(params.get("peak_abs_mag", -16.0)),
        )
    if model_name == "blastwave":
        kwargs: dict[str, Any] = {}
        if params.get("radiation_model"):
            kwargs["radiation_model"] = str(params["radiation_model"])
        if params.get("band_frequencies"):
            kwargs["band_frequencies"] = params["band_frequencies"]
        return survey_sim.BlastwaveModel(**kwargs)
    if model_name == "parametric":
        return survey_sim.ParametricModel()
    return survey_sim.ParametricModel(model_name=model_name)


def _build_detection(survey_sim: Any, params: dict) -> Any:
    return survey_sim.DetectionCriteria(
        min_detections=_as_int(params.get("min_detections"), 2),
        min_bands=_as_int(params.get("min_bands"), 1),
        min_per_band=_as_int(params.get("min_per_band"), 1),
        max_timespan_days=float(params.get("max_timespan_days", 30.0)),
        snr_threshold=float(params.get("snr_threshold", 5.0)),
        require_fast_transient=_as_bool(params.get("require_fast_transient"), False),
    )


def _serialize_rate_summary(rs: Any) -> dict[str, Any]:
    return {
        "transient_type": rs.transient_type,
        "volumetric_rate": float(rs.volumetric_rate),
        "detections_per_year": float(rs.detections_per_year),
        "detections_total": float(rs.detections_total),
        "overall_efficiency": float(rs.overall_efficiency),
        "n_simulated": int(getattr(rs, "n_simulated", 0)),
        "n_detected": int(getattr(rs, "n_detected", 0)),
        "z_max": float(getattr(rs, "z_max", 0.0)),
        "survey_omega_sr": float(getattr(rs, "survey_omega_sr", 0.0)),
        "survey_duration_years": float(getattr(rs, "survey_duration_years", 0.0)),
        "effective_vt_gpc3_yr": float(getattr(rs, "effective_vt_gpc3_yr", 0.0)),
    }


def _run_pipeline(
    survey_sim: Any, store: Any, params: dict, explicit_keys: set[str]
) -> dict[str, Any]:
    pop_names = _requested_populations(params)
    model_override = str(params.get("model") or "auto").strip().lower()
    build_params = {**params, "_explicit_keys": explicit_keys}

    populations = []
    models: dict[str, Any] = {}
    for name in pop_names:
        pop, transient_type, default_model = _build_population(survey_sim, name, build_params)
        populations.append(pop)
        chosen_model = default_model if model_override == "auto" else model_override
        models.setdefault(transient_type, _build_model(survey_sim, chosen_model, params))

    detection = _build_detection(survey_sim, params)
    pipe = survey_sim.SimulationPipeline(
        store,
        populations,
        models,
        detection,
        n_transients=_as_int(params.get("n_transients"), 10000),
        seed=_as_int(params.get("seed"), 42),
    )
    sim = pipe.run()
    n_sim = int(sim.n_simulated)
    n_det = int(sim.n_detected)
    efficiency = (n_det / n_sim) if n_sim > 0 else 0.0
    rate_summaries = [_serialize_rate_summary(rs) for rs in (sim.rate_summaries or [])]

    out: dict[str, Any] = {
        "populations": pop_names,
        "n_simulated": n_sim,
        "n_detected": n_det,
        "efficiency": efficiency,
        "rate_summaries": rate_summaries,
    }
    if _as_bool(params.get("analyze_imposters"), False):
        imposter = sim.analyze_imposters(
            signal_type=str(params.get("signal_type") or "Kilonova"),
            default_sys_err=float(params.get("imposter_sys_err", 0.20)),
            followup_budget=_as_float(params.get("followup_budget")),
        )
        out["imposter_analysis"] = imposter.to_dict()
    return out


def _obs_detection_horizons_mpc(
    observations: list[dict],
    event_mjd: float | None,
    peak_abs_mag: float,
    fade_rate: float,
) -> list[float]:
    """Per-observation luminosity distance horizon d_max (Mpc) from depth and M_abs(dt)."""
    horizons = []
    for obs in observations:
        depth = float(obs.get("five_sigma_depth", obs.get("limmag", 20.5)))
        dt_days = max(0.0, float(obs["mjd"]) - event_mjd) if event_mjd is not None else 0.0
        abs_mag = peak_abs_mag + fade_rate * dt_days
        # Distance modulus mu = 5 * log10(d_Mpc) + 25.
        d_mpc = 10.0 ** ((depth - abs_mag - 25.0) / 5.0)
        horizons.append(d_mpc if math.isfinite(d_mpc) and d_mpc > 0 else 0.0)
    return horizons


def run_from_skyportal_inputs(
    payload: dict,
    resource_id: str | None = None,
    workdir: Path | str = ".",
) -> dict[str, Any]:
    """Run survey-sim for a SkyPortal analysis payload and return bridge results."""
    import survey_sim

    workdir = Path(workdir)
    raw_params = payload.get("analysis_parameters") or {}
    params = _params(payload)
    explicit_keys = set(raw_params.keys())
    mode = resolve_mode(payload)

    observations, obs_meta = _load_observations(params, workdir)
    annotations: dict[str, Any] = {"survey_sim_mode": mode}

    if mode == "gcn_efficiency":
        gcn = payload.get("gcn_event") or {}
        skymap = _load_skymap(survey_sim, params, workdir)
        if skymap is None and not observations:
            raise ValueError("gcn_efficiency requires a staged/inline skymap and/or observations")

        results: dict[str, Any] = {
            "mode": mode,
            "resource_id": resource_id or gcn.get("dateobs"),
            "gcn_event": gcn,
            "n_observations": len(observations),
        }
        annotations["survey_sim_n_observations"] = len(observations)

        coverage_dict: dict[str, Any] | None = None
        if skymap is not None:
            coverage_dict = {
                "nside": int(skymap.nside),
                "has_distance": bool(skymap.has_distance),
                "skymap_area_90_deg2": float(skymap.area_90),
            }
            if observations:
                hw_ra, hw_dec = _resolve_fov(params, obs_meta)
                obs_ra = [float(o["ra"]) for o in observations]
                obs_dec = [float(o["dec"]) for o in observations]
                coverage_dict["hw_ra_deg"] = hw_ra
                coverage_dict["hw_dec_deg"] = hw_dec
                if skymap.has_distance:
                    event_mjd = _iso_to_mjd(gcn.get("dateobs"))
                    horizons = _obs_detection_horizons_mpc(
                        observations,
                        event_mjd=event_mjd,
                        peak_abs_mag=float(params.get("peak_abs_mag", -16.0)),
                        fade_rate=float(params.get("fade_rate_mag_per_day", 0.0)),
                    )
                    cov3d = skymap.coverage_2d_3d(
                        obs_ra,
                        obs_dec,
                        hw_ra,
                        hw_dec,
                        horizons,
                        n_samples=_as_int(params.get("n_samples_3d"), 2000),
                        seed=_as_int(params.get("seed"), 42),
                    )
                    coverage_dict.update(
                        {
                            "prob_2d": float(cov3d.prob_2d),
                            "prob_3d": float(cov3d.prob_3d),
                            "area_deg2": float(cov3d.area_deg2),
                            "n_pixels": int(cov3d.n_pixels),
                        }
                    )
                    annotations["survey_sim_prob_3d"] = round(float(cov3d.prob_3d), 6)
                else:
                    cov2d = skymap.coverage_2d(obs_ra, obs_dec, hw_ra, hw_dec)
                    coverage_dict.update(
                        {
                            "prob_2d": float(cov2d.prob_2d),
                            "area_deg2": float(cov2d.area_deg2),
                            "n_pixels": int(cov2d.n_pixels),
                        }
                    )
                annotations["survey_sim_prob_2d"] = round(float(coverage_dict["prob_2d"]), 6)
                annotations["survey_sim_area_deg2"] = round(float(coverage_dict["area_deg2"]), 3)
            results["coverage"] = coverage_dict

        if observations and _as_bool(params.get("run_simulation"), True):
            store, _ = _build_survey_store(survey_sim, params, observations)
            sim_dict = _run_pipeline(survey_sim, store, params, explicit_keys)
            results["simulation"] = sim_dict
            annotations["survey_sim_efficiency"] = round(sim_dict["efficiency"], 6)
            annotations["survey_sim_n_simulated"] = sim_dict["n_simulated"]
            annotations["survey_sim_n_detected"] = sim_dict["n_detected"]

        parts = [f"survey-sim gcn_efficiency ({len(observations)} obs)"]
        if coverage_dict and "prob_2d" in coverage_dict:
            parts.append(f"prob_2d={coverage_dict['prob_2d']:.3f}")
        if coverage_dict and "prob_3d" in coverage_dict:
            parts.append(f"prob_3d={coverage_dict['prob_3d']:.3f}")
        if "simulation" in results:
            parts.append(f"eff={results['simulation']['efficiency']:.4f}")
        return {
            "status": "success",
            "message": ", ".join(parts),
            "results": results,
            "annotations": annotations,
        }

    # population_sim mode
    store, n_obs = _build_survey_store(survey_sim, params, observations)
    sim_dict = _run_pipeline(survey_sim, store, params, explicit_keys)
    results = {
        "mode": mode,
        "resource_id": resource_id,
        "survey": params.get("survey") or ("observations" if observations else None),
        "n_observations": n_obs,
        **sim_dict,
    }
    annotations.update(
        {
            "survey_sim_n_observations": n_obs,
            "survey_sim_population": ",".join(sim_dict["populations"]),
            "survey_sim_efficiency": round(sim_dict["efficiency"], 6),
            "survey_sim_n_simulated": sim_dict["n_simulated"],
            "survey_sim_n_detected": sim_dict["n_detected"],
        }
    )
    if sim_dict["rate_summaries"]:
        first = sim_dict["rate_summaries"][0]
        annotations["survey_sim_detections_per_year"] = round(first["detections_per_year"], 4)
        annotations["survey_sim_effective_vt"] = round(first["effective_vt_gpc3_yr"], 6)
    if "imposter_analysis" in sim_dict:
        imp = sim_dict["imposter_analysis"]
        if "purity" in imp:
            annotations["survey_sim_purity"] = round(float(imp["purity"]), 6)
        if "false_discovery_rate" in imp:
            annotations["survey_sim_fdr"] = round(float(imp["false_discovery_rate"]), 6)

    return {
        "status": "success",
        "message": (
            f"survey-sim population_sim ({','.join(sim_dict['populations'])}): "
            f"{sim_dict['n_detected']}/{sim_dict['n_simulated']} detected "
            f"(eff={sim_dict['efficiency']:.4f})"
        ),
        "results": results,
        "annotations": annotations,
    }
