"""Unit tests for survey_sim_bridge and survey_sim_wrapper (fake survey_sim module)."""

from __future__ import annotations

import json
import math
import sys
import types
from dataclasses import dataclass

import numpy as np

import main
from services.surveys import survey_sim_bridge as sb
from services.surveys import survey_sim_staging as ss
from services.surveys import survey_sim_wrapper as sw


@dataclass
class _FakeRateSummary:
    transient_type: str = "Kilonova"
    volumetric_rate: float = 1000.0
    detections_per_year: float = 12.5
    detections_total: float = 25.0
    overall_efficiency: float = 0.05
    n_simulated: int = 1000
    n_detected: int = 50
    z_max: float = 0.3
    survey_omega_sr: float = 6.28
    survey_duration_years: float = 2.0
    effective_vt_gpc3_yr: float = 0.025


class _FakeImposterAnalysis:
    def __init__(self, signal_type, default_sys_err, followup_budget):
        self.signal_type = signal_type
        self.default_sys_err = default_sys_err
        self.followup_budget = followup_budget

    def to_dict(self):
        return {
            "signal_name": self.signal_type,
            "purity": 0.42,
            "false_discovery_rate": 0.58,
        }


class _FakeSimResult:
    def __init__(self, n_simulated, n_detected, rate_summaries):
        self.n_simulated = n_simulated
        self.n_detected = n_detected
        self.rate_summaries = rate_summaries

    def analyze_imposters(self, signal_type="Kilonova", default_sys_err=0.20, followup_budget=None):
        return _FakeImposterAnalysis(signal_type, default_sys_err, followup_budget)


def _install_fake_survey_sim(monkeypatch):
    calls: dict = {}
    mod = types.ModuleType("survey_sim")

    class FakeSurveyStore:
        def __init__(self, n_obs, source):
            self.n_observations = n_obs
            self.source = source

        @staticmethod
        def from_arrays(mjd, ra, dec, depth, bands, nside=64, fov_radius_deg=None):
            calls["from_arrays"] = {
                "n": len(mjd),
                "bands": list(bands),
                "nside": nside,
                "fov_radius_deg": fov_radius_deg,
            }
            return FakeSurveyStore(len(mjd), "arrays")

        @staticmethod
        def from_rubin(path, nside=64):
            calls["from_rubin"] = {"path": path, "nside": nside}
            return FakeSurveyStore(100, "rubin")

    class FakeCoverageResult:
        def __init__(self, prob_2d, area_deg2, n_pixels):
            self.prob_2d = prob_2d
            self.area_deg2 = area_deg2
            self.n_pixels = n_pixels

    class FakeCoverageResult3D(FakeCoverageResult):
        def __init__(self, prob_2d, prob_3d, area_deg2, n_pixels):
            super().__init__(prob_2d, area_deg2, n_pixels)
            self.prob_3d = prob_3d

    class FakeSkymap:
        def __init__(self, nside, prob, distmu=None, distsigma=None, distnorm=None):
            self.nside = nside
            self.prob = prob
            self.has_distance = distmu is not None
            self.area_90 = 120.5

        @staticmethod
        def from_arrays(nside, prob, distmu=None, distsigma=None, distnorm=None):
            return FakeSkymap(nside, prob, distmu, distsigma, distnorm)

        def coverage_2d(self, obs_ra, obs_dec, hw_ra, hw_dec):
            calls["coverage_2d"] = {
                "n": len(obs_ra),
                "hw_ra": hw_ra,
                "hw_dec": hw_dec,
            }
            return FakeCoverageResult(prob_2d=0.65, area_deg2=88.0, n_pixels=42)

        def coverage_2d_3d(
            self, obs_ra, obs_dec, hw_ra, hw_dec, obs_d_max, n_samples=2000, seed=42
        ):
            calls["coverage_2d_3d"] = {
                "n": len(obs_ra),
                "hw_ra": hw_ra,
                "hw_dec": hw_dec,
                "obs_d_max": list(obs_d_max),
                "n_samples": n_samples,
                "seed": seed,
            }
            return FakeCoverageResult3D(prob_2d=0.65, prob_3d=0.48, area_deg2=88.0, n_pixels=42)

    class FakePopulation:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class FakeModel:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeDetectionCriteria:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            calls["detection"] = kwargs

    class FakePipeline:
        def __init__(
            self,
            survey,
            populations,
            models,
            detection,
            n_transients=100000,
            seed=42,
            skymap=None,
            trigger_mjd=None,
        ):
            calls["pipeline"] = {
                "survey_source": survey.source,
                "n_populations": len(populations),
                "model_keys": sorted(models.keys()),
                "n_transients": n_transients,
                "seed": seed,
                "skymap": skymap,
                "trigger_mjd": trigger_mjd,
            }
            self.n_transients = n_transients
            self.model_keys = list(models.keys())

        def run(self):
            summaries = [_FakeRateSummary(transient_type=k) for k in self.model_keys]
            return _FakeSimResult(self.n_transients, max(1, self.n_transients // 20), summaries)

    def load_ztf_survey(start="201803", end="202603", nside=64):
        calls["load_ztf_survey"] = {"start": start, "end": end, "nside": nside}
        return FakeSurveyStore(500, "ztf_boom")

    mod.SurveyStore = FakeSurveyStore
    mod.Skymap = FakeSkymap
    mod.DetectionCriteria = FakeDetectionCriteria
    mod.SimulationPipeline = FakePipeline
    mod.MetzgerKNModel = FakeModel
    mod.BlastwaveModel = FakeModel
    mod.ParametricModel = FakeModel
    mod.load_ztf_survey = load_ztf_survey
    for cls_name, _, _ in sb.POPULATION_SPECS.values():
        setattr(mod, cls_name, FakePopulation)

    monkeypatch.setitem(sys.modules, "survey_sim", mod)
    return calls


def test_mode_resolution_and_precheck():
    assert sb.resolve_mode({"gcn_event": {"dateobs": "2026-12-01T00:00:00"}}) == "gcn_efficiency"
    assert sb.resolve_mode({"analysis_parameters": {"survey": "ztf_boom"}}) == "population_sim"
    assert (
        sb.resolve_mode(
            {
                "gcn_event": {"dateobs": "2026-12-01T00:00:00"},
                "analysis_parameters": {"mode": "population_sim"},
            }
        )
        == "population_sim"
    )

    gcn = {"dateobs": "2026-12-01T00:00:00"}
    assert "instrument_name" in sb.insufficient_data_reason({"gcn_event": gcn})
    assert (
        sb.insufficient_data_reason(
            {"gcn_event": gcn, "analysis_parameters": {"instrument_name": "ZTF"}}
        )
        is None
    )
    assert (
        sb.insufficient_data_reason(
            {"gcn_event": gcn, "analysis_parameters": {"observation_plan_id": 7}}
        )
        is None
    )
    assert "no field of view" in sb.insufficient_data_reason(
        {"gcn_event": gcn, "analysis_parameters": {"instrument_name": "KPED"}}
    )
    assert (
        sb.insufficient_data_reason(
            {
                "gcn_event": gcn,
                "analysis_parameters": {"instrument_name": "KPED", "hw_ra": 0.1, "hw_dec": 0.1},
            }
        )
        is None
    )
    assert sb.insufficient_data_reason({"analysis_parameters": {"survey": "ztf_boom"}}) is None
    assert "population_sim requires" in sb.insufficient_data_reason({"analysis_parameters": {}})
    assert "unknown population" in sb.insufficient_data_reason(
        {"analysis_parameters": {"survey": "ztf_boom", "population": "bogus"}}
    )
    assert "unknown survey" in sb.insufficient_data_reason(
        {"analysis_parameters": {"survey": "rubin"}}
    )


def test_gcn_efficiency_3d_coverage_and_simulation(tmp_path, monkeypatch):
    calls = _install_fake_survey_sim(monkeypatch)
    np.savez_compressed(
        tmp_path / sb.SKYMAP_FILE,
        nside=np.int64(4),
        prob=np.full(192, 1.0 / 192),
        distmu=np.full(192, 100.0),
        distsigma=np.full(192, 20.0),
        distnorm=np.ones(192),
    )
    (tmp_path / sb.OBSERVATIONS_FILE).write_text(
        json.dumps(
            {
                "instrument": "ZTF",
                "hw_ra": 3.43,
                "hw_dec": 3.43,
                "observations": [
                    {
                        "ra": 180.0,
                        "dec": 10.0,
                        "mjd": 60500.5,
                        "band": "r",
                        "five_sigma_depth": 20.5,
                    },
                    {
                        "ra": 182.0,
                        "dec": 11.0,
                        "mjd": 60501.0,
                        "band": "g",
                        "five_sigma_depth": 21.0,
                    },
                ],
            }
        )
    )
    payload = {
        "gcn_event": {"dateobs": "2024-07-09T00:00:00", "localization_name": "bayestar.fits.gz"},
        "analysis_parameters": {
            "n_transients": 200,
            "peak_abs_mag": -16.0,
            "fade_rate_mag_per_day": 0.5,
        },
    }
    res = sb.run_from_skyportal_inputs(payload, resource_id="2024-07-09T00:00:00", workdir=tmp_path)
    assert res["status"] == "success"
    assert res["results"]["coverage"]["prob_2d"] == 0.65
    assert res["results"]["coverage"]["prob_3d"] == 0.48
    assert res["results"]["simulation"]["n_simulated"] == 200
    assert res["annotations"][0]["origin"] == "survey_sim"
    assert res["annotations"][0]["data"]["survey_sim_prob_3d"] == 0.48
    assert res["annotations"][0]["data"]["survey_sim_efficiency"] == 0.05
    assert calls["coverage_2d_3d"]["hw_ra"] == 3.43
    # Fade rate shifts second observation's horizon relative to its deeper limit.
    assert len(calls["coverage_2d_3d"]["obs_d_max"]) == 2
    assert calls["pipeline"]["model_keys"] == ["Kilonova"]
    assert calls["pipeline"]["skymap"] is not None
    assert calls["pipeline"]["trigger_mjd"] == 60500.0
    assert abs(calls["from_arrays"]["fov_radius_deg"] - math.sqrt(4 * 3.43 * 3.43 / math.pi)) < 1e-9


def test_population_sim_with_imposter_analysis(tmp_path, monkeypatch):
    calls = _install_fake_survey_sim(monkeypatch)
    payload = {
        "analysis_parameters": {
            "mode": "population_sim",
            "survey": "ztf_boom",
            "ztf_start": "202501",
            "ztf_end": "202502",
            "populations": ["kilonova", "snia"],
            "n_transients": 400,
            "analyze_imposters": True,
        }
    }
    res = sb.run_from_skyportal_inputs(payload, workdir=tmp_path)
    assert res["status"] == "success"
    assert calls["load_ztf_survey"] == {"start": "202501", "end": "202502", "nside": 64}
    assert calls["pipeline"]["model_keys"] == ["Kilonova", "SNIa"]
    assert res["results"]["imposter_analysis"]["purity"] == 0.42
    assert res["annotations"][0]["data"]["survey_sim_purity"] == 0.42
    assert res["annotations"][0]["data"]["survey_sim_fdr"] == 0.58


def test_wrapper_pins_rayon_and_bundles_callback(tmp_path, monkeypatch):
    monkeypatch.setenv("OSG_NUM_CPUS", "3")
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    sw._pin_rayon_threads()
    assert sw.os.environ["RAYON_NUM_THREADS"] == "3"

    bundle = sw.bundle_for_skyportal(
        {
            "status": "success",
            "message": "ok",
            "results": {"efficiency": 0.1},
            "annotations": {"survey_sim_efficiency": 0.1},
        }
    )
    assert bundle["status"] == "success"
    assert bundle["analysis"]["results"] == {"format": "json", "data": {"efficiency": 0.1}}
    assert bundle["analysis"]["annotations"] == {"survey_sim_efficiency": 0.1}


def test_main_wires_survey_sim_single_and_batch(tmp_path, monkeypatch):
    cfg = {
        "staging_dir": str(tmp_path / "staging"),
        "defaults": {
            "request_cpus": 1,
            "request_memory": 2048,
            "request_disk": 1024,
            "max_runtime_seconds": 3600,
            "singularity_image": "osdf:///fallback.sif",
            "use_wrapper": False,
        },
        "htcondor": {"project_name": "TEST"},
    }
    staged = [tmp_path / sb.SKYMAP_FILE, tmp_path / sb.OBSERVATIONS_FILE]
    for p in staged:
        p.write_text("{}")
    monkeypatch.setattr(ss, "stage", lambda *a, **k: staged)

    overrides, _, _ = main._stage_wrapper_job(
        cfg,
        {"wrapper": "survey_sim"},
        {
            "gcn_event": {"dateobs": "2026-12-01T00:00:00"},
            "analysis_parameters": {"wrapper": "survey_sim"},
        },
        "uuid1",
    )
    transfer = overrides["transfer_input_files"]
    for name in (
        "survey_sim_wrapper.py",
        "survey_sim_bridge.py",
        sb.SKYMAP_FILE,
        sb.OBSERVATIONS_FILE,
    ):
        assert name in transfer
    assert main.WRAPPER_DEFAULT_IMAGE["survey_sim"].endswith(
        "/nuclear-multimessenger-astronomy/survey-sim:latest"
    )
