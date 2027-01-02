"""Unit tests for survey_sim_staging (SkyPortal skymap & observation staging)."""

from __future__ import annotations

import json

import numpy as np

from services.surveys import survey_sim_staging as ss


class _FakeResp:
    def __init__(self, json_data=None, content: bytes = b""):
        self._json = json_data
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return self._json


def test_iso_to_mjd_and_band_normalization():
    # 2024-01-01T00:00:00Z is MJD 60310.0.
    assert ss.iso_to_mjd("2024-01-01T00:00:00Z") == 60310.0
    assert ss.iso_to_mjd(60310.5) == 60310.5
    assert ss.normalize_band("ztfg") == "g"
    assert ss.normalize_band("lsstr") == "r"
    assert ss.normalize_band("u") == "u"


def test_stage_fetches_skymap_and_executed_observations(tmp_path, monkeypatch):
    seen_urls: list[tuple[str, dict | None]] = []

    def fake_get(url, params=None, headers=None, timeout=None):
        seen_urls.append((url, params))
        if url.endswith("/download"):
            return _FakeResp(content=b"FAKEFITS")
        return _FakeResp(
            json_data={
                "data": {
                    "observations": [
                        {
                            "obstime": "2026-12-01T01:00:00",
                            "filt": "ztfr",
                            "limmag": 20.8,
                            "exposure_time": 30,
                            "field": {"ra": 120.0, "dec": 15.0},
                        }
                    ]
                }
            }
        )

    monkeypatch.setattr(ss.requests, "get", fake_get)
    monkeypatch.setattr(
        ss,
        "rasterize_fits_skymap",
        lambda raw, nside=128: {
            "nside": np.int64(4),
            "prob": np.full(192, 1.0 / 192),
            "distmu": np.full(192, 100.0),
        },
    )

    cfg = {"skyportal": {"base_url": "https://fritz.science", "api_token": "tok123"}}
    inputs = {
        "gcn_event": {
            "dateobs": "2026-12-01T00:00:00",
            "localization_name": "bayestar.fits.gz",
            "skymap_url": "/api/localization/2026-12-01T00:00:00/name/bayestar.fits.gz/download",
        },
        "analysis_parameters": {"instrument_name": "ZTF", "window_days": 2.0},
    }

    staged = ss.stage(cfg, inputs, tmp_path)
    names = {p.name for p in staged}
    assert names == {ss.SKYMAP_FILE, ss.OBSERVATIONS_FILE}

    obs_bundle = json.loads((tmp_path / ss.OBSERVATIONS_FILE).read_text())
    assert obs_bundle["instrument"] == "ZTF"
    assert obs_bundle["hw_ra"] == 3.43
    assert len(obs_bundle["observations"]) == 1
    assert obs_bundle["observations"][0]["band"] == "r"
    assert obs_bundle["observations"][0]["five_sigma_depth"] == 20.8

    with np.load(tmp_path / ss.SKYMAP_FILE) as data:
        assert int(data["nside"]) == 4
        assert "distmu" in data

    assert any("/api/observation" in u for u, _ in seen_urls)


def test_stage_fetches_observation_plan(tmp_path, monkeypatch):
    def fake_get(url, params=None, headers=None, timeout=None):
        assert url.endswith("/api/observation_plan/42")
        assert params == {"includePlannedObservations": True}
        return _FakeResp(
            json_data={
                "data": {
                    "observation_plans": [
                        {
                            "instrument": {"name": "Rubin"},
                            "planned_observations": [
                                {
                                    "obstime": "2026-12-01T02:00:00",
                                    "filt": "lsstg",
                                    "exposure_time": 30,
                                    "field": {"ra": 10.0, "dec": -20.0},
                                }
                            ],
                        }
                    ],
                }
            }
        )

    monkeypatch.setattr(ss.requests, "get", fake_get)
    cfg = {"skyportal": {"base_url": "https://fritz.science", "api_token": "tok123"}}
    inputs = {"analysis_parameters": {"observation_plan_id": 42, "default_depth": 24.0}}
    staged = ss.stage(cfg, inputs, tmp_path)
    assert [p.name for p in staged] == [ss.OBSERVATIONS_FILE]
    obs_bundle = json.loads((tmp_path / ss.OBSERVATIONS_FILE).read_text())
    assert obs_bundle["hw_ra"] == 1.75
    assert obs_bundle["observations"][0]["five_sigma_depth"] == 24.0


def test_stage_skips_when_unconfigured_or_inline(tmp_path):
    cfg = {"skyportal": {"base_url": "http://localhost:5000", "api_token": "replace_with_token"}}
    assert ss.stage(cfg, {"gcn_event": {"dateobs": "2026-12-01T00:00:00"}}, tmp_path) == []

    cfg_ok = {"skyportal": {"base_url": "https://fritz.science", "api_token": "tok123"}}
    assert (
        ss.stage(
            cfg_ok,
            {"analysis_parameters": {"survey": "ztf_boom"}},
            tmp_path,
        )
        == []
    )
