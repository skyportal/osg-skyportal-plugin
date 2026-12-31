"""Tests for the joint GW + kilonova (gw_kn) bridge, physics, wrapper, and plugin routing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import gw_kn_bridge
import gw_kn_physics
import gw_kn_staging
import gw_kn_wrapper


def test_params_gcn_event_and_sky_radians():
    payload = {
        "ra": 197.450374,
        "dec": -23.381495,
        "gcn_event": {"gps": 1187008882.43},
        "analysis_parameters": {},
    }
    p = gw_kn_bridge._params(payload)
    assert p["trigger_time"] == pytest.approx(1187008882.43)
    assert p["error_budget"] == pytest.approx(0.75)
    assert p["data_source"] == "gwdatafind"
    ra_rad, dec_rad = gw_kn_bridge._sky_radians(p)
    assert ra_rad == pytest.approx(math.radians(197.450374))
    assert dec_rad == pytest.approx(math.radians(-23.381495))


def test_params_event_name_defaults_to_gwsl_catalogue():
    p = gw_kn_bridge._params({"analysis_parameters": {"event_name": "GW170817"}})
    assert p["data_source"] == "gwsl_catalogue"


def test_insufficient_data_reason_checks():
    assert gw_kn_bridge.insufficient_data_reason({"analysis_parameters": {"dry_run": True}}) is None
    assert gw_kn_bridge.insufficient_data_reason({"photometry": "a"}) is not None
    assert (
        gw_kn_bridge.insufficient_data_reason(
            {"photometry": "a", "analysis_parameters": {"trigger_time": 1187008882.43}}
        )
        is not None
    )
    assert (
        gw_kn_bridge.insufficient_data_reason(
            {
                "analysis_parameters": {
                    "trigger_time": 1187008882.43,
                    "ra": 197.45,
                    "dec": -23.38,
                }
            }
        )
        is not None
    )
    assert (
        gw_kn_bridge.insufficient_data_reason(
            {
                "photometry": "mjd,filter,mag,magerr\n57983,ztfg,17.5,0.05\n",
                "analysis_parameters": {
                    "trigger_time": 1187008882.43,
                    "ra": 197.45,
                    "dec": -23.38,
                },
            }
        )
        is None
    )
    # UI one-click flow: gcn_dateobs + resource_id (ra/dec resolved by gw_kn_staging).
    assert (
        gw_kn_bridge.insufficient_data_reason(
            {
                "resource_id": "ZTF26aaaaaaa",
                "photometry": "mjd,filter,mag,magerr\n57983,ztfg,17.5,0.05\n",
                "analysis_parameters": {"gcn_dateobs": "2017-08-17T12:41:04.43"},
            }
        )
        is None
    )
    # Multi-candidate batch mode.
    assert (
        gw_kn_bridge.insufficient_data_reason(
            {
                "candidates": [{"resource_id": "ZTF1", "photometry": "a"}],
                "analysis_parameters": {"gcn_dateobs": "2017-08-17T12:41:04.43"},
            }
        )
        is None
    )


def test_staging_resolves_source_sky_and_gcn_dateobs(tmp_path, monkeypatch):
    assert gw_kn_staging.iso_to_gps("2017-08-17T12:41:04.43") == pytest.approx(
        1187008882.43, abs=1e-3
    )

    class _FakeResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            pass

        def json(self):
            return {"data": self._data}

    def _fake_get(url, headers=None, timeout=None):
        if url.endswith("/api/sources/ZTF1"):
            return _FakeResp({"ra": 197.450374, "dec": -23.381495, "redshift": 0.0098})
        if url.endswith("/api/sources/ZTF2"):
            return _FakeResp({"ra": 198.1, "dec": -22.5, "redshift": None})
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(gw_kn_staging.requests, "get", _fake_get)
    cfg = {"skyportal": {"base_url": "http://sp.test", "api_token": "tok123"}}
    inputs = {
        "resource_id": "ZTF1",
        "photometry": "mjd,filter,mag,magerr\n57983,ztfg,17.5,0.05\n",
        "candidates": [{"resource_id": "ZTF2", "photometry": "p2"}],
        "analysis_parameters": {"gcn_dateobs": "2017-08-17T12:41:04.43"},
    }
    gw_kn_staging.stage(cfg, inputs, tmp_path)
    staged = json.loads((tmp_path / "inputs.json").read_text())
    p = staged["analysis_parameters"]
    assert p["trigger_time"] == pytest.approx(1187008882.43, abs=1e-3)
    assert p["ra"] == pytest.approx(197.450374)
    assert p["dec"] == pytest.approx(-23.381495)
    assert p["redshift"] == pytest.approx(0.0098)
    assert staged["candidates"][0]["ra"] == pytest.approx(198.1)
    assert staged["candidates"][0]["dec"] == pytest.approx(-22.5)


def test_batch_loads_gw_strain_once_and_ranks_candidates(tmp_path, monkeypatch):
    load_calls = []

    def _fake_load(params, outdir):
        load_calls.append(params)
        return {"trigger_gps": 1187008882.43, "detectors": ["H1", "L1", "V1"]}

    bf_map = {"ZTF_low": -4.2, "ZTF_best": 9.8, "ZTF_mid": 1.1}

    def _fake_run(sub_payload, *, outdir=None, resource_id="obj", seed=1, _gw_data=None):
        assert _gw_data is not None
        rf = Path(outdir) / f"{resource_id}.json"
        rf.write_text(json.dumps({"log_z_joint": 100.0, "log_bayes_factor_assoc_err": 0.3}))
        return {
            "status": "success",
            "message": "ok",
            "log_bayes_factor": bf_map[resource_id],
            "posterior_medians": {"d_L": 43.5},
            "n_detections": 8,
            "json_result_file": str(rf),
        }

    monkeypatch.setattr(gw_kn_bridge, "_load_gw_fd", _fake_load)
    monkeypatch.setattr(gw_kn_bridge, "run_from_skyportal_inputs", _fake_run)

    payload = {
        "analysis_parameters": {"trigger_time": 1187008882.43},
        "candidates": [
            {"resource_id": "ZTF_low", "ra": 197.0, "dec": -23.0, "photometry": "p1"},
            {"resource_id": "ZTF_best", "ra": 197.45, "dec": -23.38, "photometry": "p2"},
            {"resource_id": "ZTF_mid", "ra": 198.0, "dec": -22.0, "photometry": "p3"},
        ],
    }
    res = gw_kn_bridge.run_batch_from_skyportal_inputs(payload, outdir=tmp_path)
    assert len(load_calls) == 1
    assert res["status"] == "success"
    assert res["log_bayes_factor"] == pytest.approx(9.8)
    data = json.loads(Path(res["json_result_file"]).read_text())
    assert [c["resource_id"] for c in data["ranked_candidates"]] == [
        "ZTF_best",
        "ZTF_mid",
        "ZTF_low",
    ]


def test_wrapper_batch_dry_run_and_prewarm_cli(tmp_path, monkeypatch, capsys):
    res = gw_kn_wrapper.run(
        {
            "candidates": [{"resource_id": "ZTF1"}, {"resource_id": "ZTF2"}],
            "analysis_parameters": {"dry_run": True},
        }
    )
    assert res["status"] == "success"
    assert len(res["ranked_candidates"]) == 2

    called = {}

    def _fake_prewarm(cache_dir, **kwargs):
        called["cache_dir"] = str(cache_dir)
        called.update(kwargs)
        return Path(cache_dir)

    monkeypatch.setattr(gw_kn_bridge, "prewarm_jax_cache", _fake_prewarm)
    rc = gw_kn_wrapper.main(
        ["--prewarm-cache", str(tmp_path / "jcache"), "--coupling", "coupled", "--n-live", "512"]
    )
    assert rc == 0
    assert called["coupling"] == "coupled"
    assert called["n_live"] == 512
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "success"


def test_gps_to_mjd_gw170817():
    assert gw_kn_physics.gps_to_mjd(1187008882.43) == pytest.approx(57982.5285235, abs=1e-6)


def test_irls_hyperbolic_helpers_detect_heavy_tail_and_downweight():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")

    rng = np.random.default_rng(7)
    n = 2000
    yy_clean = rng.exponential(scale=2.0, size=n)
    yy_glitch = yy_clean.copy()
    yy_glitch[400:460] += 800.0

    a_clean, d_clean = gw_kn_physics.fit_hyperbolic_shape_1d(yy_clean)
    a_glitch, d_glitch = gw_kn_physics.fit_hyperbolic_shape_1d(yy_glitch)
    assert a_clean * d_clean > 20.0
    assert a_glitch * d_glitch < 15.0

    segs = gw_kn_physics.build_segments(n, 4)
    psd = np.ones(n)
    two_w1, psd_eff = gw_kn_physics.irls_weights_and_effective_psd(
        yy_glitch, psd, np.full(4, a_glitch), np.full(4, d_glitch), segs
    )
    assert float(np.median(psd_eff[400:460])) > 10.0 * float(np.median(psd_eff[1000:1500]))
    assert two_w1.shape == (n,)

    ll_ex = np.array([-10.0, -10.1, -9.9, -10.05])
    ll_ap = np.array([-10.0, -10.0, -10.0, -10.0])
    w, ess_frac, _ = gw_kn_physics.importance_reweight_ess(ll_ex, ll_ap)
    assert float(np.sum(w)) == pytest.approx(1.0)
    assert ess_frac > 0.99


def test_wrapper_dry_run_and_bundle(tmp_path):
    res = gw_kn_wrapper.run({"analysis_parameters": {"dry_run": True, "source": "Bu2026_MLP"}})
    assert res["status"] == "success"
    assert res["_stub"] is True

    rf = tmp_path / "result.json"
    rf.write_text(json.dumps({"log_bayes_factor_assoc": 12.5}))
    bundle = gw_kn_wrapper.bundle_for_skyportal(
        {
            "status": "success",
            "message": "gw_kn fit complete, ln B_assoc=12.50",
            "source": "gw_kn_Bu2026_MLP",
            "json_result_file": str(rf),
            "model_lightcurve": {"ztfg": [[57983.0, 17.5, 17.2, 17.8]]},
            "posterior_samples": {"d_L": [43.5, 44.0]},
            "n_detections": 10,
        }
    )
    assert bundle["status"] == "success"
    assert bundle["analysis"]["model_name"] == "gw_kn_Bu2026_MLP"
    assert bundle["analysis"]["results"]["data"]["log_bayes_factor_assoc"] == 12.5
    assert "ztfg" in bundle["analysis"]["model_lightcurve"]
    assert bundle["analysis"]["n_detections"] == 10


def test_main_wrapper_spec_and_gpu_submit(plugin_cfg, last_submit_desc):
    import main

    plugin_dir = Path(main.__file__).parent
    wrapper_name, wrapper_files = main._wrapper_spec("gw_kn", plugin_dir)
    assert wrapper_name == "gw_kn_wrapper.py"
    basenames = {p.name for p in wrapper_files}
    assert {
        "gw_kn_wrapper.py",
        "gw_kn_bridge.py",
        "gw_kn_physics.py",
        "fiesta_bridge.py",
        "igwn_strain.py",
    }.issubset(basenames)

    cache_dir = Path(plugin_cfg["staging_dir"]) / "prewarmed_jax_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "entry.bin").write_bytes(b"xla")
    plugin_cfg["jax_cache_dir"] = str(cache_dir)

    main.submit_job(
        plugin_cfg,
        analysis_name="gw_kn_osg",
        resource_id="ZTF26aaaaaaa",
        callback_url="http://sp/cb",
        callback_method="POST",
        inputs={
            "photometry": "mjd,filter,mag,magerr\n57983,ztfg,17.5,0.05\n",
            "analysis_parameters": {"wrapper": "gw_kn", "dry_run": True},
        },
    )
    desc = last_submit_desc
    assert desc["arguments"] == "python3 gw_kn_wrapper.py"
    assert int(desc["request_gpus"]) == 1
    assert "gw-kn-gpu:latest" in desc["+SingularityImage"]
    assert "JAX_COMPILATION_CACHE_DIR=prewarmed_jax_cache" in desc["environment"]
    assert str(cache_dir.resolve()) in desc["transfer_input_files"]
