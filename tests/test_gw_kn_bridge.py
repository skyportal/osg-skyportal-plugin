"""Tests for the joint GW + kilonova (gw_kn) bridge, physics, wrapper, and plugin routing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import gw_kn_bridge
import gw_kn_physics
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
