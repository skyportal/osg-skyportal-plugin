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


def test_weighted_median_differs_from_mean_on_skewed_samples():
    np = pytest.importorskip("numpy")

    # Heavy outlier at 100 pulls weighted mean to ~20.8, while weighted median stays at 1.0.
    samples = np.array([1.0, 1.0, 1.0, 100.0])
    weights = np.array([0.3, 0.3, 0.2, 0.2])
    mean = float(np.sum(weights * samples))
    med = gw_kn_bridge._weighted_median(samples, weights)
    assert mean > 20.0
    assert med == pytest.approx(1.0)

    # Shuffled equal-split weights: midpoint CDF places the median right at 15.0.
    med2 = gw_kn_bridge._weighted_median([20.0, 10.0], [0.5, 0.5])
    assert med2 == pytest.approx(15.0)
    # Shuffled unimodal weights: median lands on the mode at 20.0.
    med3 = gw_kn_bridge._weighted_median([30.0, 10.0, 20.0], [0.25, 0.25, 0.5])
    assert med3 == pytest.approx(20.0)


def test_igwn_strain_fetch_frames_signature_matches_bridge():
    import inspect

    import igwn_strain

    sig = inspect.signature(igwn_strain.fetch_frames)
    bound = sig.bind("H", "H1_HOFT_C00", 1187008000.0, 1187009000.0, Path("/tmp"), host="h")
    assert bound.arguments["observatory"] == "H"
    assert bound.arguments["frametype"] == "H1_HOFT_C00"
    assert not hasattr(igwn_strain, "fetch_osdf")


def test_real_gwsl_catalogue_event_and_rounded_dateobs_bounds(tmp_path, monkeypatch):
    """Exercise real gwsl.data.Event, frequency_domain, Bounds, search, and CompiledLikelihood."""
    np = pytest.importorskip("numpy")
    gwsl_data = pytest.importorskip("gwsl.data")
    gwsl_prior = pytest.importorskip("gwsl.prior")
    gwsl_inj = pytest.importorskip("gwsl.injections")
    gwsl_wf = pytest.importorskip("gwsl.waveforms")
    gwsl_det = pytest.importorskip("gwsl.detectors")
    jnp = pytest.importorskip("jax.numpy")

    rate = 2048.0
    duration = 16.0
    n_tot = int(64 * rate)
    true_gps = 1187008882.43
    t_start_arr = true_gps - 48.0
    rng = np.random.default_rng(17)

    # Construct a real gwsl.data.Event (no HF download) and run the gwsl_catalogue path.
    f_psd, s_h1 = gwsl_inj.design_psd("H1")
    _, s_l1 = gwsl_inj.design_psd("L1")
    strain = {
        "H1": (rng.normal(0.0, 1e-21, size=n_tot), t_start_arr, rate),
        "L1": (rng.normal(0.0, 1e-21, size=n_tot), t_start_arr, rate),
    }
    psd = {"H1": (f_psd, s_h1), "L1": (f_psd, s_l1)}
    settings = {
        "detectors": ["H1", "L1"],
        "trigger_time": true_gps,
        "duration": duration,
        "post_trigger_duration": 2.0,
        "tukey_roll_off": 0.4,
        "f_min": {"H1": 30.0, "L1": 30.0},
        "f_max": {"H1": 512.0, "L1": 512.0},
        "f_ref": 20.0,
    }
    real_event = gwsl_data.Event(
        name="GW170817",
        detectors=["H1", "L1"],
        strain=strain,
        psd=psd,
        settings=settings,
        priors={},
        info={"simulated": True},
        calibration={},
    )
    monkeypatch.setattr(gwsl_data, "load_event", lambda name: real_event)

    cat_params = gw_kn_bridge._params({"analysis_parameters": {"event_name": "GW170817"}})
    gw_data_cat = gw_kn_bridge._load_gw_fd(cat_params, tmp_path)
    assert isinstance(gw_data_cat["fd"], gwsl_data.FrequencyData)
    assert isinstance(gw_data_cat["bounds"], gwsl_prior.Bounds)
    gw_like, coords, ra_rad, dec_rad, _meta = gw_kn_bridge._build_gw_for_sky(
        gw_data_cat, cat_params, None, None
    )
    assert math.isfinite(ra_rad) and math.isfinite(dec_rad)
    assert hasattr(gw_like, "with_shift")
    assert coords is not None

    # Exercise the non-catalogue Bounds + search path with a whole-second SkyPortal dateobs
    # ("2017-08-17T12:41:04" -> 1187008882.0 vs true signal at 1187008882.43, +0.43 s offset).
    rounded_params = gw_kn_bridge._params(
        {
            "ra": 197.450374,
            "dec": -23.381495,
            "analysis_parameters": {
                "data_source": "gwosc",
                "detectors": ["H1", "L1"],
                "gcn_dateobs": "2017-08-17T12:41:04",
                "duration": duration,
                "psd_seconds": 32.0,
                "sample_rate": int(rate),
                "f_min": 30.0,
                "f_max": 512.0,
            },
        }
    )
    assert rounded_params["trigger_time"] == pytest.approx(1187008882.0, abs=1e-3)

    # Inject a loud BNS signal at true_gps (+0.43 s after the rounded trigger) into time domain.
    freqs = np.fft.rfftfreq(n_tot, d=1.0 / rate)
    band = (freqs >= 30.0) & (freqs <= 512.0)
    hp, hc = gwsl_wf.phenomd_nrtidalv2(
        jnp.asarray(freqs[band]), 1.1975, 0.9, 0.0, 0.0, 300.0, 400.0, 20.0, 0.4, 20.0
    )
    gmst = gwsl_det.sidereal_time(true_gps)
    ra_r, dec_r = math.radians(197.450374), math.radians(-23.381495)

    class _FakeRate:
        def __init__(self, val):
            self.value = val

    class _FakeTS:
        def __init__(self, vals, t0, fs):
            self.value = np.asarray(vals, dtype=float)
            self._t0 = t0
            self.sample_rate = _FakeRate(fs)

        def crop(self, start, end):
            i0 = int(round((start - self._t0) * self.sample_rate.value))
            i1 = int(round((end - self._t0) * self.sample_rate.value))
            return _FakeTS(self.value[i0:i1], start, self.sample_rate.value)

    ts_map = {}
    for det in ("H1", "L1"):
        fp, fc, delay = gwsl_det.response(gwsl_det.detector(det), ra_r, dec_r, 0.5, gmst)
        h_band = np.array(
            gwsl_det.project(
                jnp.asarray(freqs[band]),
                np.array(hp),
                np.array(hc),
                float(fp),
                float(fc),
                true_gps - t_start_arr + float(delay),
            ),
            dtype=complex,
        )
        spec = np.zeros(freqs.size, dtype=complex)
        spec[band] = h_band
        sig_td = np.fft.irfft(spec, n=n_tot) * rate
        ts_map[det] = _FakeTS(sig_td + rng.normal(0.0, 1e-22, size=n_tot), t_start_arr, rate)

    import sys
    import types

    fake_ts_cls = types.SimpleNamespace(
        fetch_open_data=staticmethod(lambda det, s, e, cache=True: ts_map[det])
    )
    fake_gwpy_ts = types.ModuleType("gwpy.timeseries")
    fake_gwpy_ts.TimeSeries = fake_ts_cls
    fake_gwpy = types.ModuleType("gwpy")
    fake_gwpy.timeseries = fake_gwpy_ts
    monkeypatch.setitem(sys.modules, "gwpy", fake_gwpy)
    monkeypatch.setitem(sys.modules, "gwpy.timeseries", fake_gwpy_ts)

    gw_data_r = gw_kn_bridge._load_gw_fd(rounded_params, tmp_path)
    assert gw_data_r["bounds"].t_c[0] < 0.43 < gw_data_r["bounds"].t_c[1]
    t_expected_h1 = (
        true_gps
        - gw_data_r["fd"].t_start
        + float(gwsl_det.response(gwsl_det.detector("H1"), ra_r, dec_r, 0.5, gmst)[2])
    )
    # Coarse template bank (~1% M_c spacing) lands well within gwsl's SHIFT_MAX = 0.05 s.
    assert abs(gw_data_r["t_detectors_default"]["H1"] - t_expected_h1) < 0.05
    gw_like_r, _coords_r, _, _, _ = gw_kn_bridge._build_gw_for_sky(
        gw_data_r, rounded_params, ra_r, dec_r
    )
    ll_val = float(
        gw_like_r(
            {
                "M_c": 1.1975,
                "q": 0.9,
                "chi_1": 0.0,
                "chi_2": 0.0,
                "lambda_1": 300.0,
                "lambda_2": 400.0,
                "d_L": 20.0,
                "iota": 0.4,
                "ra": ra_r,
                "dec": dec_r,
                "psi": 0.5,
                "t_c": 0.43,
            }
        )
    )
    assert math.isfinite(ll_val) and ll_val > 10.0
