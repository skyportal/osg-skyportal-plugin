"""Tests for the joint GW + kilonova (gw_kn) bridge, physics, wrapper, and plugin routing."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from services.gw import gw_kn_bridge, gw_kn_physics, gw_kn_staging, gw_kn_wrapper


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


def test_params_event_name_does_not_switch_data_source():
    p = gw_kn_bridge._params({"analysis_parameters": {"event_name": "GW170817"}})
    assert p["data_source"] == "gwdatafind"


def test_gwsl_catalogue_data_source_is_rejected(tmp_path):
    pytest.importorskip("gwsl.prior")
    params = gw_kn_bridge._params(
        {
            "analysis_parameters": {
                "data_source": "gwsl_catalogue",
                "trigger_time": 1187008882.43,
            }
        }
    )
    with pytest.raises(ValueError, match="Unsupported data_source"):
        gw_kn_bridge._load_gw_fd(params, tmp_path)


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

    from services.gw import igwn_strain

    sig = inspect.signature(igwn_strain.fetch_frames)
    bound = sig.bind("H", "H1_HOFT_C00", 1187008000.0, 1187009000.0, Path("/tmp"), host="h")
    assert bound.arguments["observatory"] == "H"
    assert bound.arguments["frametype"] == "H1_HOFT_C00"
    assert not hasattr(igwn_strain, "fetch_osdf")


def test_real_gwsl_bns_fiducial_search_and_light_travel_delays(tmp_path, monkeypatch):
    """Exercise BNS-tuned fiducial search + loudest-detector light-travel arrival times."""
    np = pytest.importorskip("numpy")
    gwsl_det = pytest.importorskip("gwsl.detectors")
    gwsl_inj = pytest.importorskip("gwsl.injections")
    gwsl_wf = pytest.importorskip("gwsl.waveforms")
    jnp = pytest.importorskip("jax.numpy")

    rate = 2048.0
    duration = 16.0
    n_tot = int(64 * rate)
    true_gps = 1187008882.43
    t_start_arr = true_gps - 48.0
    rng = np.random.default_rng(17)

    # Whole-second SkyPortal dateobs ("2017-08-17T12:41:04" -> 1187008882.0 vs true +0.43 s).
    rounded_params = gw_kn_bridge._params(
        {
            "ra": 197.450374,
            "dec": -23.381495,
            "analysis_parameters": {
                "data_source": "gwosc",
                "detectors": ["H1", "L1", "V1"],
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

    # Inject a realistic GW170817-like BNS signal (d_L=40 Mpc, colored design PSD noise) at
    # true_gps, with Virgo quieter than H1/L1 plus a false peak 0.9 s earlier in Virgo so
    # per-detector arrival times would mis-locate V1 while loudest-detector + light-travel
    # delays keeps V1 exact.
    freqs = np.fft.rfftfreq(n_tot, d=1.0 / rate)
    df_tot = rate / n_tot
    band = (freqs >= 30.0) & (freqs <= 512.0)
    hp, hc = gwsl_wf.phenomd_nrtidalv2(
        jnp.asarray(freqs[band]), 1.1975, 0.9, 0.0, 0.0, 300.0, 400.0, 40.0, 0.4, 20.0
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
    for det in ("H1", "L1", "V1"):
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
        f_psd, s_psd = gwsl_inj.design_psd(det)
        # Scale PSD to ~O2 sensitivity so network SNR is ~25-35 (GW170817-like).
        psd_full = 10.0 * np.interp(freqs, f_psd, s_psd)
        sigma = np.sqrt(psd_full / (4.0 * df_tot))
        noise_f = (rng.normal(size=freqs.size) + 1j * rng.normal(size=freqs.size)) * sigma
        noise_f[0] = noise_f[-1] = 0.0
        spec = noise_f
        spec[band] += h_band
        if det == "V1":
            # Add a false template-like spike 0.9 s earlier in Virgo to bait per-det search.
            spec[band] += 1.5 * h_band * np.exp(2j * np.pi * freqs[band] * 0.9)
        data_td = np.fft.irfft(spec, n=n_tot) * rate
        ts_map[det] = _FakeTS(data_td, t_start_arr, rate)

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
    assert gw_data_r["fiducial"]["M_c"] == pytest.approx(1.1975, abs=5e-4)
    assert gw_data_r["fiducial"]["q"] == pytest.approx(0.9)
    assert gw_data_r["fiducial"]["chi_1"] == pytest.approx(0.0)
    loudest_det, _loudest_t = gw_data_r["loudest_arrival"]
    assert loudest_det in ("H1", "L1")

    gw_like_search, _coords, _, _, _ = gw_kn_bridge._build_gw_for_sky(
        gw_data_r, rounded_params, ra_r, dec_r
    )

    # Compare against exact-fiducial, exact-arrival-time likelihood at the true parameters.
    exact_data = {
        **gw_data_r,
        "trigger_gps": true_gps,
        "fiducial": {
            "M_c": 1.1975,
            "q": 0.9,
            "chi_1": 0.0,
            "chi_2": 0.0,
            "lambda_1": 0.0,
            "lambda_2": 0.0,
        },
        "loudest_arrival": None,
    }
    gw_like_exact, _, _, _, _ = gw_kn_bridge._build_gw_for_sky(
        exact_data, rounded_params, ra_r, dec_r
    )
    pt_base = {
        "M_c": 1.1975,
        "q": 0.9,
        "chi_1": 0.0,
        "chi_2": 0.0,
        "lambda_1": 300.0,
        "lambda_2": 400.0,
        "d_L": 40.0,
        "iota": 0.4,
        "ra": ra_r,
        "dec": dec_r,
        "psi": 0.5,
    }
    ll_search = float(gw_like_search({**pt_base, "t_c": 0.43}))
    ll_exact = float(gw_like_exact({**pt_base, "t_c": 0.0}))
    assert math.isfinite(ll_search) and ll_search > 100.0
    assert abs(ll_search - ll_exact) < 0.2


def test_pack_em_data_and_cached_prewarm_and_batch_reuse(tmp_path):
    """Verify padded KN likelihood matches EMLikelihood, prewarm avoids IterationLimit,
    and a second candidate with different sky/photometry/redshift reuses compilation."""
    np = pytest.importorskip("numpy")
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    fiesta_like = pytest.importorskip("fiesta.inference.likelihood")
    gwsl_coords = pytest.importorskip("gwsl.coordinates")
    gwsl_data = pytest.importorskip("gwsl.data")
    gwsl_det = pytest.importorskip("gwsl.detectors")
    gwsl_inj = pytest.importorskip("gwsl.injections")
    gwsl_aligned = pytest.importorskip("gwsl.kernels.aligned")
    gwsl_prior = pytest.importorskip("gwsl.prior")

    filters = ("ps1::g", "ps1::r")
    model = gw_kn_bridge._get_surrogate("Bu2026_MLP", filters, None, single_precision=True)
    t0 = 57982.5285
    em_data = {
        "ps1::g": np.array(
            [[t0 + 1.0, 17.8, 0.1], [t0 + 2.0, 18.9, 0.15], [t0 + 4.0, 21.0, np.inf]]
        ),
        "ps1::r": np.array([[t0 + 1.0, 17.5, 0.1], [t0 + 3.0, 19.1, 0.2]]),
    }
    with jax.enable_x64(False):
        kn_like = fiesta_like.EMLikelihood(
            model, em_data, trigger_time=t0, data_tmin=0.3, data_tmax=10.0, error_budget=0.75
        )
        packed = gw_kn_bridge._pack_em_data(
            em_data, filters, trigger_mjd=t0, tmin=0.3, tmax=10.0, error_budget=0.75
        )
        theta = {
            "luminosity_distance": jnp.float32(42.0),
            "inclination_EM": jnp.float32(0.4),
            "redshift": jnp.float32(0.0098),
            "log10_mej_dyn": jnp.float32(-2.3),
            "v_ej_dyn": jnp.float32(0.22),
            "Ye_dyn": jnp.float32(0.25),
            "log10_mej_wind": jnp.float32(-1.4),
            "v_ej_wind": jnp.float32(0.08),
            "Ye_wind": jnp.float32(0.30),
        }
        ll_ref = float(kn_like(theta))
        ll_pad = float(gw_kn_bridge._eval_padded_kn_ll(model, filters, theta, packed))
    assert abs(ll_ref - ll_pad) < 1e-4

    # Prewarm completes cleanly without IterationLimit and writes cache files.
    cache_dir = tmp_path / "jax_cache"
    out_dir = gw_kn_bridge.prewarm_jax_cache(
        cache_dir, filters=list(filters), n_live=128, n_delete=64, max_iter=50
    )
    assert any(out_dir.iterdir())

    # Two distinct candidates reuse the compiled joint + KN + GW samplers (~0 s compile).
    trigger_gps = 1187008882.43
    duration = 128.0
    df = 1.0 / duration
    f = np.arange(23.0, 1024.0 + 0.5 * df, df)
    t_start = trigger_gps + 2.0 - duration
    t_trigger = trigger_gps - t_start
    detectors = ["H1", "L1", "V1"]
    pub = gwsl_prior.PUBLISHED["GW170817"]
    gmst = gwsl_det.sidereal_time(trigger_gps)
    rng = np.random.default_rng(42)
    psd, data = {}, {}
    for det in detectors:
        fp, sp = gwsl_inj.design_psd(det)
        psd[det] = 5.0 * np.exp(np.interp(np.log(f), np.log(fp), np.log(sp)))
        data[det] = (rng.normal(size=f.size) + 1j * rng.normal(size=f.size)) * np.sqrt(
            psd[det] / (4 * df)
        )
    fd = gwsl_data.FrequencyData(f, df, data, psd, t_start)
    fid = {"M_c": 1.1975, "q": 0.9, "chi_1": 0.0, "chi_2": 0.0, "lambda_1": 0.0, "lambda_2": 0.0}

    compile_times = []
    for ra_deg, dec_deg, z_val, mag_shift in (
        (197.45, -23.38, 0.0098, 0.0),
        (199.1, -21.5, None, 1.2),
    ):
        ra, dec = math.radians(ra_deg), math.radians(dec_deg)
        t_det = {
            det: float(
                t_trigger + float(gwsl_det.response(gwsl_det.detector(det), ra, dec, 0.0, gmst)[2])
            )
            for det in detectors
        }
        gw_like = gwsl_aligned.binned_likelihood(
            fd,
            detectors,
            trigger_gps,
            20.0,
            fid,
            t_det,
            epsilon=0.3,
            df_max=4.0,
            waveform="IMRPhenomD_NRTidalv2",
        )
        prior = gwsl_prior.TidalPrior(pub["bounds"], float(pub["lambda_max"]), ra, dec)
        weights = gwsl_coords.network_weights(fd, detectors)
        shift = gwsl_coords.linear_free_shift(
            **gw_like.linear_free, waveform="IMRPhenomD_NRTidalv2", f_ref=20.0
        )
        coords = gwsl_coords.SamplingCoordinates(prior, weights, gmst, shift)
        em_c = {k: v + np.array([0.0, mag_shift, 0.0]) for k, v in em_data.items()}
        with jax.enable_x64(False):
            em_p = gw_kn_bridge._pack_em_data(
                em_c, filters, trigger_mjd=t0, tmin=0.3, tmax=10.0, error_budget=0.75
            )
        out = gw_kn_bridge.run_joint_pe(
            gw_like,
            coords,
            kn_like,
            gw_kn_bridge.DEFAULT_BU2026_EXTRINSIC_PRIORS,
            fixed_redshift=z_val,
            n_live=128,
            n_delete=64,
            dlogz=1.0,
            max_iter=50,
            log=None,
            _kn_model=model,
            _kn_source="Bu2026_MLP",
            _filters=filters,
            _em_packed=em_p,
        )
        compile_times.append((out["joint"].time_compile, out["kn_only"].time_compile))
    assert compile_times[1][0] < 0.2
    assert compile_times[1][1] < 0.2


def test_batch_drops_unsupported_fiesta_filters(tmp_path, monkeypatch):
    """A stray unsupported filter on one candidate must not poison batch_filters."""
    pytest.importorskip("fiesta.utils")
    seen_batch_filters: list[tuple[str, ...] | None] = []

    def _fake_load(params, outdir):
        return {"trigger_gps": 1187008882.43, "detectors": ["H1", "L1"]}

    def _fake_run(
        sub_payload, *, outdir=None, resource_id="obj", seed=1, _gw_data=None, _batch_filters=None
    ):
        seen_batch_filters.append(_batch_filters)
        return {
            "status": "success",
            "message": "ok",
            "log_bayes_factor": 1.0,
            "posterior_medians": {"d_L": 42.0},
            "n_detections": 2,
        }

    monkeypatch.setattr(gw_kn_bridge, "_load_gw_fd", _fake_load)
    monkeypatch.setattr(gw_kn_bridge, "run_from_skyportal_inputs", _fake_run)

    phot_with_xrt = (
        "mjd,filter,mag,magerr\n"
        "57983.5,ztfg,17.5,0.1\n"
        "57984.5,ztfr,18.2,0.1\n"
        "57984.6,swiftxrt,19.0,0.2\n"
    )
    phot_clean = "mjd,filter,mag,magerr\n57983.5,ztfg,18.0,0.1\n57984.5,ztfr,18.5,0.1\n"
    payload = {
        "analysis_parameters": {"trigger_time": 1187008882.43},
        "candidates": [
            {"resource_id": "ZTF_xrt", "ra": 197.45, "dec": -23.38, "photometry": phot_with_xrt},
            {"resource_id": "ZTF_ok", "ra": 198.0, "dec": -22.5, "photometry": phot_clean},
        ],
    }
    res = gw_kn_bridge.run_batch_from_skyportal_inputs(payload, outdir=tmp_path)
    assert res["status"] == "success"
    assert len(seen_batch_filters) == 2
    for bf in seen_batch_filters:
        assert bf == ("ztfg", "ztfr")
        assert "swiftxrt" not in bf
