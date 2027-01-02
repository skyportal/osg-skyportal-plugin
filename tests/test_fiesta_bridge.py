"""The fiesta bridge's photometry -> data-file conversion, focused on the
SNR >= 5 detection cut that keeps sub-threshold forced photometry (which still
carries a mag) out of the detection set."""

from pathlib import Path

import pytest

from services.lightcurves import fiesta_bridge

HEADER = "mjd,filter,mag,magerr,flux,fluxerr,limiting_mag"


def _payload(tmp_path, rows):
    p = tmp_path / "phot.csv"
    p.write_text(HEADER + "\n" + "\n".join(rows) + "\n")
    return {"photometry": str(p)}


def test_subthreshold_forced_photometry_is_an_upper_limit_not_a_detection(tmp_path):
    payload = _payload(
        tmp_path,
        [
            "100.0,ztfg,19.0,0.05,1000,50,20.5",  # SNR 20 -> detection
            "100.0,ztfg,21.0,0.5,100,50,21.5",  # SNR 2  -> upper limit, same epoch
        ],
    )
    path, _min_mjd, _filters, n_det = fiesta_bridge._write_data_file(payload, tmp_path)
    assert n_det == 1
    assert fiesta_bridge.count_detections(payload) == 1
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    assert sum(1 for ln in lines if not ln.endswith("inf")) == 1  # one real point
    assert any(ln.endswith("inf") for ln in lines)  # the sub-threshold one, censored


def test_snr_falls_back_to_magerr_when_flux_columns_absent(tmp_path):
    # Mag-only photometry (e.g. external spectrograph phot): SNR ~= 1.0857/magerr.
    payload = _payload(
        tmp_path,
        [
            "100.0,ztfr,19.0,0.05,,,20.5",  # SNR ~22 -> detection
            "101.0,ztfr,21.0,0.5,,,21.5",  # SNR ~2  -> not a detection
        ],
    )
    _path, _min_mjd, _filters, n_det = fiesta_bridge._write_data_file(payload, tmp_path)
    assert n_det == 1


def test_bright_forced_photometry_still_counts(tmp_path):
    # A high-SNR forced-photometry point is a real detection and must be kept.
    payload = _payload(tmp_path, ["100.0,ztfg,19.0,0.05,1000,20,20.5"])  # SNR 50
    assert fiesta_bridge.count_detections(payload) == 1


def test_dedupe_and_bin_dense_detections(tmp_path):
    # Duplicate alert + forced-phot at nearly identical MJD collapses to smaller magerr.
    payload = _payload(
        tmp_path,
        [
            "60000.5000,ztfg,19.1,0.10,830,80,20.5",
            "60000.5002,ztfg,19.0,0.05,910,45,20.5",
        ],
    )
    assert fiesta_bridge.count_detections(payload) == 1

    # >200 points get inverse-variance binned into 0.5 d per-filter bins.
    dense = [(60000.0 + 0.01 * i, "ztfg", 19.0, 0.1) for i in range(250)]
    binned = fiesta_bridge._bin_dense_detections(dense)
    assert len(binned) < 20


def test_fiesta_overlay_clips_unphysical_magnitudes():
    import numpy as np

    class FakeModel:
        def predict(self, x):
            return np.array([1.0, 10.0, 50.0]), {"ztfg": np.array([19.0, 22.0, 85.0])}

    curve = fiesta_bridge._fiesta_model_lightcurve(
        FakeModel(),
        {"tau_m": np.array([10.0, 12.0])},
        {"redshift": 0.0},
        ["ztfg"],
        trigger_time=60000.0,
        mag_max=28.0,
    )
    assert len(curve["ztfg"]) == 2
    assert all(p[1] <= 28.0 and p[3] <= 28.0 for p in curve["ztfg"])


def test_drop_unsupported_filters_skips_unrecognized_bands(monkeypatch):
    import sys
    import types

    class FakeFilter:
        def __init__(self, name):
            if name not in ("ztfg", "lsstr"):
                raise ValueError(f"Filter {name} not recognized")

    filters_mod = types.ModuleType("fiesta.filters")
    filters_mod.Filter = FakeFilter
    monkeypatch.setitem(sys.modules, "fiesta", types.ModuleType("fiesta"))
    monkeypatch.setitem(sys.modules, "fiesta.filters", filters_mod)

    out = fiesta_bridge._drop_unsupported_filters(
        {"ztfg": [[1, 19, 0.1]], "gotol": [[1, 19, 0.1]], "lsstr": [[2, 20, 0.1]]}
    )
    assert list(out) == ["ztfg", "lsstr"]


def test_arnett_default_param_ranges_are_physical():
    """ArnettModel params must not fall into generic (-1, 5) / (-1.5, 2) / (0.01, 1) defaults."""
    tau_lo, tau_hi = fiesta_bridge._default_param_range("tau_m")
    assert tau_lo >= 1.0 and tau_hi >= 30.0  # strictly positive diffusion time in days

    mni_lo, mni_hi = fiesta_bridge._default_param_range("log10_mni")
    assert mni_lo <= -2.0 and mni_hi <= 0.5  # <= ~3 M_sun, not 100 M_sun

    v_lo, v_hi = fiesta_bridge._default_param_range("v_phot")
    assert v_lo >= 0.2 and v_hi >= 2.0  # units of 1e9 cm/s (2000-20000+ km/s)

    t0_lo, t0_hi = fiesta_bridge._default_param_range("t_0")
    assert t0_lo >= 1.0 and t0_hi >= 50.0  # positive gamma-ray trapping timescale

    # Phenomenological t0 (peak time relative to trigger) keeps its existing range.
    assert fiesta_bridge._default_param_range("t0") == (-5.0, 30.0)


def test_time_shifted_lightcurve_interpolates_draws_onto_common_mjd_grid():
    """Each draw in a time-shifted model has a different t0, so the overlay
    must align draws on a shared MJD grid rather than stacking shifted arrays."""
    import numpy as np

    class FakeInner:
        name = "ArnettModel"
        filters = ["ztfg"]
        Filters = []
        times = np.array([1.0, 5.0, 10.0, 20.0])
        parameter_names = ["tau_m", "log10_mni", "v_phot"]

        def predict(self, x):
            # Linear brightness profile in source-frame days.
            return self.times, {"ztfg": 18.0 + 0.1 * self.times}

    wrapped = fiesta_bridge._TimeShiftedModel(FakeInner())
    assert "t0" in wrapped.parameter_names
    assert wrapped.returns_observer_times is True

    posterior = {
        "tau_m": np.array([10.0, 10.0, 10.0]),
        "log10_mni": np.array([-0.3, -0.3, -0.3]),
        "v_phot": np.array([1.0, 1.0, 1.0]),
        "t0": np.array([-15.0, -10.0, -5.0]),
    }
    curve = fiesta_bridge._fiesta_model_lightcurve(
        wrapped, posterior, {"redshift": 0.1}, ["ztfg"], trigger_time=61370.0
    )
    pts = curve["ztfg"]
    assert len(pts) > 0
    # Common grid anchored at median t0=-10, z=0.1: first point 61370 + 1*1.1 - 10 = 61361.1
    assert pts[0][0] == pytest.approx(61370.0 + 1.0 * 1.1 - 10.0)
    # Earlier t0 draw is older (fainter), later t0 draw is younger (brighter) -> non-zero spread.
    assert any(p[2] < p[1] < p[3] for p in pts)


def test_resolve_redshift_handles_bare_and_empty_values():
    assert fiesta_bridge._resolve_redshift({"redshift": None}) is None
    assert fiesta_bridge._resolve_redshift({"redshift": ""}) is None
    assert fiesta_bridge._resolve_redshift({"redshift": "0.1"}) == pytest.approx(0.1)
    assert fiesta_bridge._resolve_redshift({"redshift": "redshift\n0.1\n"}) == pytest.approx(0.1)
    assert fiesta_bridge._resolve_redshift({"redshift": "redshift\n--\n"}) is None


def test_build_fiesta_prior_for_time_shifted_arnett(monkeypatch):
    """_TimeShiftedModel gets explosion-offset t0 in (-30, -0.1) and physical Arnett priors."""
    import sys
    import types

    class FakeUniform:
        def __init__(self, xmin, xmax, naming):
            self.xmin, self.xmax, self.naming = xmin, xmax, naming

    class FakePrior:
        def __init__(self, priors):
            self.priors = {p.naming[0]: (p.xmin, p.xmax) for p in priors}

    prior_mod = types.ModuleType("fiesta.inference.prior")
    prior_mod.Uniform = FakeUniform
    prior_mod.Sine = FakeUniform
    prior_mod.ConstrainedPrior = FakePrior
    monkeypatch.setitem(sys.modules, "fiesta", types.ModuleType("fiesta"))
    monkeypatch.setitem(sys.modules, "fiesta.inference", types.ModuleType("fiesta.inference"))
    monkeypatch.setitem(sys.modules, "fiesta.inference.prior", prior_mod)

    class FakeArnett:
        name = "ArnettModel"
        filters = ["ztfg"]
        Filters = []
        times = [0.1, 60.0]
        parameter_names = ["tau_m", "log10_mni", "v_phot"]

    wrapped = fiesta_bridge._TimeShiftedModel(FakeArnett())
    prior = fiesta_bridge._build_fiesta_prior(wrapped, "analytic", {}, sample_distance=True)
    assert prior.priors["tau_m"] == (1.0, 40.0)
    assert prior.priors["log10_mni"] == (-2.5, 0.3)
    assert prior.priors["v_phot"] == (0.3, 3.0)
    assert prior.priors["t0"] == (-30.0, -0.1)
    assert prior.priors["luminosity_distance"] == (1.0, 1500.0)


def test_time_shifted_predict_prepends_flat_dark_guard_points(monkeypatch):
    """Pre-explosion guard points at 99 mag keep linear left-extrapolation dark."""
    import sys
    import types

    import numpy as np

    jax_mod = types.ModuleType("jax")
    jax_mod.numpy = np
    monkeypatch.setitem(sys.modules, "jax", jax_mod)
    monkeypatch.setitem(sys.modules, "jax.numpy", np)

    class FakeInner:
        name = "ArnettModel"
        filters = ["ztfg", "ztfr"]
        Filters = []
        times = np.array([1.0, 5.0, 10.0])
        parameter_names = ["tau_m", "log10_mni", "v_phot"]

        def predict(self, x):
            return self.times, {
                "ztfg": np.array([22.0, 19.0, 19.5]),
                "ztfr": np.array([22.5, 19.2, 19.4]),
            }

    wrapped = fiesta_bridge._TimeShiftedModel(FakeInner())
    wrapped.filters = ["ztfg"]  # simulate EMLikelihood pruning ztfr
    t_pad, mags_pad = wrapped.predict({"redshift": 0.1, "t0": -10.0})
    assert list(mags_pad.keys()) == ["ztfg"]
    assert len(t_pad) == 5
    # Guard points are flat at 99 mag just before t_obs[0] = 1.0 * 1.1 - 10.0 = -8.9
    assert t_pad[2] == pytest.approx(-8.9)
    assert t_pad[0] < t_pad[1] < t_pad[2]
    assert mags_pad["ztfg"][0] == pytest.approx(99.0)
    assert mags_pad["ztfg"][1] == pytest.approx(99.0)
    assert mags_pad["ztfg"][2] == pytest.approx(22.0)
