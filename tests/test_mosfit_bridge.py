"""Pure-logic tests for mosfit_bridge (no mosfit/numpy/astropy needed).

The fit itself and the numpy/astropy parsing paths run only in the mosfit image;
here we cover the plugin-specific pure helpers: ZTF band mapping, upper-limit
selection, and parameter merging.
"""

from services.lightcurves import mosfit_bridge


def test_band_tags_maps_ztf_to_instrument():
    # ZTF filters resolve to the baked Palomar/ZTF curves via instrument "ZTF".
    assert mosfit_bridge._band_tags("ztfg") == ("g", "ZTF", "AB")
    assert mosfit_bridge._band_tags("ztfr") == ("r", "ZTF", "AB")
    assert mosfit_bridge._band_tags("ztfi") == ("i", "ZTF", "AB")


def test_band_tags_fallback_for_non_ztf():
    # Unknown filters fall back to the last character, no instrument.
    assert mosfit_bridge._band_tags("sdssr") == ("r", None, "AB")
    assert mosfit_bridge._band_tags("") == ("r", None, "AB")


def test_params_merges_defaults_with_overrides():
    p = mosfit_bridge._params({"analysis_parameters": {"source": "slsn", "iterations": 42}})
    assert p["source"] == "slsn"
    assert p["iterations"] == 42
    assert p["method"] == mosfit_bridge.DEFAULTS["method"]  # untouched default


def test_is_nuisance_param_drops_error_and_variance_terms():
    # MOSFiT's per-source nuisance terms clutter the corner plot.
    assert mosfit_bridge._is_nuisance_param("default_no_error_bar_error")
    assert mosfit_bridge._is_nuisance_param("default_upper_limit_error")
    assert mosfit_bridge._is_nuisance_param("variance")
    # physical parameters are kept
    for p in ("fnickel", "mejecta", "kappa", "kappagamma", "temperature", "lumdist"):
        assert not mosfit_bridge._is_nuisance_param(p)


def test_select_upper_limits_empty_without_detections():
    nondets = [(100.0, "ztfr", "r", "ZTF", "AB", 20.5)]
    assert mosfit_bridge._select_upper_limits([], nondets) == []


def test_select_upper_limits_keeps_last_pre_and_window_only():
    # detections span mjd 105-115 in band r
    dets = [
        (105.0, "ztfr", "r", "ZTF", "AB", 19.0, 0.1),
        (115.0, "ztfr", "r", "ZTF", "AB", 19.5, 0.1),
    ]
    nondets = [
        (90.0, "ztfr", "r", "ZTF", "AB", 20.0),  # old pre-det -> dropped
        (104.0, "ztfr", "r", "ZTF", "AB", 20.2),  # last pre-det -> kept
        (110.0, "ztfr", "r", "ZTF", "AB", 20.4),  # in window -> kept
        (120.0, "ztfr", "r", "ZTF", "AB", 20.6),  # post-det -> dropped
        (108.0, "ztfg", "g", "ZTF", "AB", 20.8),  # non-detected band -> dropped
    ]
    kept = mosfit_bridge._select_upper_limits(dets, nondets)
    kept_times = sorted(k[0] for k in kept)
    assert kept_times == [104.0, 110.0]
    assert all(k[2] == "r" for k in kept)  # only the detected band survives


def test_subthreshold_forced_photometry_is_not_a_detection(tmp_path):
    """A sub-5-sigma fp point carries a mag but must parse as an upper limit, not
    a detection (SNR >= 5 cut); a high-SNR point stays a detection."""
    import pytest

    pytest.importorskip("astropy")
    csv = tmp_path / "phot.csv"
    csv.write_text(
        "mjd,filter,mag,magerr,flux,fluxerr,limiting_mag\n"
        "100.0,ztfg,19.0,0.05,1000,50,20.5\n"  # SNR 20 -> detection
        "100.0,ztfg,21.0,0.5,100,50,21.5\n"  # SNR 2  -> upper limit
    )
    dets, nondets, _band_map = mosfit_bridge._photometry_rows({"photometry": str(csv)})
    assert len(dets) == 1
    assert len(nondets) == 1


def test_photometry_rows_dedupes_alert_and_fp_keeping_smaller_error(tmp_path):
    import pytest

    pytest.importorskip("astropy")
    csv = tmp_path / "phot.csv"
    csv.write_text(
        "mjd,filter,mag,magerr,flux,fluxerr,limiting_mag\n"
        "100.5000,ztfg,19.1,0.12,830,90,20.5\n"
        "100.5003,ztfg,19.0,0.05,910,45,20.5\n"
    )
    dets, _, _ = mosfit_bridge._photometry_rows({"photometry": str(csv)})
    assert len(dets) == 1
    assert dets[0][5] == pytest.approx(19.0)


def test_band_tags_maps_lsst_and_ps1():
    for b in "ugrizy":
        assert mosfit_bridge._band_tags(f"lsst{b}") == (b, "LSST", "AB")
    assert mosfit_bridge._band_tags("ps1::g") == ("g", "PS1", "AB")
    assert mosfit_bridge._band_tags("ps1__i") == ("i", "PS1", "AB")


def test_photometry_rows_skips_radio_and_separates_ztf_lsst_overlays(tmp_path):
    """Radio/X-ray bands (askap-943MHz) are skipped, and ZTF + LSST bands sharing
    a letter ('g') stay separate in model_lightcurve."""
    import pytest

    pytest.importorskip("astropy")
    csv = tmp_path / "phot.csv"
    csv.write_text(
        "mjd,filter,mag,magerr,flux,fluxerr,limiting_mag\n"
        "100.0,ztfg,19.0,0.05,1000,50,20.5\n"
        "101.0,lsstg,19.1,0.05,910,40,24.0\n"
        "102.0,askap-943MHz,15.0,0.1,1000,50,18.0\n"
    )
    dets, _nondets, band_map = mosfit_bridge._photometry_rows({"photometry": str(csv)})
    assert [d[1] for d in dets] == ["ztfg", "lsstg"]
    assert band_map[("g", "ZTF")] == "ztfg"
    assert band_map[("g", "LSST")] == "lsstg"

    entry = {
        "photometry": [
            {
                "realization": "1",
                "band": "g",
                "instrument": "ZTF",
                "time": "100.0",
                "magnitude": "19.0",
            },
            {
                "realization": "1",
                "band": "g",
                "instrument": "LSST",
                "time": "101.0",
                "magnitude": "19.1",
            },
        ]
    }
    curves = mosfit_bridge._model_lightcurve(entry, band_map)
    assert set(curves) == {"ztfg", "lsstg"}


def test_parameter_paths_tightens_texplosion_min_value(tmp_path, monkeypatch):
    import json
    import sys
    import types

    fake_pkg = tmp_path / "mosfit_pkg"
    model_dir = fake_pkg / "models" / "default"
    model_dir.mkdir(parents=True)
    (model_dir / "parameters.json").write_text(
        json.dumps({"texplosion": {"min_value": -500.0, "max_value": 0.0}})
    )
    mod = types.ModuleType("mosfit")
    mod.__file__ = str(fake_pkg / "__init__.py")
    monkeypatch.setitem(sys.modules, "mosfit", mod)

    outdir = tmp_path / "out"
    outdir.mkdir()
    paths = mosfit_bridge._parameter_paths_for_model("default", outdir, -60.0)
    assert len(paths) == 1 and paths[0].endswith("parameters_override.json")
    patched = json.loads((outdir / "parameters_override.json").read_text())
    assert patched["texplosion"]["min_value"] == -60.0

    # Disabled when min_texplosion is None.
    assert mosfit_bridge._parameter_paths_for_model("default", outdir, None) == ["parameters.json"]


def test_resolve_redshift_handles_bare_and_empty_values():
    import pytest

    pytest.importorskip("astropy")
    assert mosfit_bridge._resolve_redshift({"redshift": None}) is None
    assert mosfit_bridge._resolve_redshift({"redshift": ""}) is None
    assert mosfit_bridge._resolve_redshift({"redshift": "0.1"}) == pytest.approx(0.1)
    assert mosfit_bridge._resolve_redshift({"redshift": "redshift\n--\n"}) is None
