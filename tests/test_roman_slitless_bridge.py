"""Unit tests for roman_slitless_bridge and roman_slitless_wrapper (fake roman_slitless module)."""

from __future__ import annotations

import io
import json
import sys
import types
from dataclasses import dataclass, field

import numpy as np
import pytest
from astropy.io.votable import from_table, writeto
from astropy.table import Table

import main
from services.imaging import roman_slitless_bridge as rb
from services.imaging import roman_slitless_wrapper as rw

# A 0.2 x 0.2 deg detector footprint centred on (10.0, 20.0).
SQUARE = "POLYGON ICRS 9.894 19.9 10.106 19.9 10.106 20.1 9.894 20.1"
WPY = {"obj": {"id": "2026wpy", "ra": 243.8978, "dec": 57.7320}}


def _votable(rows) -> bytes:
    rows = [(name, name.rpartition("_")[2].upper(), region) for name, region in rows]
    table = Table(rows=rows, names=("obs_id", "filters", "s_region"), dtype=(str, str, str))
    buf = io.BytesIO()
    writeto(from_table(table), buf)
    return buf.getvalue()


class _Response:
    def __init__(self, content=b"", status=200):
        self.content, self.status_code = content, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def tap(monkeypatch):
    """Serve the given s_region rows from a fake MAST TAP and record the queries."""
    import requests

    state = {"rows": [], "queries": [], "error": None}

    def post(url, data=None, timeout=None):
        state["queries"].append({"url": url, "timeout": timeout, **data})
        if state["error"]:
            raise state["error"]
        return _Response(_votable(state["rows"] or [("none", SQUARE)]))

    monkeypatch.setattr(requests, "post", post)
    return state


def test_position_comes_from_obj_then_parameters():
    assert rb.source_position({"obj": {"ra": 370.5, "dec": -3}}) == (10.5, -3.0)
    assert rb.source_position({"analysis_parameters": {"ra": "1.5", "dec": "2"}}) == (1.5, 2.0)
    assert rb.source_position({"obj": {"ra": 1.0, "dec": 95}}) == (None, None)
    assert rb.source_position({}) == (None, None)


def test_parameters_default_to_both_elements_and_the_best_host_images():
    p = rb.parse_params({})
    assert p["elements"] == ["PRISM", "GRISM"]
    assert p["host"] == "auto"
    for asked, used in (("Legacy", "legacy"), ("roman", "roman"), ("sdss", "auto")):
        assert rb.parse_params({"analysis_parameters": {"host_model": asked}})["host"] == used
    assert (p["bin_nm"], p["max_frames"], p["trace_shift"]) == (25.0, 24, None)


def test_parameters_are_parsed_from_form_strings():
    p = rb.parse_params(
        {
            "analysis_parameters": {
                "elements": "prism",
                "obs_ids": "a_prism, b_prism;",
                "host_model": "none",
                "bin_nm": "10",
                "max_frames": "0",
                "trace_shift": "1.5",
            }
        }
    )
    assert p["elements"] == ["PRISM"]
    assert p["obs_ids"] == ["a_prism", "b_prism"]
    assert p["host"] is None
    assert (p["bin_nm"], p["max_frames"], p["trace_shift"]) == (10.0, 1, 1.5)
    assert rb.parse_params({"analysis_parameters": {"elements": "PRISM,GRISM"}})["elements"] == [
        "PRISM",
        "GRISM",
    ]
    assert rb.parse_params({"analysis_parameters": {"elements": "F158"}})["elements"] == []


def test_inside_polygon_handles_the_ra_wrap():
    square = rb._vertices(SQUARE)
    assert rb._inside(square, 10.0, 20.0)
    assert not rb._inside(square, 10.2, 20.0)
    wrapped = rb._vertices("POLYGON ICRS 359.9 0.1 0.1 0.1 0.1 -0.1 359.9 -0.1")
    assert rb._inside(wrapped, 0.0, 0.0)
    assert rb._inside(wrapped, 359.95, 0.05)
    assert not rb._inside(wrapped, 0.2, 0.0)


def test_coverage_keeps_only_footprints_containing_the_source(tap):
    away = SQUARE.replace("9.894", "10.05")
    tap["rows"] = [("in_prism", SQUARE), ("out_prism", away), ("in_f129", SQUARE)]
    assert rb.covering_exposures(10.0, 20.0, ["PRISM"], timeout=3) == ["in_prism"]
    q = tap["queries"][0]
    assert q["timeout"] == 3
    assert "calib_level = 2" in q["QUERY"]


def test_request_without_coverage_is_refused(tap):
    tap["rows"] = [("far", SQUARE)]
    reason = rb.insufficient_data_reason({"obj": {"ra": 50.0, "dec": 20.0}})
    assert reason == rb.NO_COVERAGE


def test_request_with_coverage_passes(tap):
    tap["rows"] = [("here_prism", SQUARE)]
    assert rb.insufficient_data_reason({"obj": {"ra": 10.0, "dec": 20.0}}) is None


def test_unreachable_mast_leaves_the_check_to_the_job(tap):
    tap["error"] = TimeoutError("slow")
    assert rb.insufficient_data_reason({"obj": {"ra": 10.0, "dec": 20.0}}) is None


def test_named_exposures_and_bad_requests_skip_the_query(tap):
    named = {"obj": {"ra": 10.0, "dec": 20.0}, "analysis_parameters": {"obs_ids": "x"}}
    assert rb.insufficient_data_reason(named) is None
    assert rb.insufficient_data_reason({}) == "No source position in the request"
    bad = {"obj": {"ra": 10.0, "dec": 20.0}, "analysis_parameters": {"elements": "F158"}}
    assert "PRISM" in rb.insufficient_data_reason(bad)
    assert tap["queries"] == []


def test_selection_keeps_the_newest_exposures_per_element():
    rows = [{"obs_id": f"p{i}", "filters": "PRISM", "t_min": 100 - i} for i in range(4)]
    rows += [{"obs_id": "g0", "filters": "GRISM", "t_min": 5.0}]
    keep, skipped = rb.select_exposures(rows, [], max_frames=2)
    assert sorted(keep) == ["g0", "p0", "p1"]
    assert sorted(skipped) == ["p2", "p3"]
    assert rb.select_exposures(rows, ["p3", "nope"], 2) == (["p3"], [])


@dataclass
class _Frame:
    meta: dict


def test_epochs_split_by_element_and_visit_gap():
    frames = [
        _Frame({"element": "PRISM", "mjd_mid": m, "obs_id": f"p{m}"})
        for m in (61300.0, 61300.01, 61305.0)
    ] + [_Frame({"element": "GRISM", "mjd_mid": 61300.02, "obs_id": "g"})]
    groups = rb.group_epochs(frames, gap_days=1.0)
    assert [(el, [f.meta["obs_id"] for f in fr]) for el, fr in groups] == [
        ("GRISM", ["g"]),
        ("PRISM", ["p61300.0", "p61300.01"]),
        ("PRISM", ["p61305.0"]),
    ]


def test_annotations_report_the_latest_visit_per_element():
    spectra = [
        {"summary": {"element": "PRISM", "mjd": 1.0, "nframes": 2, "synth_J_AB": 21.5,
                     "synth_H_AB": None, "median_snr_per_bin": 5.0}},
        {"summary": {"element": "PRISM", "mjd": 6.0, "nframes": 3, "synth_J_AB": 21.0,
                     "synth_H_AB": 21.4, "median_snr_per_bin": 9.0}},
    ]  # fmt: skip
    ann = rb._annotations(spectra, {"x": "cutout: boom"})
    assert ann == {
        "roman_prism_mjd": 6.0,
        "roman_prism_nframes": 3,
        "roman_prism_J_AB": 21.0,
        "roman_prism_H_AB": 21.4,
        "roman_prism_snr_per_bin": 9.0,
        "roman_prism_epochs": 2,
        "roman_slitless_failed_exposures": 1,
    }


@dataclass
class _Result:
    ra: float
    dec: float
    frames: list = field(default_factory=list)
    combined: dict = field(default_factory=dict)
    failed: dict = field(default_factory=dict)


@pytest.fixture
def fake_roman_slitless(monkeypatch, tmp_path):
    """Install a minimal roman_slitless package; returns the call log."""
    calls: dict = {"exposures": [], "frames": [], "failed": {}}

    def find_exposures(ra, dec, elements, calib_level):
        calls["find"] = (ra, dec, elements, calib_level)
        return list(calls["exposures"])

    def reduce_target(ra, dec, **kw):
        calls["reduce"] = kw
        return _Result(ra, dec, frames=calls["frames"], failed=calls["failed"])

    def quicklook(result, path, title=None, bin_nm=25.0):
        calls.setdefault("plots", []).append(title)
        open(path, "wb").write(b"\x89PNG")

    modules = {
        "roman_slitless": types.ModuleType("roman_slitless"),
        "roman_slitless.mast": types.SimpleNamespace(find_exposures=find_exposures),
        "roman_slitless.host": types.SimpleNamespace(roman_images=None),
        "roman_slitless.pipeline": types.SimpleNamespace(
            reduce_target=reduce_target,
            TargetResult=_Result,
            detection=lambda frames: frames[0].meta.get("detection", 20.0),
            MIN_DETECTION=5.0,
        ),
        "roman_slitless.plot": types.SimpleNamespace(quicklook=quicklook),
        "roman_slitless.skyportal": types.SimpleNamespace(
            analysis_results=lambda r: {"results": {"ra": r.ra, "failed": r.failed}},
            jsonable=lambda x: x,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    def epoch_spectrum(element, frames, bin_nm, obj_id):
        mjd = float(np.mean([f.meta["mjd_mid"] for f in frames]))
        summary = {"element": element, "mjd": mjd, "nframes": len(frames),
                   "synth_J_AB": 21.0, "synth_H_AB": 21.4, "median_snr_per_bin": 8.0}  # fmt: skip
        return {"wavelengths": [9000.0], "fluxes": [1e-17], "summary": summary}, None

    monkeypatch.setattr(rb, "epoch_spectrum", epoch_spectrum)
    monkeypatch.chdir(tmp_path)
    return calls


def test_run_without_exposures_fails_with_the_coverage_message(fake_roman_slitless):
    out = rb.run_from_skyportal_inputs(WPY, resource_id="2026wpy")
    assert out == {"status": "failure", "message": rb.NO_COVERAGE}


def test_run_with_no_extracted_frame_reports_why(fake_roman_slitless):
    fake_roman_slitless["exposures"] = [{"obs_id": "a_prism", "filters": "PRISM", "t_min": 1}]
    fake_roman_slitless["failed"] = {"a_prism": "cutout: 403"}
    out = rb.run_from_skyportal_inputs(WPY, resource_id="2026wpy")
    assert out["status"] == "failure"
    assert "a_prism: cutout: 403" in out["message"]


def test_run_returns_one_spectrum_and_plot_per_visit(fake_roman_slitless):
    fake_roman_slitless["exposures"] = [
        {"obs_id": f"p{i}_prism", "filters": "PRISM", "t_min": i} for i in range(3)
    ]
    fake_roman_slitless["frames"] = [
        _Frame({"element": "PRISM", "mjd_mid": m, "obs_id": f"p{i}_prism"})
        for i, m in enumerate((61300.0, 61300.01, 61310.0))
    ]
    payload = {**WPY, "analysis_parameters": {"elements": "PRISM", "host_model": "none"}}
    out = rb.run_from_skyportal_inputs(payload, resource_id="2026wpy")
    assert out["status"] == "success", out
    assert fake_roman_slitless["find"][2] == ("PRISM",)
    reduce_kw = fake_roman_slitless["reduce"]
    assert reduce_kw["host"] is None
    assert sorted(reduce_kw["obs_ids"]) == ["p0_prism", "p1_prism", "p2_prism"]
    spectra = out["results"]["spectra"]
    assert [s["summary"]["nframes"] for s in spectra] == [2, 1]
    assert len(out["plot_files"]) == 2
    assert "MJD 61310.00" in fake_roman_slitless["plots"][1]
    assert out["annotations"]["roman_prism_epochs"] == 2
    assert "3 of 3" in out["message"]


def test_an_undetected_visit_is_not_offered_for_posting(fake_roman_slitless):
    """Its exposures are reported as refused, and the plots still pair with the posted spectra."""
    fake_roman_slitless["exposures"] = [
        {"obs_id": f"p{i}_prism", "filters": "PRISM", "t_min": i} for i in range(3)
    ]
    fake_roman_slitless["frames"] = [
        _Frame({"element": "PRISM", "mjd_mid": m, "obs_id": f"p{i}_prism", "detection": d})
        for i, (m, d) in enumerate(((61300.0, -1.4), (61300.01, -1.4), (61310.0, 24.0)))
    ]
    out = rb.run_from_skyportal_inputs(WPY, resource_id="2026wpy")
    assert fake_roman_slitless["reduce"]["host"] == "auto"
    results = out["results"]
    assert [s["summary"]["detection"] for s in results["spectra"]] == [24.0]
    assert [s["summary"]["detection"] for s in results["undetected"]] == [-1.4]
    assert results["failed"] == dict.fromkeys(
        ("p0_prism", "p1_prism"), "extract: target not detected (-1.4)"
    )
    assert len(out["plot_files"]) == 1 and "MJD 61310.00" in fake_roman_slitless["plots"][0]
    assert "1 visit(s) without a detection" in out["message"] and "failed" not in out["message"]


def test_nothing_detected_still_gives_the_plot(fake_roman_slitless):
    fake_roman_slitless["exposures"] = [{"obs_id": "a_prism", "filters": "PRISM", "t_min": 1}]
    fake_roman_slitless["frames"] = [
        _Frame({"element": "PRISM", "mjd_mid": 1.0, "obs_id": "a_prism", "detection": 2.0})
    ]
    out = rb.run_from_skyportal_inputs(WPY, resource_id="2026wpy")
    assert out["status"] == "success" and out["results"]["spectra"] == []
    assert len(out["plot_files"]) == 1


def test_an_older_image_uses_legacy_and_posts_everything(fake_roman_slitless, monkeypatch):
    monkeypatch.setitem(sys.modules, "roman_slitless.host", types.SimpleNamespace())
    monkeypatch.delattr(sys.modules["roman_slitless.pipeline"], "detection")
    fake_roman_slitless["exposures"] = [{"obs_id": "a_prism", "filters": "PRISM", "t_min": 1}]
    fake_roman_slitless["frames"] = [
        _Frame({"element": "PRISM", "mjd_mid": 1.0, "obs_id": "a_prism", "detection": 2.0})
    ]
    out = rb.run_from_skyportal_inputs(WPY, resource_id="2026wpy")
    assert fake_roman_slitless["reduce"]["host"] == "legacy"
    assert len(out["results"]["spectra"]) == 1


def test_wrapper_bundles_plots_results_and_annotations(tmp_path):
    png = tmp_path / "p.png"
    png.write_bytes(b"\x89PNG")
    bundle = rw.bundle_for_skyportal(
        {
            "status": "success",
            "message": "ok",
            "results": {"spectra": []},
            "plot_files": [str(png), str(tmp_path / "missing.png")],
            "annotations": {"roman_prism_J_AB": 21.0},
        }
    )
    assert bundle["status"] == "success"
    assert bundle["analysis"]["results"] == {"format": "json", "data": {"spectra": []}}
    assert len(bundle["analysis"]["plots"]) == 1
    assert bundle["analysis"]["annotations"] == {"roman_prism_J_AB": 21.0}
    fail = rw.bundle_for_skyportal({"status": "failure", "message": "no data"})
    assert fail == {"status": "failure", "message": "no data", "analysis": {}}


def test_wrapper_points_caches_at_the_sandbox(tmp_path, monkeypatch):
    for name in (
        "ROMAN_SLITLESS_CACHE",
        "MPLCONFIGDIR",
        "CRDS_PATH",
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OSG_NUM_CPUS", "2")
    monkeypatch.setenv("XDG_CACHE_HOME", "/keep/me")
    monkeypatch.setattr(rw, "IMAGE_CRDS_PATH", str(tmp_path / "absent"))
    rw.runtime_env(tmp_path)
    import os

    assert os.environ["ROMAN_SLITLESS_CACHE"] == str(tmp_path / "roman_slitless_cache")
    assert os.environ["XDG_CACHE_HOME"] == "/keep/me"
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["RAYON_NUM_THREADS"] == "2"
    assert "CRDS_PATH" not in os.environ
    monkeypatch.setattr(rw, "IMAGE_CRDS_PATH", str(tmp_path))
    rw.runtime_env(tmp_path)
    assert os.environ["CRDS_PATH"] == str(tmp_path)


def test_wrapper_turns_an_exception_into_a_failure_bundle(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "inputs.json").write_text(json.dumps(WPY))

    def boom(inputs):
        raise RuntimeError("MAST unreachable")

    monkeypatch.setattr(rw, "run", boom)
    assert rw.main() == 1
    bundle = json.loads(capsys.readouterr().out)
    assert bundle["status"] == "failure" and bundle["message"] == "MAST unreachable"


def test_main_refuses_an_uncovered_source_before_submitting(monkeypatch):
    monkeypatch.setattr(rb, "covering_exposures", lambda *a, **k: [])
    item = {"inputs": {**WPY, "analysis_parameters": {"wrapper": "roman_slitless"}}}
    assert main._insufficient_data_reason(item) == rb.NO_COVERAGE
    monkeypatch.setattr(rb, "covering_exposures", lambda *a, **k: ["x_prism"])
    assert main._insufficient_data_reason(item) is None


def test_submit_ships_the_bridge_with_the_image_and_memory(
    plugin_cfg, last_submit_desc, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    plugin_cfg["staging_dir"] = str(tmp_path / "stg")
    main.submit_job(
        plugin_cfg,
        analysis_name="roman_slitless_osg",
        resource_id="2026wpy",
        callback_url=None,
        callback_method="POST",
        inputs={**WPY, "analysis_parameters": {"wrapper": "roman_slitless"}},
    )
    image = main.WRAPPER_DEFAULT_IMAGE["roman_slitless"]
    assert last_submit_desc["+SingularityImage"] == f'"{image}"'
    assert "skyportal/roman-slitless" in image
    files = last_submit_desc["transfer_input_files"]
    assert "roman_slitless_wrapper.py" in files and "roman_slitless_bridge.py" in files
    assert last_submit_desc["arguments"] == "python3 roman_slitless_wrapper.py"
    assert str(last_submit_desc["request_memory"]).startswith("4096")


def test_median_magnitude_ignores_uncovered_bands():
    assert rb._median_mag([21.0, float("nan"), 21.2, None]) == 21.1
    assert rb._median_mag([21.0, 22.0, 21.5]) == 21.5
    assert rb._median_mag([float("nan")]) is None
