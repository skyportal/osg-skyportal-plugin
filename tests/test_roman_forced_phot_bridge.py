"""Unit tests for roman_forced_phot_bridge's image selection."""

from __future__ import annotations

import urllib.error

import numpy as np
import pytest

import roman_forced_phot_bridge as fp

SQUARE = [(9.9, 19.9), (10.1, 19.9), (10.1, 20.1), (9.9, 20.1)]


def image(mjd, band="F146", exptime=300.0, edge=0.05):
    obs_id = f"r{mjd}_wfi01_{band.lower()}"
    return {"obs_id": obs_id, "band": band, "mjd": mjd, "exptime": exptime, "edge": edge}


def test_dates_and_filters_come_from_the_form():
    p = fp.parse_params(
        {
            "analysis_parameters": {
                "start_date": "2026-11-01",
                "end_date": "2026-11-02 12:00:00",
                "filters": "f146,F158,x",
            }
        }
    )
    assert (p["start"], p["end"]) == (61345.0, 61346.5)
    assert p["bands"] == ["F146", "F158"]
    assert fp.parse_params({})["bands"] == list(fp.BANDS)


def test_an_end_date_includes_that_day():
    day = fp.parse_params({"analysis_parameters": {"end_date": "2026-12-05"}})["end"]
    hour = fp.parse_params({"analysis_parameters": {"end_date": "2026-12-05T06:00:00"}})["end"]
    assert day == 61380.0 and hour == 61379.25


def test_edge_distance_is_signed():
    assert fp.edge_distance(SQUARE, 10.0, 20.0) == pytest.approx(0.094, abs=0.001)
    assert fp.edge_distance(SQUARE, 10.0, 20.099) == pytest.approx(0.001, abs=1e-6)
    assert fp.edge_distance(SQUARE, 10.0, 20.2) == pytest.approx(-0.1, abs=1e-6)


def mjds(images):
    return [i["mjd"] for i in images]


def test_the_newest_visits_are_measured_against_the_earliest():
    times = (100.0, 100.01, 100.02, 110.0, 120.0, 121.0, 130.0, 131.0, 131.001, 131.002, 140.0)
    images = [image(m) for m in (*times, 200.0)]
    chosen, refused = fp.select_images(images, 125.0, 150.0, max_visits=2)
    science, choices = chosen["F146"]
    assert mjds(science) == [131.0, 131.001, 140.0]
    assert [mjds(c) for c in choices] == [[100.0, 100.01], [110.0], [120.0]]
    assert refused == {}


def test_templates_do_not_depend_on_the_dates():
    images = [image(m) for m in (100.0, 110.0, 120.0, 130.0, 140.0)]
    for start, end, measured in ((0.0, 1e6, [110.0, 120.0, 130.0, 140.0]), (135.0, 150.0, [140.0])):
        science, choices = fp.select_images(images, start, end, max_visits=9)[0]["F146"]
        assert mjds(science) == measured
        assert mjds(choices[0]) == [100.0]
        assert max(mjds(choices[-1])) < measured[0]


def test_long_exposures_come_first_then_central_ones():
    visit = [
        image(100.0, exptime=60.0, edge=0.05),
        image(100.1, exptime=300.0, edge=0.01),
        image(100.2, exptime=300.0, edge=0.04),
        image(100.3, exptime=300.0, edge=0.03),
    ]
    assert [i["mjd"] for i in fp.best(visit, 2)] == [100.2, 100.3]


def test_the_second_image_holds_the_source_elsewhere_on_the_detector():
    visit = [image(100.0), image(100.1), image(100.2, edge=0.03)]
    assert [i["mjd"] for i in fp.best(visit, 2)] == [100.0, 100.2]
    assert [i["mjd"] for i in fp.best(visit[:2], 2)] == [100.0, 100.1]


def test_a_band_without_an_earlier_image_is_refused_with_the_reason():
    images = [image(100.0), image(130.0), image(130.0, "F158"), image(90.0, "F129")]
    chosen, refused = fp.select_images(images, 125.0, 150.0, max_visits=5)
    assert list(chosen) == ["F146"]
    assert list(refused) == ["F158"]


def test_a_request_that_cannot_work_is_refused_before_submission(monkeypatch):
    payload = {
        "obj": {"ra": 10.0, "dec": 20.0},
        "analysis_parameters": {"start_date": "2026-11-01"},
    }
    monkeypatch.setattr(fp, "find_images", lambda *a, **k: [])
    assert fp.insufficient_data_reason(payload) == fp.NO_IMAGES
    monkeypatch.setattr(fp, "find_images", lambda *a, **k: [image(61350.0)])
    assert "no image from before" in fp.insufficient_data_reason(payload)
    monkeypatch.setattr(fp, "find_images", lambda *a, **k: [image(61300.0), image(61350.0)])
    assert fp.insufficient_data_reason(payload) is None


def star(x, y, flux=1000.0, size=100):
    yy, xx = np.indices((size, size))
    return flux * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 0.8**2))


def test_centroid_finds_the_source_and_ignores_a_brighter_one_out_of_reach():
    image = star(50.4, 49.7) + star(70.0, 50.0, flux=9000.0)
    x, y = fp.centroid(image, 50.0, 50.0, reach=5.5)
    assert (x, y) == (pytest.approx(50.4, abs=0.01), pytest.approx(49.7, abs=0.01))


CALIBRATION = {"s1_cal.asdf": 1.0, "s2_cal.asdf": 1.0, "t1_cal.asdf": 0.8, "t2_cal.asdf": 0.8}


def row(sci="s1_cal.asdf", templ="t1_cal.asdf", flux=100.0, **kw):
    base = {"sci_name": sci, "templ_name": templ, "flux": flux, "flux_err": 5.0, "mjd": 61350.0}
    stars = {"dzp_star": 0.02, "n_zp_stars": 12, "kernel_sum": 0.8, "star_ratio": 0.8}
    return {**base, **stars, "success": True, "dq_flag": False, **kw}


def test_pairs_of_one_image_are_averaged_and_their_error_is_not_reduced():
    points, left_out = fp.combine(
        [row(), row(templ="t2_cal.asdf", flux=110.0)], "F146", CALIBRATION
    )
    assert left_out == []
    assert len(points) == 1
    assert (points[0]["flux"], points[0]["fluxerr"]) == (105.0, 5.0)
    assert (points[0]["filter"], points[0]["zp"]) == ("f146", 31.4)
    assert points[0]["templates"] == ["t1", "t2"]


def test_a_template_that_matches_few_images_is_not_used_where_it_matches_by_chance():
    images = ["s1_cal.asdf", "s2_cal.asdf", "s3_cal.asdf"]
    calibration = {**CALIBRATION, "s3_cal.asdf": 1.0}
    good = [row(sci=s) for s in images]
    chance = row(sci=images[0], templ="t2_cal.asdf", flux=700.0, star_ratio=float("nan"))
    wrong = [row(sci=s, templ="t2_cal.asdf", flux=700.0, kernel_sum=0.2) for s in images[1:]]
    points, _ = fp.combine([*good, chance, *wrong], "F158", calibration)
    assert [p["flux"] for p in points] == [100.0] * 3
    assert all(p["templates"] == ["t1"] for p in points)


def test_too_few_stars_in_one_image_is_no_matter_once_others_vouch_for_the_template():
    alone = row(star_ratio=float("nan"))
    assert fp.combine([alone], "F158", CALIBRATION)[0] == []
    points, left_out = fp.combine([alone, row(sci="s2_cal.asdf")], "F158", CALIBRATION)
    assert (len(points), left_out) == (2, [])


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        ({"success": False, "flux": float("nan")}, "subtraction failed"),
        ({"dzp_star": -0.8}, "zero point"),
        ({"kernel_sum": 0.4}, "no earlier image matches"),
        ({"star_ratio": 54.5}, "no earlier image matches"),
        ({"dq_flag": True}, "bad pixels"),
        ({"success": False, "flux": float("nan"), "dq_flag": True}, "bad pixels"),
    ],
)
def test_an_unusable_exposure_is_left_out_with_the_reason(bad, why):
    points, left_out = fp.combine([row(**bad), row(sci="s2_cal.asdf")], "F146", CALIBRATION)
    assert [p["obs_id"] for p in points] == ["s2"]
    assert len(left_out) == 1 and left_out[0].startswith("s1:") and why in left_out[0]


def test_an_exposure_without_a_psf_says_so():
    failed = row(success=False, flux=float("nan"))
    points, left_out = fp.combine([failed], "F146", CALIBRATION, {"s1_cal.asdf"})
    assert points == [] and "too few stars" in left_out[0]


@pytest.fixture
def phrosty(monkeypatch):
    calls = []
    monkeypatch.setattr(fp, "download", lambda i, folder: _touch(folder / fp.file_name(i)))
    monkeypatch.setattr(fp, "cut_out", lambda *a: ("area", 1.0))
    monkeypatch.setattr(fp, "flat_area", lambda source, target: target.touch())
    monkeypatch.setattr(fp, "run_phrosty", lambda ra, dec, *a: calls.append((ra, dec)) or [])
    return calls


def _touch(path):
    path.touch()
    return path


def test_the_flux_is_forced_again_where_the_source_is(monkeypatch, tmp_path, phrosty):
    monkeypatch.setattr(fp, "measured_offset", lambda *a: (0.05, -0.04))
    out = fp.measure_band(10.0, 60.0, "F146", [image(1.0)], [[image(0.0)]], tmp_path)
    assert len(phrosty) == 2
    assert phrosty[1][0] == pytest.approx(10.0 + 0.1 / 3600)
    assert phrosty[1][1] == pytest.approx(60.0 - 0.04 / 3600)
    assert out["offset_arcsec"] == 0.064


@pytest.mark.parametrize("offset", [None, (0.01, 0.0)])
def test_one_pass_when_there_is_nothing_to_correct(monkeypatch, tmp_path, phrosty, offset):
    monkeypatch.setattr(fp, "measured_offset", lambda *a: offset)
    fp.measure_band(10.0, 60.0, "F146", [image(1.0)], [[image(0.0)]], tmp_path)
    assert phrosty == [(10.0, 60.0)]


@pytest.mark.parametrize("fails", ["does not match", "cannot be read"])
def test_the_next_visit_is_used_when_the_earliest_is_no_good(monkeypatch, tmp_path, phrosty, fails):
    early, later = image(0.0), image(5.0)

    def run(ra, dec, band, science, templates, *a):
        if fails == "cannot be read" and templates == [early]:
            raise RuntimeError("phrosty failed")
        scale = 2.0 if templates == [early] else 1.0
        names = {"sci_name": fp.file_name(science[0]), "templ_name": fp.file_name(templates[0])}
        return [row(**names, kernel_sum=scale, star_ratio=scale)]

    monkeypatch.setattr(fp, "run_phrosty", run)
    monkeypatch.setattr(fp, "measured_offset", lambda *a: None)
    out = fp.measure_band(10.0, 60.0, "F146", [image(9.0)], [[early], [later]], tmp_path)
    assert out["photometry"][0]["templates"] == [later["obs_id"]]
    assert out["templates_from"] == "1858-11-22"


def test_one_failed_band_leaves_the_others(monkeypatch, tmp_path):
    images = [image(m, b) for m in (61300.0, 61350.0) for b in ("F146", "F158")]
    monkeypatch.setattr(fp, "find_images", lambda *a, **k: images)

    def measure(ra, dec, band, *a):
        if band == "F158":
            raise RuntimeError("no stars")
        return {
            "photometry": [{"mjd": 61350.0, "filter": "f146"}],
            "left_out": [],
            "templates_from": "2026-09-17",
            "position": {"ra": ra, "dec": dec, "measured": False},
        }

    monkeypatch.setattr(fp, "measure_band", measure)
    payload = {
        "obj": {"ra": 10.0, "dec": 20.0},
        "analysis_parameters": {"start_date": "2026-11-01"},
    }
    out = fp.run_from_skyportal_inputs(payload, work_dir=tmp_path)
    assert out["status"] == "success"
    assert out["message"] == (
        "1 Roman flux(es) measured against images from 2026-09-17 (F146); no result in F158"
    )
    assert out["results"]["failed"] == {"F158": "no stars"}


def test_a_measured_position_is_used_for_the_next_filter(monkeypatch, tmp_path):
    images = [image(m, b) for m in (61300.0, 61350.0) for b in ("F129", "F146", "F158")]
    monkeypatch.setattr(fp, "find_images", lambda *a, **k: images)
    asked = []

    def measure(ra, dec, band, *a):
        asked.append((band, ra))
        return {
            "photometry": [{"mjd": 61350.0, "filter": band.lower()}],
            "left_out": [],
            "templates_from": "2026-09-17",
            "position": {"ra": ra + 1e-5, "dec": dec, "measured": band == "F129"},
        }

    monkeypatch.setattr(fp, "measure_band", measure)
    payload = {
        "obj": {"ra": 10.0, "dec": 20.0},
        "analysis_parameters": {"start_date": "2026-11-01"},
    }
    fp.run_from_skyportal_inputs(payload, work_dir=tmp_path)
    assert asked == [("F129", 10.0), ("F146", 10.00001), ("F158", 10.00001)]


def test_an_exposure_with_no_matched_stars_is_kept_and_marked():
    points, left_out = fp.combine([row(dzp_star=0.0, n_zp_stars=0)], "F146", CALIBRATION)
    assert left_out == [] and points[0]["zp_stars"] == 0


def test_galaxies_are_not_used_for_the_psf():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(2)
    image = rng.normal(0, 0.01, (400, 400))
    yy, xx = np.indices(image.shape)
    grid = [(x, y) for x in range(30, 380, 30) for y in range(30, 380, 30)]
    xs, ys = (np.array(v) + rng.uniform(-0.5, 0.5, len(grid)) for v in zip(*grid))
    is_star = rng.random(len(grid)) < 0.35
    sigma = np.where(is_star, 0.9, rng.uniform(1.3, 4.0, len(grid)))
    for x, y, width in zip(xs, ys, sigma):
        image += 50 / width**2 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 2 / width**2)
    used = fp.on_star_line(image, xs, ys)
    assert not (used & ~is_star).any()
    assert used.sum() > 0.8 * is_star.sum()


def test_a_long_request_is_split_and_every_image_measured_once(monkeypatch, tmp_path):
    batches = []

    def run(ra, dec, band, science, templates, work, area, products):
        batches.append(science)
        return [row(sci=i) for i in science]

    monkeypatch.setattr(fp, "run_phrosty", run)
    images = [f"s{n}" for n in range(30)]
    rows = fp.run_batches(10.0, 60.0, "F146", images, ["t1"], tmp_path, tmp_path / "area")
    assert [len(b) for b in batches] == [10, 10, 10]
    assert sorted(r["sci_name"] for r in rows) == sorted(images)


def test_a_failed_download_names_the_image_and_the_error(monkeypatch, tmp_path):
    def download(image, folder):
        raise urllib.error.HTTPError("https://example.org", 404, "Not Found", {}, None)

    monkeypatch.setattr(fp, "download", download)
    science = [image(1.0)]
    with pytest.raises(RuntimeError, match=f"{fp.file_name(science[0])}.*404"):
        fp.measure_band(10.0, 60.0, "F146", science, [[image(0.0)]], tmp_path)
