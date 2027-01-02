"""Unit tests for ztf_forced_phot_bridge: the IRSA login, the image selection and the downloads."""

from __future__ import annotations

import gzip
import json
import sys

import pytest

from services.imaging import ztf_forced_phot_bridge as fp

PLACE = (504, 16, 1)


def image(mjd, code="zr", place=PLACE, seeing=2.0, depth=20.5, edge=0.2):
    return {
        "obs_id": f"{mjd}_{code}_{place[0]}",
        "file": f"sci/{mjd}_{code}_sciimg.fits",
        "center": (10.0, 20.0),
        "filter": code,
        "place": place,
        "mjd": mjd,
        "seeing": seeing,
        "depth": depth,
        "edge": edge,
        "program": 1,
        "released": True,
    }


def mjds(images):
    return [i["mjd"] for i in images]


def test_filters_are_read_with_and_without_the_telescopes_name():
    def filters(asked):
        return fp.parse_params({"analysis_parameters": {"filters": asked}})["filters"]

    assert filters("r, ztfg") == ["zg", "zr"]
    assert filters("") == ["zg", "zr", "zi"]
    assert filters("f146") == []


def test_the_request_login_is_removed_and_goes_before_the_configured_one():
    configured = {"username": "plugin", "password": "p1"}
    login = {"irsa_username": "someone", "irsa_password": "p2"}
    for inputs in ({"obj": {}, **login}, {"obj": {}, "analysis_parameters": dict(login)}):
        assert fp.take_login(inputs, configured) == ("someone", "p2")
        assert "someone" not in json.dumps(inputs) and "p2" not in json.dumps(inputs)
    assert fp.take_login({}, configured) == ("plugin", "p1")
    assert fp.take_login({}, {"username": None, "password": None}) is None


def test_half_a_login_is_not_completed_from_the_config():
    login = fp.take_login({"irsa_username": "someone"}, {"username": "plugin", "password": "p1"})
    with pytest.raises(fp.LoginError, match="both"):
        fp.log_in(*login)


def test_a_login_gives_the_session_cookies(irsa):
    assert fp.log_in(irsa.username, irsa.password) == {fp.SESSION_COOKIE: irsa.session}
    assert irsa.password not in "".join(irsa.paths)


def test_a_refused_login_is_told_without_repeating_it(irsa):
    with pytest.raises(fp.LoginError) as e:
        fp.log_in(irsa.username, "wrong-made-up")
    assert "refused" in str(e.value)
    assert "wrong-made-up" not in str(e.value) and irsa.username not in str(e.value)


def test_an_unreachable_irsa_is_told_apart_from_a_refused_login(monkeypatch):
    monkeypatch.setattr(fp, "IRSA", "http://127.0.0.1:1")
    with pytest.raises(fp.LoginError, match="did not answer"):
        fp.log_in("made-up-name", "made-up-password")


def test_images_near_an_edge_or_in_other_filters_are_left_out(irsa):
    irsa.exposures = [
        irsa.exposure(61300.0),
        irsa.exposure(61290.0, half=0.3),
        irsa.exposure(61301.0, half=0.003),
        irsa.exposure(61302.0, code="zi"),
    ]
    found = fp.find_images(10.0, 20.0, ["zg", "zr"])
    assert mjds(found) == pytest.approx([61290.0, 61300.0], abs=1e-3)
    day = irsa.exposures[0]["filefracday"]
    name = f"ztf_{day}_000504_zr_c16_o_q1"
    assert found[1]["obs_id"] == name
    assert found[1]["file"] == f"sci/{day[:4]}/{day[4:8]}/{day[8:]}/{name}_sciimg.fits"
    assert found[1]["released"] and found[1]["program"] == 1


def test_a_search_is_asked_again_when_irsa_is_busy(irsa):
    irsa.exposures = [irsa.exposure(61300.0)]
    irsa.busy = 2
    assert len(fp.find_images(10.0, 20.0, ["zr"])) == 1
    irsa.busy = 1
    with pytest.raises(OSError, match="503"):
        fp.find_images(10.0, 20.0, ["zr"], tries=1)


def test_the_stack_is_subtracted_first_unless_it_may_hold_the_source():
    old = [image(58000.0 + k, seeing=1.8 + k / 10, depth=20 + k / 10) for k in range(12)]
    stack = {"obs_id": "stack", "mjd": 58020.0}
    images = [*old, image(61280.0, depth=22.0), image(61300.0)]
    sets = fp.template_sets(images, stack, first=61300.0)
    assert sets[0] == ([stack], [])
    # the deepest of the sharper half; not the one from the days before
    assert mjds(sets[1][0]) == [58005.0, 58004.0, 58003.0, 58002.0, 58001.0]
    assert len(fp.template_sets(images, {**stack, "mjd": 61290.0}, first=61300.0)) == 1


def test_each_field_and_quadrant_has_its_own_templates_the_best_covered_first():
    other = (1550, 8, 1)
    images = [image(58000.0, place=place) for place in (PLACE, other)]
    images += [image(61300.0 + k, place=PLACE) for k in range(3)]
    # more images, but with less than half of each cutout
    images += [image(61300.5 + k, place=other, edge=0.02) for k in range(5)]
    chosen, refused = fp.select_images(images, {}, 61250.0, 61400.0, 7)
    assert refused == {}
    measured = [[first[0] for first, _ in science] for science, _ in chosen["ztfr"]]
    assert [mjds(science) for science in measured] == [
        [61301.0, 61302.0],
        [61300.5, 61301.5, 61302.5, 61303.5, 61304.5],
    ]
    for science, (_, templates) in zip(measured, chosen["ztfr"]):
        assert {i["place"] for i in templates[0][0]} == {science[0]["place"]}


def test_the_points_of_all_fields_are_put_together(irsa, forced_phot, tmp_path):
    other = {"field": "1550"}
    irsa.exposures = [irsa.exposure(58350.0), irsa.exposure(61300.0)]
    irsa.exposures += [irsa.exposure(58360.0) | other, irsa.exposure(61301.0) | other]
    out = run(tmp_path)
    assert sorted(p["obs_id"].split("_")[2] for p in out["results"]["photometry"]) == [
        "000504",
        "001550",
    ]
    assert out["message"] == "2 ZTF flux(es) measured against images from 2018-08-20 to 2018-08-30"


def test_exposures_beyond_the_most_allowed_are_told():
    images = [image(mjd) for mjd in (58000.0, 61300.0, 61301.0, 61302.0)]
    for most, note in ((2, "; only the newest 2 of 3 exposures in ztfr"), (3, "")):
        chosen, _ = fp.select_images(images, {}, 61299.0, 61400.0, most)
        assert fp.dropped(chosen, images, 61299.0, 61400.0) == note


def test_stacks_get_a_baseline_from_before_the_source_without_the_templates():
    images = [image(58000.0 + k, depth=20 + k / 100) for k in range(80)]
    images += [image(61280.0), image(61300.0), image(61301.0)]
    chosen, _ = fp.select_images(images, {}, 61299.0, 61400.0, 9)
    templates = mjds(chosen["ztfr"][0][1][0][0])
    added = fp.add_baseline(chosen, images)
    science = [first[0]["mjd"] for first, _ in chosen["ztfr"][0][0]]
    assert science[-2:] == [61300.0, 61301.0]
    assert len(added) == len(science) - 2 == fp.BASELINE
    # not the exposure from the days before, which may hold the source
    assert max(science[:-2]) < 58080 and not set(templates) & set(science)


def test_a_stacked_request_leaves_room_for_the_baseline():
    def most(**params):
        return fp.parse_params({"analysis_parameters": params})["max_images"]

    assert most(max_images=300) == fp.MOST_IMAGES
    assert most(max_images=300, stack_days=7) == fp.MOST_IMAGES - fp.BASELINE


def point(mjd, flux, error=10.0, program=1, released=True):
    return {
        "mjd": mjd,
        "filter": "ztfr",
        "flux": flux,
        "fluxerr": error,
        "obs_id": f"{mjd}",
        "templates": ["ref"],
        "programid": program,
        "released": released,
    }


def test_a_stack_is_the_mean_of_its_window_less_that_of_the_baseline():
    baseline = [point(58000.0 + k, 50 + 10 * (-1) ** k) for k in range(20)]
    points = [point(61300.0 + k, 150.0) for k in (0, 1, 6, 7)]
    points[2].update(programid=2, released=False)
    (first, second), level = fp.stack(points, baseline, 7)
    assert (first["exposures"], second["exposures"]) == (3, 1)
    assert first["mjd"] == pytest.approx(61302.333, abs=1e-3)
    assert (first["first_mjd"], first["last_mjd"]) == (61300.0, 61306.0)
    assert first["flux"] == pytest.approx(100.0)
    assert level["flux"] == pytest.approx(50.0)
    assert first["fluxerr"] == pytest.approx(
        level["error_scale"] * (100 / 3 + 100 / 20) ** 0.5, 1e-3
    )
    assert (first["programid"], first["released"]) == (2, False)
    assert (second["programid"], second["released"]) == (1, True)


def test_the_scatter_of_the_baseline_widens_errors_that_are_too_small():
    baseline = [point(58000.0 + k, 30 * (-1) ** k) for k in range(20)]
    _, level = fp.stack([point(61300.0, 0.0)], baseline, 7)
    assert level["error_scale"] == pytest.approx(3 * (20 / 19) ** 0.5, abs=1e-3)


def test_a_stack_leaves_out_an_outlier_but_not_a_source_that_changes():
    steady = [point(61300.0 + k, 100.0) for k in range(5)] + [point(61305.0, 900.0)]
    assert fp.average(steady)[0] == pytest.approx(100.0)
    rising = [point(61300.0 + k, 1000.0 + 100 * k) for k in range(5)]
    assert len(fp.average(rising)[2]) == 5


def test_each_field_is_stacked_with_its_own_baseline():
    points = []
    for field, zero in (("000504", 50.0), ("001550", -80.0)):
        held = [point(58000.0 + k, zero + (-1) ** k) for k in range(20)]
        held += [point(61300.0, zero + 100.0)]
        points += [p | {"obs_id": f"ztf_{p['mjd']}_{field}_zr_c16_o_q1"} for p in held]
    bands = {"ztfr": {"photometry": points}}
    fp.stack_bands(bands, {p["obs_id"] for p in points if p["mjd"] < 60000}, 7)
    assert [p["flux"] for p in bands["ztfr"]["photometry"]] == pytest.approx([100.0, 100.0])
    assert [level["flux"] for level in bands["ztfr"]["baseline"]] == pytest.approx([50.0, -80.0])


def test_too_few_earlier_images_are_told_and_not_subtracted():
    points = [point(61300.0, 100.0), point(58000.0, 40.0)]
    bands = {"ztfr": {"photometry": points}}
    note = fp.stack_bands(bands, {"58000.0"}, 7)
    assert "too few earlier images to check the zero level in ztfr" in note
    assert "from 1 exposure(s)" in note
    (stacked,) = bands["ztfr"]["photometry"]
    assert (stacked["flux"], stacked["baseline_exposures"]) == (100.0, 0)


def test_a_filter_without_an_earlier_image_is_refused_with_the_reason():
    images = [image(61300.0), image(58000.0, "zg"), image(61300.0, "zg")]
    chosen, refused = fp.select_images(images, {}, 61250.0, 61400.0, 9)
    assert list(chosen) == ["ztfg"]
    assert "no image from before" in refused["ztfr"]


def test_requests_that_cannot_work_are_refused_before_submission(monkeypatch):
    def reason(images, **params):
        monkeypatch.setattr(fp, "find_images", lambda *a, **k: images)
        payload = {"obj": {"ra": 10.0, "dec": 20.0}, "analysis_parameters": params}
        return fp.insufficient_data_reason(payload)

    assert reason([], start_date="2026-09-01") == fp.NO_IMAGES
    assert reason([image(58000.0)], start_date="2026-09-01") == fp.NO_IMAGES
    assert "among g, r, i" in reason([], filters="f146")
    assert "before end_date" in reason([], start_date="2026-09-02", end_date="2026-09-01")
    assert reason([image(61300.0)], start_date="2026-09-01") is None


def test_a_cutout_is_downloaded_with_its_mask(irsa, tmp_path):
    irsa.busy = 1
    path = fp.download(image(61300.0), tmp_path)
    assert path == tmp_path / "61300.0_zr_sciimg.fits"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "61300.0_zr_mskimg.fits",
        "61300.0_zr_sciimg.fits",
    ]
    assert path.read_bytes() == irsa.image
    assert "center=10.000000%2C20.000000&size=12arcmin" in irsa.paths[-1]


def test_what_is_not_a_whole_image_fails_like_a_missing_one(irsa, tmp_path):
    irsa.packed = b"please log in"
    with pytest.raises(OSError):
        fp.download(image(61300.0), tmp_path)
    irsa.packed = gzip.compress(irsa.image)[:-9]
    with pytest.raises(OSError, match="cut short"):
        fp.download(image(61300.0), tmp_path)


def test_the_cookies_do_not_follow_a_redirect(irsa, tmp_path):
    irsa.redirect = "http://localhost:1/"
    with pytest.raises(OSError, match="status 302"):
        fp.download(image(61300.0), tmp_path, {fp.SESSION_COOKIE: irsa.session})


@pytest.fixture
def forced_phot(monkeypatch, tmp_path):
    """Puts a program in forced-phot's place that measures the last exposure it was given."""
    program = tmp_path / "forced-phot"
    program.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "last = None\n"
        "for line in sys.stdin:\n"
        "    command, _, path = line.strip().partition(' ')\n"
        "    name = os.path.basename(path)\n"
        "    if command == 'exposure': last = name\n"
        "    if command == 'template': template = name\n"
        "    print(json.dumps({'image': name, 'stars': 40} if path else {\n"
        "        'points': [{'image': last, 'mjd': 61300.0, 'flux': 100.0, 'error': 5.0,\n"
        "                    'zero_point': 0.0, 'stars': 40, 'templates': [template]}],\n"
        "        'left_out': [], 'position': [10.0, 20.0], 'offset': None, 'detected': False,\n"
        "    }), flush=True)\n"
    )
    program.chmod(0o755)
    monkeypatch.setattr("services.imaging.roman_forced_phot_bridge.PROGRAM", str(program))


def run(tmp_path, session=None, **params):
    if session:
        (tmp_path / fp.SESSION_FILE).write_text(json.dumps(session))
    payload = {
        "obj": {"ra": 10.0, "dec": 20.0},
        "analysis_parameters": {"start_date": "2026-09-01", "filters": "r", **params},
    }
    return fp.run_from_skyportal_inputs(payload, work_dir=tmp_path)


def test_released_images_are_measured_without_a_login(irsa, forced_phot, tmp_path):
    irsa.exposures = [irsa.exposure(58350.0), irsa.exposure(61300.0), irsa.exposure(61310.0, gid=2)]
    out = run(tmp_path)
    assert out["message"] == "1 ZTF flux(es) measured against images from 2018-08-20 to 2018-08-20"
    (point,) = out["results"]["photometry"]
    assert (point["filter"], point["flux"], point["zp"]) == ("ztfr", 100.0, 31.4)
    assert (point["programid"], point["released"]) == (1, True)
    assert out["results"]["not_released"] == {}


def test_partnership_points_are_marked_and_the_session_is_not_kept(irsa, forced_phot, tmp_path):
    irsa.exposures = [irsa.exposure(58350.0), irsa.exposure(61300.0), irsa.exposure(61310.0, gid=2)]
    out = run(tmp_path, {fp.SESSION_COOKIE: irsa.session})
    (point,) = out["results"]["photometry"]
    assert (point["programid"], point["released"]) == (2, False)
    assert out["results"]["not_released"] == {"partnership": 1}
    assert out["message"].endswith("; 1 from partnership images that are not public")
    assert not (tmp_path / fp.SESSION_FILE).exists()
    assert irsa.session not in json.dumps(out) + "".join(irsa.paths)


def test_a_stacked_request_gives_stacks_and_no_single_exposures(irsa, forced_phot, tmp_path):
    irsa.exposures = [irsa.exposure(58350.0 + k) for k in range(8)]
    irsa.exposures += [irsa.exposure(61300.0), irsa.exposure(61301.0)]
    out = run(tmp_path, stack_days=7)
    (stacked,) = out["results"]["photometry"]
    assert "obs_id" not in stacked and stacked["exposures"] == 1
    assert "; stacks of up to 7 days, from 1 exposure(s)" in out["message"]


def test_a_session_that_no_longer_works_does_not_turn_into_a_public_result(
    irsa, forced_phot, tmp_path
):
    irsa.exposures = [irsa.exposure(58350.0), irsa.exposure(61300.0)]
    out = run(tmp_path, {fp.SESSION_COOKIE: "expired"})
    assert out["status"] == "failure"
    assert "shows no partnership images" in out["message"]
