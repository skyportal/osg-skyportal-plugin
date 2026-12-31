"""Unit tests for ztf_forced_phot_bridge: the IRSA login, the image selection and the downloads."""

from __future__ import annotations

import gzip
import json
import sys

import pytest

import ztf_forced_phot_bridge as fp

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
        irsa.exposure(61301.0, half=0.01),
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


def test_one_field_and_quadrant_is_measured_the_best_covered_one():
    other = (1550, 8, 1)
    images = [image(58000.0, place=place) for place in (PLACE, other)]
    images += [image(61300.0 + k, place=PLACE) for k in range(3)]
    # more images, but with less than half of each cutout
    images += [image(61300.5 + k, place=other, edge=0.02) for k in range(5)]
    chosen, refused = fp.select_images(images, {}, 61250.0, 61400.0, 2)
    science, templates = chosen["ztfr"]
    assert [(mjds(first), spares) for first, spares in science] == [
        ([61301.0], []),
        ([61302.0], []),
    ]
    assert (mjds(templates[0][0]), refused) == ([58000.0], {})


def test_exposures_beyond_the_most_allowed_are_told():
    images = [image(mjd) for mjd in (58000.0, 61300.0, 61301.0, 61302.0)]
    for most, note in ((2, "; only the newest 2 of 3 exposures in ztfr"), (3, "")):
        chosen, _ = fp.select_images(images, {}, 61299.0, 61400.0, most)
        assert fp.dropped(chosen, images, 61299.0, 61400.0) == note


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
    monkeypatch.setattr("roman_forced_phot_bridge.PROGRAM", str(program))


def run(tmp_path, session=None):
    if session:
        (tmp_path / fp.SESSION_FILE).write_text(json.dumps(session))
    payload = {
        "obj": {"ra": 10.0, "dec": 20.0},
        "analysis_parameters": {"start_date": "2026-09-01", "filters": "r"},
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


def test_a_session_that_no_longer_works_does_not_turn_into_a_public_result(
    irsa, forced_phot, tmp_path
):
    irsa.exposures = [irsa.exposure(58350.0), irsa.exposure(61300.0)]
    out = run(tmp_path, {fp.SESSION_COOKIE: "expired"})
    assert out["status"] == "failure"
    assert "shows no partnership images" in out["message"]
