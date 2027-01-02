"""Unit tests for roman_forced_phot_bridge: the image selection, and roman-phot's part in it."""

from __future__ import annotations

import io
import json
import sys
import urllib.error

import pytest
import requests

from services.imaging import roman_forced_phot_bridge as fp
from services.imaging.roman_slitless_bridge import ra_ranges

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


def archive_row(name, edge=0.1, **kw):
    """The archive's row for an image of (10, 0) that reaches edge degrees to either side."""
    west, east = 10 - edge, 10 + edge
    return {
        "fileSetName": name,
        "optical_element": "F146",
        "exposure_start_time": "2026-11-02T00:00:00.0000000",
        "exposure_time": 172.8,
        "s_region": f"POLYGON ICRS  {west} -0.1 {east} -0.1 {east} 0.1 {west} 0.1",
        "access": "PUBLIC",
        **kw,
    }


@pytest.fixture
def archive(monkeypatch):
    """Answers searches with these rows or error statuses in turn; returns the questions."""

    def install(*answers):
        asked, left = [], iter(answers)

        def post(url, **kw):
            asked.append(kw["json"])
            given = next(left)
            answer = requests.Response()
            answer.status_code = given if isinstance(given, int) else 200
            answer.raw = io.BytesIO(json.dumps({"results": given}).encode())
            return answer

        monkeypatch.setattr(requests, "post", post)
        monkeypatch.setattr(fp.time, "sleep", lambda s: None)
        return asked

    return install


def test_the_archive_is_asked_for_images_that_hold_the_position(archive):
    asked = archive([])
    assert fp.find_images(10.0, -1e-05, fp.BANDS) == []
    (question,) = asked
    assert question["target"] == ["10.0000000 -0.0000100"]
    assert (question["radius"], question["radius_units"]) == (0.1, "arcseconds")
    assert question["conditions"] == [{"product_type": "l2"}, {"exposure_type": "WFI_IMAGE"}]


def test_images_that_cannot_be_used_are_left_out(archive):
    archive(
        [
            archive_row("late", exposure_start_time="2026-11-03T00:00:00.0000000"),
            archive_row("early"),
            archive_row("other band", optical_element="F158"),
            archive_row("near the edge", edge=0.001),
            archive_row("not public", access="PROPRIETARY"),
        ]
    )
    found = fp.find_images(10.0, 0.0, ["F146"])
    assert [i["obs_id"] for i in found] == ["early", "late"]
    assert found[0]["mjd"] == pytest.approx(61346.001, abs=1e-6)
    assert (found[0]["band"], found[0]["exptime"]) == ("F146", 172.8)
    assert found[0]["edge"] == pytest.approx(0.1)


def test_a_full_page_is_followed_by_the_next(archive, monkeypatch):
    monkeypatch.setattr(fp, "PAGE", 2)
    asked = archive([archive_row("a"), archive_row("b")], [archive_row("c")])
    assert len(fp.find_images(10.0, 0.0, fp.BANDS)) == 3
    assert [question["offset"] for question in asked] == [0, 2]


def test_a_search_is_repeated_after_the_archives_own_errors_only(archive):
    asked = archive(503, [archive_row("a")])
    assert len(fp.find_images(10.0, 0.0, fp.BANDS)) == 1
    assert len(asked) == 2
    asked = archive(422, [])
    with pytest.raises(requests.HTTPError):
        fp.find_images(10.0, 0.0, fp.BANDS)
    assert len(asked) == 1


def mjds(images):
    return [i["mjd"] for i in images]


def times(visits):
    return [(mjds(first), mjds(spares)) for first, spares in visits]


def test_the_newest_visits_are_measured_against_the_earliest():
    taken = (100.0, 100.01, 100.02, 110.0, 120.0, 121.0, 130.0, 131.0, 131.001, 131.002, 140.0)
    images = [image(m) for m in (*taken, 200.0)]
    chosen, refused = fp.select_images(images, 125.0, 150.0, max_visits=2)
    science, choices = chosen["F146"]
    assert times(science) == [([131.0, 131.001], []), ([140.0], [])]
    assert times(choices) == [([100.0, 100.01, 110.0], []), ([120.0, 121.0, 130.0], [])]
    assert refused == {}


def test_a_field_watched_without_a_break_is_split_into_visits():
    images = [image(100.0 + k * 0.25) for k in range(20)]
    science, choices = fp.select_images(images, 0.0, 1e6, max_visits=2)[0]["F146"]
    assert times(science) == [([103.75, 104.0], []), ([104.5, 104.75], [])]
    assert mjds(choices[0][0]) == [100.0, 100.25, 100.75, 101.5, 102.25, 103.0]


def test_an_image_missing_from_the_bucket_comes_from_mast(monkeypatch, tmp_path):
    asked = []

    def get(url, **kw):
        asked.append(url)
        answer = requests.Response()
        answer.status_code = 404 if "s3.amazonaws.com" in url else 200
        answer.raw = io.BytesIO(b"image")
        return answer

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(fp.time, "sleep", lambda s: None)
    path = fp.download({"obs_id": "r0104207002001002003_0001_wfi02_f184"}, tmp_path)
    assert path.read_bytes() == b"image"
    assert "/1042/L2/r0104207002001002003" in asked[0]
    assert asked[1].endswith("mast:ROMAN/product/r0104207002001002003_0001_wfi02_f184_cal.asdf")


def asdf(tree: str, sizes) -> bytes:
    """A file of this tree and of blocks of these sizes."""
    blocks = [b"\xd3BLK\x00\x30" + b"\0" * 8 + n.to_bytes(8, "big") * 3 + bytes(16) for n in sizes]
    return tree.encode() + b"\n...\n" + b"".join(b + bytes(n) for b, n in zip(blocks, sizes))


TREE = "roman:\n" + "".join(
    f"  {name}: !core/ndarray-1.1.0\n    datatype: x\n    source: {source}\n    shape: [2, 2]\n"
    for name, source in (("amp33", 0), ("data", 1), ("dq", 3), ("err", 2), ("var", 4))
)


@pytest.mark.parametrize("step", [100_000, 1 << 20])
def test_an_image_is_saved_up_to_the_last_array_that_is_read(tmp_path, step):
    whole = asdf(TREE, [300_000] * 5)
    needed = len(whole) - 300_054

    def parts(of):
        return (of[i : i + step] for i in range(0, len(of), step))

    fp.save(parts(whole), tmp_path / "image")
    assert (tmp_path / "image").read_bytes() == whole[:needed]
    with pytest.raises(OSError, match="cut short"):
        fp.save(parts(whole[: needed - 1]), tmp_path / "image")


@pytest.mark.parametrize("tree", ["nothing known", TREE.replace("  err:", "  error:")])
def test_an_image_of_another_layout_is_saved_whole(tmp_path, tree):
    whole = asdf(tree, [300_000] * 5)
    fp.save([whole[:100_000], whole[100_000:]], tmp_path / "image")
    assert (tmp_path / "image").read_bytes() == whole


def test_a_failed_download_does_not_repeat_the_signed_address(monkeypatch, tmp_path):
    def get(url, **kw):
        answer = requests.Response()
        answer.status_code, answer.url = 403, "https://bucket/image?X-Amz-Signature=secret"
        answer.raw = io.BytesIO()
        return answer

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(fp.time, "sleep", lambda s: None)
    with pytest.raises(OSError, match="^status 403$"):
        fp.download({"obs_id": "r0140001061001001001_0001_wfi01_f087"}, tmp_path)


def test_the_search_goes_across_right_ascension_zero():
    assert ra_ranges(100.0, 0.0, 0.5) == [(99.5, 100.5)]
    assert ra_ranges(0.25, 0.0, 0.5) == [(-0.25, 0.75), (359.75, 360.75)]
    assert ra_ranges(359.75, 0.0, 0.5) == [(-0.75, 0.25), (359.25, 360.25)]


def test_templates_do_not_depend_on_the_dates():
    images = [image(m) for m in (100.0, 110.0, 120.0, 130.0, 140.0)]
    for start, end, measured in ((0.0, 1e6, [110.0, 120.0, 130.0, 140.0]), (135.0, 150.0, [140.0])):
        science, choices = fp.select_images(images, start, end, max_visits=9)[0]["F146"]
        assert times(science) == [([m], []) for m in measured]
        assert mjds(choices[0][0])[0] == 100.0
        assert max(mjds(choices[-1][0])) < measured[0]


def test_templates_are_spread_over_the_visits_of_the_first_days():
    # three places on the detector in each visit
    days = (100.0, 102.0, 104.0, 106.0, 111.0, 112.0)
    seen = [[image(day + k / 100, edge=0.05 - k / 100) for k in range(3)] for day in days]
    assert times(fp.template_sets(seen)) == [
        ([100.0, 100.01, 102.0, 102.01, 104.0, 106.0], [104.01, 106.01, 100.02, 102.02]),
        ([111.0, 111.01, 112.0, 112.01], [111.02, 112.02]),
    ]
    assert times(fp.template_sets(seen[:1])) == [([100.0, 100.01], [100.02])]


def test_long_exposures_come_first_then_central_ones():
    visit = [
        image(100.0, exptime=60.0, edge=0.05),
        image(100.1, exptime=300.0, edge=0.01),
        image(100.2, exptime=300.0, edge=0.04),
        image(100.3, exptime=300.0, edge=0.03),
    ]
    first, spares = fp.best(visit, 2)
    assert (mjds(first), mjds(spares)) == ([100.2, 100.3], [100.1, 100.0])


def test_the_second_image_holds_the_source_elsewhere_on_the_detector():
    visit = [image(100.0), image(100.1), image(100.2, edge=0.03)]
    assert times([fp.best(visit, 2)]) == [([100.0, 100.2], [])]
    assert times([fp.best(visit[:2], 2)]) == [([100.0, 100.1], [])]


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


FAKE_PROGRAM = """#!{python}
import json, os, sys
templates = []
for line in sys.stdin:
    command, _, path = line.strip().partition(" ")
    if path:
        assert os.path.exists(path)
    name = os.path.basename(path)
    with open("commands", "a") as f:
        print(command, name, file=f)
    if command == "template":
        templates.append(name)
    if command != "measure":
        print(json.dumps({{"image": name, "stars": 40}}), flush=True)
        continue
    answer = {answers}[templates[-1] if templates else "none"]
    if answer is None:
        sys.exit(3)
    print(json.dumps(answer), flush=True)
    templates = []
"""


def answer(points=(), left_out=(), offset=None):
    return {
        "points": list(points),
        "left_out": list(left_out),
        "position": [10.0, 60.0] if offset is None else [10.00001, 60.0],
        "offset": offset,
        "detected": offset is not None,
    }


def point(name, templates, **kw):
    base = {"image": name, "band": "F146", "mjd": 61350.0, "flux": 100.0, "error": 5.0}
    base |= {"reference": 3000.0, "reference_error": 30.0}
    return {**base, "zero_point": -0.01234, "stars": 12, "templates": templates, **kw}


@pytest.fixture
def roman_phot(monkeypatch, tmp_path):
    """Puts a program in roman-phot's place that gives these answers by the last template's name."""
    monkeypatch.chdir(tmp_path)

    def download(image, folder):
        path = folder / fp.file_name(image)
        path.touch()
        return path

    monkeypatch.setattr(fp, "download", download)

    def install(answers):
        program = tmp_path / "roman-phot"
        program.write_text(FAKE_PROGRAM.format(python=sys.executable, answers=repr(answers)))
        program.chmod(0o755)
        monkeypatch.setattr(fp, "PROGRAM", str(program))

    return install


EXPOSURE, EARLY, LATER = image(9.0), image(0.0), image(5.0)
SCI, T0, T1 = (fp.file_name(i) for i in (EXPOSURE, EARLY, LATER))
SCIENCE, CHOICES = [([EXPOSURE], [])], [([EARLY], []), ([LATER], [])]


def test_the_images_are_handed_over_one_by_one_and_the_answer_is_kept(tmp_path, roman_phot):
    unusable = {"image": "s2_cal.asdf", "why": "bad pixels under the source"}
    roman_phot({T0: answer([point(SCI, [T0])], [unusable], offset=0.05678)})
    out = fp.measure_band(10.0, 60.0, "F146", SCIENCE, CHOICES, tmp_path / "F146")
    assert (tmp_path / "commands").read_text().split("\n")[:-1] == [
        f"exposure {SCI}",
        f"template {T0}",
        "measure ",
    ]
    assert out == {
        "photometry": [
            {
                "mjd": 61350.0,
                "filter": "f146",
                "flux": 100.0,
                "fluxerr": 5.0,
                "zp": 31.4,
                "ref_flux": 3000.0,
                "ref_fluxerr": 30.0,
                "ref_zp": 31.4,
                "obs_id": EXPOSURE["obs_id"],
                "zp_stars": 12,
                "zp_offset": -0.012,
                "templates": [EARLY["obs_id"]],
            }
        ],
        "left_out": ["s2: bad pixels under the source"],
        "templates_from": "1858-11-17",
        "templates_to": "1858-11-17",
        "position": {"ra": 10.00001, "dec": 60.0, "measured": True},
        "offset_arcsec": 0.057,
    }
    assert not list((tmp_path / "F146").iterdir())


def test_the_next_visit_is_used_when_the_earliest_is_no_good(tmp_path, roman_phot):
    unmatched = {"image": SCI, "why": "no template matches it"}
    roman_phot({T0: answer(left_out=[unmatched]), T1: answer([point(SCI, [T1])])})
    out = fp.measure_band(10.0, 60.0, "F146", SCIENCE, CHOICES, tmp_path)
    assert [p["templates"] for p in out["photometry"]] == [[LATER["obs_id"]]]
    assert (out["left_out"], out["templates_from"]) == ([], "1858-11-22")
    assert (out["position"]["measured"], out["offset_arcsec"]) == (False, None)


def test_the_dates_are_those_of_the_templates_used(tmp_path, roman_phot):
    roman_phot({T1: answer([point(SCI, [T1])])})
    choices = [([EARLY, LATER], [])]
    out = fp.measure_band(10.0, 60.0, "F146", SCIENCE, choices, tmp_path)
    assert (out["templates_from"], out["templates_to"]) == ("1858-11-22", "1858-11-22")


def test_a_zero_point_that_could_not_be_checked_is_marked():
    measured = fp.photometry_point(point(SCI, [T0], zero_point=None, stars=0), "F146")
    assert (measured["zp_stars"], measured["zp_offset"]) == (0, None)


def test_a_failed_download_leaves_the_other_images(monkeypatch, tmp_path, roman_phot):
    works = fp.download

    def download(image, folder):
        if image["mjd"] in (0.0, 8.0):
            raise urllib.error.HTTPError("https://example.org", 404, "Not Found", {}, None)
        return works(image, folder)

    monkeypatch.setattr(fp, "download", download)
    roman_phot({"none": answer(), T1: answer([point(SCI, [T1])])})
    science = [([image(8.0), EXPOSURE], [])]
    out = fp.measure_band(10.0, 60.0, "F146", science, CHOICES, tmp_path)
    assert len(out["photometry"]) == 1
    assert len(out["left_out"]) == 1
    assert out["left_out"][0].startswith(image(8.0)["obs_id"]) and "404" in out["left_out"][0]


def test_a_crash_of_the_program_is_an_error(tmp_path, roman_phot):
    roman_phot({T0: None})
    with pytest.raises(RuntimeError, match="exit code 3"):
        fp.measure_band(10.0, 60.0, "F146", SCIENCE, [([EARLY], [])], tmp_path)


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
            "templates_to": "2026-09-24",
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
        "1 Roman flux(es) measured against images from 2026-09-17 to 2026-09-24; no result in F158"
    )
    assert out["results"]["failed"] == {"F158": "no stars"}


def test_a_filter_where_the_source_is_faint_is_measured_where_the_best_one_shows_it(
    monkeypatch, tmp_path
):
    images = [image(m, b) for m in (61300.0, 61350.0) for b in ("F087", "F129", "F146", "F158")]
    monkeypatch.setattr(fp, "find_images", lambda *a, **k: images)
    asked = []

    def measure(ra, dec, band, science, choices, work, known, fetch):
        asked.append((band, ra, known))
        flux = {"F129": 30.0, "F146": 20.0}.get(band, 2.0)
        return {
            "photometry": [{"filter": band.lower(), "ra": ra, "flux": flux, "fluxerr": 1.0}],
            "left_out": [],
            "templates_from": "2026-09-17",
            "templates_to": "2026-09-24",
            "position": {"ra": ra + flux / 1e6, "dec": dec, "measured": flux > 10},
        }

    monkeypatch.setattr(fp, "measure_band", measure)
    payload = {
        "obj": {"ra": 10.0, "dec": 20.0},
        "analysis_parameters": {"start_date": "2026-11-01"},
    }
    out = fp.run_from_skyportal_inputs(payload, work_dir=tmp_path)
    assert sorted(asked[:4]) == [(b, 10.0, False) for b in ("F087", "F129", "F146", "F158")]
    assert sorted(asked[4:]) == [(b, 10.00003, True) for b in ("F087", "F158")]
    points = out["results"]["photometry"]
    assert [(p["filter"], p["ra"]) for p in points] == [
        ("f087", 10.00003),
        ("f129", 10.0),
        ("f146", 10.0),
        ("f158", 10.00003),
    ]
