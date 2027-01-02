"""ZTF forced photometry of a source: difference imaging with skydiff's forced-phot.

For each filter, IRSA's images are differenced against an image of the same field and quadrant
from before them, and the PSF flux is measured at the source's position. Cutouts are downloaded,
not whole quadrants.

IRSA lists only released images without a login. With one, the plugin host logs in and the
worker gets the session cookies, never the password. The host has no forced-phot, so it only
logs in and selects images.

With stack_days, the fluxes are averaged in windows of that length.
"""

from __future__ import annotations

import csv
import functools
import gzip
import json
import os
import random
import statistics
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    from .roman_forced_phot_bridge import (
        EDGE_MARGIN_DEG,
        NJY_ZP,
        edge_distance,
        measure_bands,
        parse_dates,
        report,
    )
    from .roman_slitless_bridge import _list, _number, source_position
except ImportError:
    from roman_forced_phot_bridge import (  # shipped per-job
        EDGE_MARGIN_DEG,
        NJY_ZP,
        edge_distance,
        measure_bands,
        parse_dates,
        report,
    )
    from roman_slitless_bridge import _list, _number, source_position  # shipped per-job

IRSA = "https://irsa.ipac.caltech.edu"
FILTERS = {"zg": "ztfg", "zr": "ztfr", "zi": "ztfi"}
COLUMNS = (
    "field,rcid,ccdid,qid,filtercode,filefracday,obsjd,exptime,seeing,maglimit,"
    "ipac_gid,ipac_pub_date,ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4"
)
# IPAC's sign of a bad calibration, cloudy or blurred images, and early ones it does not release.
GOOD = "infobits<33554432 AND maglimit>19.3 AND seeing<3.5 AND ipac_gid>0"
PROGRAMS = {1: "public", 2: "partnership", 3: "Caltech"}

DEFAULT_MAX_IMAGES = 100
# forced-phot holds all exposures of a filter in memory, 4 MB each.
MOST_IMAGES = 300
# At high galactic latitudes, smaller cutouts often lack the 12 stars that forced-phot needs.
CUTOUT_ARCMIN = 12
# Images from the days before the first one measured may already hold the source.
TEMPLATE_GAP_DAYS = 30
TEMPLATES = 5
# Exposures from before the requested ones, which give the zero level and the errors of stacks.
BASELINE = 60
LEAST_BASELINE = 10
NO_IMAGES = (
    "No released ZTF image covers this position in the requested dates "
    "(public images are released after about two months)"
)


# --- The IRSA login, on the plugin host --------------------------------------------------------

LOGIN_KEYS = ("irsa_username", "irsa_password")
SESSION_COOKIE = "JOSSO_SESSIONID"
# The session's name in the job's folder.
SESSION_FILE = "irsa_session.json"


class LoginError(ValueError):
    """Why IRSA gave no session, in words that hold neither username nor password."""


def take_login(inputs: dict, configured: dict | None = None) -> tuple[str, str] | None:
    """Remove the IRSA username and password from a request's inputs and return them.

    Without any in the request, those of the plugin's config.
    """
    asked = {}
    for part in (inputs, inputs.get("analysis_parameters")):
        if isinstance(part, dict):
            taken = {key: part.pop(key, None) for key in LOGIN_KEYS}
            asked.update({key: str(value) for key, value in taken.items() if value})
    if not asked:
        configured = configured or {}
        asked = {f"irsa_{key}": str(value) for key, value in configured.items() if value}
    login = tuple(asked.get(key, "") for key in LOGIN_KEYS)
    return login if any(login) else None


def log_in(username: str, password: str, timeout: float = 8.0) -> dict:
    """The cookies of a new IRSA session, which lasts a week."""
    import requests

    if not (username and password):
        raise LoginError("An IRSA login takes both a username and a password")
    form = {"josso_cmd": "login", "josso_username": username, "josso_password": password}
    with requests.Session() as session:
        try:
            session.post(
                f"{IRSA}/account/signon/login.do", data=form, timeout=timeout, allow_redirects=False
            )
        except requests.RequestException as e:
            raise LoginError(f"IRSA did not answer the login ({type(e).__name__})") from None
        cookies = {cookie.name: cookie.value for cookie in session.cookies}
    if cookies.get(SESSION_COOKIE) in (None, "", "-"):
        raise LoginError("IRSA refused the username and password")
    return cookies


# --- The images --------------------------------------------------------------------------------


def parse_params(payload: dict) -> dict:
    params = payload.get("analysis_parameters") or {}
    asked = [f.lower().removeprefix("ztf") for f in _list(params.get("filters"))]
    images = _number(params.get("max_images"), DEFAULT_MAX_IMAGES, int)
    stack_days = max(0.0, _number(params.get("stack_days"), 0.0, float))
    most = MOST_IMAGES - BASELINE if stack_days else MOST_IMAGES
    return {
        **parse_dates(params),
        "filters": [f for f in FILTERS if not asked or f[1] in asked],
        "max_images": min(most, max(1, images)),
        "stack_days": stack_days,
    }


def get(url: str, query: dict, cookies: dict | None, timeout: float, tries: int) -> bytes:
    """IRSA's answer. A 503 means too many requests from this address, so it is asked again."""
    import requests

    for k in range(tries):
        try:
            # Without redirects the cookies go to no other host.
            answer = requests.get(
                url, params=query, cookies=cookies, timeout=timeout, allow_redirects=False
            )
            if answer.status_code == 200:
                return answer.content
            why = f"status {answer.status_code}"
            if answer.status_code < 500:
                break
        except requests.RequestException as e:
            why = type(e).__name__
        if k < tries - 1:
            time.sleep(random.uniform(1, 5))
    raise OSError(f"IRSA: {why}")


def search(product: str, ra, dec, where, columns, cookies, timeout, tries) -> list[dict]:
    """IRSA's list of the images of a product that hold a position."""
    query = {"POS": f"{ra:.6f},{dec:.6f}", "WHERE": where, "COLUMNS": columns, "ct": "csv"}
    url = f"{IRSA}/ibe/search/ztf/products/{product}"
    text = get(url, query, cookies, timeout, tries).decode()
    if not text.startswith("in_row_id"):
        raise OSError("IRSA's list of images could not be read")
    return list(csv.DictReader(text.splitlines()))


def find_images(
    ra: float, dec: float, filters, cookies=None, timeout: float = 180.0, tries: int = 8
) -> list[dict]:
    """The good exposures that hold the position away from their edges, oldest first."""
    now = datetime.now(timezone.utc).isoformat(" ")
    images = []
    for row in search("sci", ra, dec, GOOD, COLUMNS, cookies, timeout, tries):
        corners = [(float(row[f"ra{i}"]), float(row[f"dec{i}"])) for i in range(1, 5)]
        edge = edge_distance(corners, ra, dec)
        if row["filtercode"] not in filters or edge < EDGE_MARGIN_DEG:
            continue
        day, chip = row["filefracday"], f"c{int(row['ccdid']):02d}_o_q{row['qid']}"
        name = f"ztf_{day}_{int(row['field']):06d}_{row['filtercode']}_{chip}"
        images.append(
            {
                "obs_id": name,
                "file": f"sci/{day[:4]}/{day[4:8]}/{day[8:]}/{name}_sciimg.fits",
                "center": (ra, dec),
                "filter": row["filtercode"],
                "place": (int(row["field"]), int(row["ccdid"]), int(row["qid"])),
                "mjd": float(row["obsjd"]) - 2400000.5 + float(row["exptime"]) / 172800,
                "seeing": float(row["seeing"]),
                "depth": float(row["maglimit"]),
                "edge": edge,
                "program": int(row["ipac_gid"]),
                "released": row["ipac_pub_date"] <= now,
            }
        )
    return sorted(images, key=lambda image: image["mjd"])


def find_references(ra: float, dec: float, timeout: float = 180.0, tries: int = 8) -> dict:
    """{(filter, place): IPAC's stack of good images there}, dated by its last exposure."""
    from astropy.time import Time

    columns = "field,ccdid,qid,filtercode,nframes,endobsdate"
    stacks = {}
    for row in search("ref", ra, dec, "nframes>0", columns, None, timeout, tries):
        field, ccd, q = int(row["field"]), int(row["ccdid"]), int(row["qid"])
        code = row["filtercode"]
        name = f"ztf_{field:06d}_{code}_c{ccd:02d}_q{q}"
        folder = f"ref/{field // 1000:03d}/field{field:06d}/{code}/ccd{ccd:02d}/q{q}"
        stacks[code, (field, ccd, q)] = {
            "obs_id": name,
            "file": f"{folder}/{name}_refimg.fits",
            "center": (ra, dec),
            "mjd": float(Time(row["endobsdate"].split("+")[0]).mjd),
        }
    return stacks


def template_sets(images: list[dict], stack: dict | None, first: float) -> list[tuple]:
    """Templates to try in turn for exposures from `first` on: the stack, then the deepest of the
    sharper half of the earlier exposures."""
    before = first - TEMPLATE_GAP_DAYS
    earlier = sorted((i for i in images if i["mjd"] < before), key=lambda i: i["seeing"])
    sharp = earlier[: max(TEMPLATES, len(earlier) // 2)]
    deep = sorted(sharp, key=lambda i: -i["depth"])[:TEMPLATES]
    sets = [[stack]] if stack and stack["mjd"] < before else []
    return [(images, []) for images in [*sets, deep] if images]


def select_images(
    images: list[dict], stacks: dict, start: float, end: float, max_images: int
) -> tuple[dict, dict]:
    """({band: [(exposures, template sets to try in turn)]}, {band: why it has none}).

    The newest exposures in [start, end], by field and quadrant since each has its own templates.
    First comes the one with the most exposures, where those that have the source nearer to an
    edge than half a cutout count less.
    """
    chosen, refused = {}, {}
    for code, band in FILTERS.items():
        places = defaultdict(list)
        for image in images:
            if image["filter"] == code:
                places[image["place"]].append(image)
        asked = [i for held in places.values() for i in held if start <= i["mjd"] <= end]
        newest = sorted(asked, key=lambda i: i["mjd"])[-max_images:]
        sets = []
        for place, held in places.items():
            science = [i for i in newest if i["place"] == place]
            if not science:
                continue
            templates = template_sets(held, stacks.get((code, place)), science[0]["mjd"])
            if not templates:
                refused[band] = "no image from before the requested ones to subtract"
                continue
            coverage = sum(min(1, i["edge"] * 120 / CUTOUT_ARCMIN) for i in science)
            sets.append((coverage, [([image], []) for image in science], templates))
        if sets:
            sets.sort(key=lambda s: -s[0])
            chosen[band] = [(science, templates) for _, science, templates in sets]
    return chosen, {band: why for band, why in refused.items() if band not in chosen}


def same_place(images: list[dict], science: list[tuple]) -> list[dict]:
    """The images of the same filter, field and quadrant as the exposures to measure."""
    first = science[0][0][0]
    return [i for i in images if all(i[key] == first[key] for key in ("filter", "place"))]


def add_baseline(chosen: dict, images: list[dict]) -> set[str]:
    """Add the newest exposures from before the requested ones of each place, not its templates."""
    added = set()
    for sets in chosen.values():
        for k, (science, templates) in enumerate(sets):
            before = science[0][0][0]["mjd"] - TEMPLATE_GAP_DAYS
            subtracted = {i["obs_id"] for images_, _ in templates for i in images_}
            earlier = [
                i
                for i in same_place(images, science)
                if i["mjd"] < before and i["obs_id"] not in subtracted
            ][-BASELINE:]
            added.update(i["obs_id"] for i in earlier)
            sets[k] = [([i], []) for i in earlier] + science, templates
    return added


# --- Stacks ------------------------------------------------------------------------------------


def average(points: list[dict]) -> tuple[float, float, list[dict]]:
    """The weighted mean flux, its error, and the points in it.

    A point that disagrees with the median is left out, unless the source itself changes.
    """
    middle = statistics.median(p["flux"] for p in points)
    if len(points) > 2:
        margin = 0.3 * abs(middle)
        points = [
            p for p in points if abs(p["flux"] - middle) < 4 * p["fluxerr"] + margin
        ] or points
    weights = [p["fluxerr"] ** -2 for p in points]
    flux = sum(w * p["flux"] for w, p in zip(weights, points)) / sum(weights)
    return flux, sum(weights) ** -0.5, points


def windows(points: list[dict], days: float) -> list[list[dict]]:
    """Points in time order, a new window starting `days` after the first point of the last."""
    out: list[list[dict]] = []
    for point in sorted(points, key=lambda p: p["mjd"]):
        if out and point["mjd"] - out[-1][0]["mjd"] < days:
            out[-1].append(point)
        else:
            out.append([point])
    return out


def stack(points: list[dict], baseline: list[dict], days: float) -> tuple[list[dict], dict | None]:
    """The mean flux of each window less that of the baseline, and the baseline.

    All fluxes share the errors of the image subtracted, which only the baseline shows. Its
    scatter also corrects the errors, if they are too small.
    """
    zero, zero_error, scale, level = 0.0, 0.0, 1.0, None
    if len(baseline) >= LEAST_BASELINE:
        zero, zero_error, used = average(baseline)
        chi2 = sum(((p["flux"] - zero) / p["fluxerr"]) ** 2 for p in used)
        scale = max(1.0, (chi2 / (len(used) - 1)) ** 0.5)
        level = {
            "exposures": len(used),
            "flux": zero,
            "fluxerr": zero_error * scale,
            "error_scale": scale,
        }
    stacks = []
    for window in windows(points, days):
        flux, error, used = average(window)
        weights = [p["fluxerr"] ** -2 for p in used]
        stacks.append(
            {
                "mjd": sum(w * p["mjd"] for w, p in zip(weights, used)) / sum(weights),
                "filter": used[0]["filter"],
                "flux": flux - zero,
                "fluxerr": scale * (error**2 + zero_error**2) ** 0.5,
                "zp": NJY_ZP,
                "exposures": len(used),
                "first_mjd": used[0]["mjd"],
                "last_mjd": used[-1]["mjd"],
                "baseline_exposures": level["exposures"] if level else 0,
                "templates": used[0]["templates"],
                "programid": max(p["programid"] for p in used),
                "released": all(p["released"] for p in used),
            }
        )
    return stacks, level


def stack_bands(bands: dict, baseline: set[str], days: float) -> str:
    """Replace the points of each band by stacks, by place. Returns a note for the message."""
    exposures, unchecked = 0, []
    for band, result in bands.items():
        places = defaultdict(lambda: ([], []))
        for point in result["photometry"]:
            place = tuple(point["obs_id"].split("_")[2:])
            places[place][point["obs_id"] in baseline].append(point)
        result["photometry"], result["baseline"] = [], []
        for points, before in places.values():
            stacks, level = stack(points, before, days)
            result["photometry"] += stacks
            if level:
                result["baseline"].append(level)
            elif points and band not in unchecked:
                unchecked.append(band)
        exposures += sum(p["exposures"] for p in result["photometry"])
    note = f"; stacks of up to {days:g} days, from {exposures} exposure(s)"
    if unchecked:
        note += f"; too few earlier images to check the zero level in {', '.join(unchecked)}"
    return note


def insufficient_data_reason(
    payload: dict, cookies: dict | None = None, timeout: float = 10.0
) -> str | None:
    """Why the request cannot give photometry, or None."""
    ra, dec = source_position(payload)
    if ra is None:
        return "No source position in the request"
    params = parse_params(payload)
    if not params["filters"]:
        return "filters must be among g, r, i"
    if params["start"] >= params["end"]:
        return "start_date must come before end_date"
    try:
        images = find_images(ra, dec, params["filters"], cookies, timeout=timeout, tries=1)
    except Exception:  # noqa: BLE001 — a slow or failing IRSA leaves the check to the job
        return None
    if any(params["start"] <= i["mjd"] <= params["end"] for i in images):
        return None
    return NO_IMAGES


# --- On the worker, inside the skydiff image ---------------------------------------------------

# IRSA refuses most requests from an address that already has two open.
CONNECTIONS = threading.Semaphore(2)


def take_session(path: Path) -> dict | None:
    """The cookies sent with the job, whose file is deleted."""
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return None
    finally:
        path.unlink(missing_ok=True)


def is_partner(cookies: dict) -> bool:
    """Whether the session shows unreleased partnership images, at a field that has them."""
    where = f"ipac_gid=2 AND obsjd>{time.time() / 86400 + 2440587.5 - 400:.1f}"
    return bool(search("sci", 260.0, 58.0, where, "obsjd", cookies, 180.0, 8))


def download(image: dict, folder: Path, cookies: dict | None = None) -> Path:
    """A cutout around the source, with that of the exposure's mask beside it."""
    ra, dec = image["center"]
    query = {"center": f"{ra:.6f},{dec:.6f}", "size": f"{CUTOUT_ARCMIN}arcmin", "gzip": "true"}
    path = folder / Path(image["file"]).name
    for kind in ("mskimg", "sciimg") if "sciimg" in path.name else ("refimg",):
        file = image["file"].replace("sciimg", kind)
        with CONNECTIONS:
            data = get(f"{IRSA}/ibe/data/ztf/products/{file}", query, cookies, 90.0, 40)
        try:
            (folder / Path(file).name).write_bytes(gzip.decompress(data))
        except EOFError:
            raise OSError("cut short") from None
    return path


def run_from_skyportal_inputs(payload: dict, resource_id: str = "obj", work_dir=".") -> dict:
    work = Path(work_dir).resolve()
    cookies = take_session(work / SESSION_FILE)
    ra, dec = source_position(payload)
    if ra is None:
        return {"status": "failure", "message": "No source position in the request"}
    params = parse_params(payload)
    images = find_images(ra, dec, params["filters"], cookies)
    if cookies and all(i["released"] for i in images) and not is_partner(cookies):
        why = "The IRSA login shows no partnership images. Without one, public images are measured."
        return {"status": "failure", "message": why}
    chosen, refused = select_images(
        images, find_references(ra, dec), params["start"], params["end"], params["max_images"]
    )
    if not chosen:
        why = "; ".join(f"{band}: {reason}" for band, reason in refused.items()) or NO_IMAGES
        return {"status": "failure", "message": why}

    days = params["stack_days"]
    note = dropped(chosen, images, params["start"], params["end"])
    baseline = add_baseline(chosen, images) if days else set()
    cores = int(os.environ.get("OSG_NUM_CPUS", "1"))
    fetch = functools.partial(download, cookies=cookies)
    bands, failed = measure_places(ra, dec, chosen, work, cores, fetch)
    add_programs(bands, images)
    if days:
        note = stack_bands(bands, baseline, days) + note
    out = report(bands, {**refused, **failed}, "ZTF")
    if out["status"] == "success":
        out["message"] += tell_unreleased(out["results"]) + note
    return out


def measure_places(ra, dec, chosen: dict, work: Path, cores: int, fetch) -> tuple[dict, dict]:
    """({band: its photometry}, {band: why it failed}) over all fields and quadrants."""
    bands, failed = {}, {}
    for k in range(max(map(len, chosen.values()))):
        now = {band: sets[k] for band, sets in chosen.items() if k < len(sets)}
        done, lost = measure_bands(ra, dec, now, work / str(k), cores, fetch)
        for band, result in done.items():
            if band not in bands:
                bands[band] = result
                continue
            whole = bands[band]
            for key in ("photometry", "left_out"):
                whole[key] += result[key]
            for key, pick in (("templates_from", min), ("templates_to", max)):
                whole[key] = pick(whole[key], result[key])
        failed.update(lost)
        seen = [r["position"] for r in done.values() if r["position"]["measured"]]
        if k == 0 and seen:
            ra, dec = seen[0]["ra"], seen[0]["dec"]
    return bands, {band: why for band, why in failed.items() if band not in bands}


def dropped(chosen: dict, images: list[dict], start: float, end: float) -> str:
    """Says which filters had more exposures in the dates than were measured."""
    notes = ""
    for band, sets in chosen.items():
        used = sum(len(science) for science, _ in sets)
        held = sum(FILTERS[i["filter"]] == band and start <= i["mjd"] <= end for i in images)
        if held > used:
            notes += f"; only the newest {used} of {held} exposures in {band}"
    return notes


def add_programs(bands: dict, images: list[dict]) -> None:
    """Mark each point with its image's program and whether that image is released."""
    by_name = {image["obs_id"]: image for image in images}
    for result in bands.values():
        for point in result["photometry"]:
            image = by_name[point["obs_id"]]
            point.update(programid=image["program"], released=image["released"])


def tell_unreleased(results: dict) -> str:
    """Count the points from images that are not released. Returns a note for the message."""
    counts = defaultdict(int)
    for point in results["photometry"]:
        if not point["released"]:
            counts[PROGRAMS[point["programid"]]] += 1
    results["not_released"] = dict(counts)
    if not counts:
        return ""
    told = " and ".join(f"{n} from {name} images" for name, n in counts.items())
    return f"; {told} that are not public"
