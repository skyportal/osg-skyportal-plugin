"""Roman WFI forced photometry of a source: difference imaging with roman-phot.

For each band, two exposures of each visit inside the requested dates are differenced
against the earliest images of the position, and the PSF flux is measured at the source's
position. L2 positions and catalogued positions can disagree, so a source bright enough
to centre on is measured where it is.

Only the image selection runs on the plugin host, which has no roman-phot.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from itertools import islice, zip_longest
from pathlib import Path

try:
    from .roman_slitless_bridge import _list, _number, _vertices, source_position
except ImportError:
    from roman_slitless_bridge import _list, _number, _vertices, source_position  # shipped per-job

SEARCH_URL = "https://mast.stsci.edu/search/roman/api/v0.1/search"
PAGE = 5000
# The public bucket is the faster one, but some images are only at MAST.
L2_URLS = (
    "https://stpubdata.s3.amazonaws.com/roman/public/{program}/L2/{obs_id}_cal.asdf",
    "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:ROMAN/product/{obs_id}_cal.asdf",
)
BANDS = ("F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213")

DEFAULT_MAX_VISITS = 6
# The noise of a template moves all fluxes together, so several visits are averaged.
MAX_TEMPLATES = 6
# Later images may already hold the source.
TEMPLATE_DAYS = 10
# Some early images are off in position or calibration; later visits are then tried.
MAX_TEMPLATE_SETS = 3
VISIT_DAYS = 0.5
# Dithered exposures put the source on different pixels, so one bad pixel does not lose the visit.
EXPOSURES_PER_VISIT = 2
# More of a visit's images, tried when the first ones give no flux.
SPARES = 4
# The kernel fit and the PSF stamps need this much image around the source.
EDGE_MARGIN_DEG = 15 / 3600
NO_IMAGES = "No public Roman image covers this position in the requested dates"


def parse_dates(params: dict) -> dict:
    from astropy.time import Time

    def mjd(name, default):
        value = params.get(name)
        return default if value in (None, "") else float(Time(str(value).replace(" ", "T")).mjd)

    return {
        "start": mjd("start_date", 0.0),
        # a date alone means through the end of that day
        "end": mjd("end_date", 1e6) + (len(str(params.get("end_date") or "")) == 10),
    }


def parse_params(payload: dict) -> dict:
    params = payload.get("analysis_parameters") or {}
    asked = [b.upper() for b in _list(params.get("filters"))]
    return {
        **parse_dates(params),
        "bands": [b for b in BANDS if not asked or b in asked],
        "max_visits": max(1, _number(params.get("max_visits"), DEFAULT_MAX_VISITS, int)),
    }


def edge_distance(vertices, ra: float, dec: float) -> float:
    """Distance (deg) from the position to the footprint's nearest edge; negative outside it."""
    c = math.cos(math.radians(dec))
    xy = [(((v_ra - ra + 180) % 360 - 180) * c, v_dec - dec) for v_ra, v_dec in vertices]
    inside, nearest = False, math.inf
    for i, (xi, yi) in enumerate(xy):
        xj, yj = xy[i - 1]
        dx, dy = xj - xi, yj - yi
        length2 = dx * dx + dy * dy
        if length2 == 0:
            continue
        t = min(1.0, max(0.0, -(xi * dx + yi * dy) / length2))
        nearest = min(nearest, math.hypot(xi + t * dx, yi + t * dy))
        if (yi > 0) != (yj > 0) and xi - yi * dx / dy > 0:
            inside = not inside
    return nearest if inside else -nearest


def search(question: dict, timeout: float, tries: int) -> list[dict]:
    """MAST's rows for a question, asked again after a dropped answer or a 5xx."""
    import requests

    for k in range(tries):
        try:
            answer = requests.post(SEARCH_URL, json=question, timeout=timeout)
            answer.raise_for_status()
            return answer.json()["results"]
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if k == tries - 1 or (status is not None and status < 500):
                raise
            time.sleep(10 * 2**k)


def find_images(ra: float, dec: float, bands, timeout: float = 120.0, tries: int = 5) -> list[dict]:
    """Public L2 images holding the position away from their edges, oldest first."""
    from astropy.time import Time

    question = {
        "conditions": [{"product_type": "l2"}, {"exposure_type": "WFI_IMAGE"}],
        "select_cols": [
            "fileSetName",
            "optical_element",
            "exposure_start_time",
            "exposure_time",
            "s_region",
            "access",
        ],
        # The radius is to an image's footprint, so a tiny one gives those that hold the position.
        "target": [f"{ra:.7f} {dec:.7f}"],
        "radius": 0.1,
        "radius_units": "arcseconds",
        "skip_count": True,
        "limit": PAGE,
    }
    found, page = [], None
    while page is None or len(page) == PAGE:
        page = search({**question, "offset": len(found)}, timeout, tries)
        found += page
    rows = []
    for row in found:
        edge = edge_distance(_vertices(row["s_region"]), ra, dec)
        band, exptime = row["optical_element"], row["exposure_time"]
        if row["access"] == "PUBLIC" and band in bands and edge > EDGE_MARGIN_DEG:
            rows.append(
                {
                    "obs_id": row["fileSetName"],
                    "band": band,
                    "mjd": float(Time(row["exposure_start_time"]).mjd) + exptime / 172800,
                    "exptime": exptime,
                    "edge": edge,
                }
            )
    return sorted(rows, key=lambda row: row["mjd"])


def visits(images: list[dict]) -> list[list[dict]]:
    """Images in time order, a new visit starting VISIT_DAYS after the first image of the last."""
    out: list[list[dict]] = []
    for image in images:
        if out and image["mjd"] - out[-1][0]["mjd"] <= VISIT_DAYS:
            out[-1].append(image)
        else:
            out.append([image])
    return out


def best(visit: list[dict], n: int) -> tuple[list[dict], list[dict]]:
    """The n longest exposures of a visit, those with the source furthest from an edge first,
    and the spares: the next ones that hold the source elsewhere on the detectors.

    Exposures that hold the source at a new place on the detectors go before repeats of one.
    """
    left = sorted(visit, key=lambda i: (-round(i["exptime"]), -i["edge"]))
    chosen, places = [], set()
    while left and len(chosen) < n + SPARES:
        new = [i for i in left if place(i) not in places]
        if not new and len(chosen) >= n:
            break
        image = (new or left)[0]
        left.remove(image)
        places.add(place(image))
        chosen.append(image)
    return sorted(chosen[:n], key=lambda i: i["mjd"]), chosen[n:]


def template_sets(visits: list[list[dict]]) -> list[tuple[list[dict], list[dict]]]:
    """Sets of templates to try in turn and their spares, from the earliest visits first."""
    sets = []
    while visits and len(sets) < MAX_TEMPLATE_SETS:
        near = [v for v in visits if v[0]["mjd"] - visits[0][0]["mjd"] <= TEMPLATE_DAYS]
        near = near[:MAX_TEMPLATES]
        visits = visits[len(near) :]
        ranked = [first + spares for first, spares in (best(v, EXPOSURES_PER_VISIT) for v in near)]
        turns = [i for turn in zip_longest(*ranked) for i in turn if i]
        n = min(MAX_TEMPLATES, EXPOSURES_PER_VISIT * len(near))
        sets.append((sorted(turns[:n], key=lambda i: i["mjd"]), turns[n : n + SPARES]))
    return sets


def place(image: dict) -> tuple:
    """The detector and the distance from its edge, to half an arcsecond."""
    return image["obs_id"].split("_")[-2], round(image["edge"] * 7200)


def select_images(
    images: list[dict], start: float, end: float, max_visits: int
) -> tuple[dict, dict]:
    """({band: (science visits, template sets to try in turn)}, {band: why it has none}).

    Each is its best images and their spares. Science images come from the newest max_visits
    visits in [start, end]. Templates come from the band's earliest visits, whatever the dates, as
    those are the likeliest to predate the source.
    """
    chosen, refused = {}, {}
    for band in sorted({image["band"] for image in images}):
        mine = [image for image in images if image["band"] == band]
        asked = [i for i in mine if start <= i["mjd"] <= end]
        if not asked:
            continue
        every = visits(mine)
        science = visits([i for i in asked if i["mjd"] > every[0][-1]["mjd"]])[-max_visits:]
        if not science:
            refused[band] = "no image from before the requested ones to subtract"
            continue
        earlier = [visit for visit in every if visit[-1]["mjd"] < science[0][0]["mjd"]]
        chosen[band] = (
            [best(visit, EXPOSURES_PER_VISIT) for visit in science],
            template_sets(earlier),
        )
    return chosen, refused


def insufficient_data_reason(payload: dict, timeout: float = 10.0) -> str | None:
    """Why the request cannot give photometry, or None."""
    ra, dec = source_position(payload)
    if ra is None:
        return "No source position in the request"
    params = parse_params(payload)
    if not params["bands"]:
        return f"filters must be among {', '.join(BANDS)}"
    if params["start"] >= params["end"]:
        return "start_date must come before end_date"
    try:
        images = find_images(ra, dec, params["bands"], timeout=timeout, tries=1)
    except Exception:  # noqa: BLE001 — a slow or failing MAST leaves the check to the job
        return None
    chosen, refused = select_images(images, params["start"], params["end"], params["max_visits"])
    if chosen:
        return None
    return "; ".join(f"{band}: {why}" for band, why in refused.items()) or NO_IMAGES


# --- On the worker, inside the roman-phot image ------------------------------------------------

PROGRAM = "roman-phot"
# roman-phot reports nJy, whose AB zero point this is.
NJY_ZP = 31.4
# Images of a filter on the disk at once: the one being read and the next ones.
AHEAD = 6
# The arrays that roman-phot reads, and the number of the block that holds each.
ARRAY = re.compile(
    rb"^ +(data|dq|err): !core/ndarray-1\.\d\.\d\n(?: +.*\n)*? +source: (\d+)$", re.M
)
BLOCK = b"\xd3BLK"


def file_name(image: dict) -> str:
    return f"{image['obs_id']}_cal.asdf"


def blocks_to_read(start: bytes) -> tuple[int, int]:
    """Where an image's first block is and how many hold what roman-phot reads, or -1 if unknown."""
    tree, end, _ = start.partition(b"\n...")
    arrays = ARRAY.findall(tree)
    at = start.find(BLOCK, len(tree))
    if not end or at < 0 or {name for name, _ in arrays} != {b"data", b"dq", b"err"}:
        return 0, -1
    return at, 1 + max(int(block) for _, block in arrays)


def save(parts, path: Path) -> None:
    """Write an image up to the last block that roman-phot reads, about half of the file."""
    at, left = 0, None
    with path.open("w+b") as f:
        for part in parts:
            f.write(part)
            f.flush()
            if left is None:
                at, left = blocks_to_read(part)
            while left > 0 and len(header := os.pread(f.fileno(), 22, at)) == 22:
                if header.startswith(BLOCK):
                    at += 6 + int.from_bytes(header[4:6], "big")
                    at += int.from_bytes(header[14:22], "big")
                    left -= 1
                else:
                    left = -1
            if left == 0 and f.tell() >= at:
                # roman-phot refuses a file that stops inside a block.
                f.truncate(at)
                return
    if left != -1:
        raise OSError("cut short")


def download(image: dict, folder: Path, tries: int = 4) -> Path:
    import requests

    path = folder / file_name(image)
    for k in range(tries):
        url = L2_URLS[k % len(L2_URLS)].format(
            program=int(image["obs_id"][1:6]), obs_id=image["obs_id"]
        )
        try:
            with requests.get(url, stream=True, timeout=60) as answer:
                answer.raise_for_status()
                save(answer.iter_content(1 << 20), path)
            return path
        except OSError as e:
            if k == tries - 1:
                # MAST redirects to a signed address, which the error's own text can hold.
                status = getattr(getattr(e, "response", None), "status_code", None)
                raise OSError(f"status {status}" if status else type(e).__name__) from None
            time.sleep(5 * (k + 1))


def ask(program: subprocess.Popen, command: str) -> dict:
    """roman-phot's answer to a command."""
    try:
        program.stdin.write(command + "\n")
        program.stdin.flush()
        answer = program.stdout.readline()
    except BrokenPipeError:
        answer = ""
    if not answer:
        raise RuntimeError(f"roman-phot stopped with exit code {program.wait()}")
    return json.loads(answer)


def give(program: subprocess.Popen, kind: str, images: list[dict], work: Path, fetch) -> list[str]:
    """Hand images to roman-phot one by one, while the next ones are downloaded by `fetch`.

    Returns those that could not be downloaded, and why.
    """
    missing, left, coming = [], iter(images), deque()
    with ThreadPoolExecutor(AHEAD) as pool:
        for image in images:
            more = islice(left, AHEAD - len(coming))
            coming.extend(pool.submit(fetch, i, work) for i in more)
            try:
                path = coming.popleft().result()
            except OSError as e:
                missing.append(f"{image['obs_id']}: the download failed ({e})")
                continue
            ask(program, f"{kind} {path}")
            path.unlink()
    return missing


def measure_band(ra, dec, band, science, choices, work: Path, known=False, fetch=None) -> dict:
    """Photometry of one band against the first of the template choices that gives any.

    Visits without a flux are then measured again with their spare images. The position is
    `known` if another band shows the source there.
    """
    fetch = fetch or download
    work.mkdir(parents=True, exist_ok=True)
    command = [PROGRAM, str(ra), str(dec), *(["known"] if known else [])]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as program:
        missing = give(program, "exposure", [i for first, _ in science for i in first], work, fetch)
        no_template = []
        for templates in [first for first, _ in choices] + [s for _, s in choices if s]:
            no_template += give(program, "template", templates, work, fetch)
            result = ask(program, "measure")
            if result["points"]:
                break
        else:
            missing += no_template
            templates = [i for part in choices[0] for i in part]
        measured = {label(point["image"]) for point in result["points"]}
        lost = [visit for visit in science if measured.isdisjoint(i["obs_id"] for i in visit[0])]
        if spares := [i for _, more in lost for i in more]:
            missing += give(program, "exposure", spares, work, fetch)
            give(program, "template", templates, work, fetch)
            again = ask(program, "measure")
            if len(again["points"]) > len(result["points"]):
                result = again
    ra, dec = result["position"]
    used = {label(name) for point in result["points"] for name in point["templates"]}
    dates = [i["mjd"] for i in templates if i["obs_id"] in used or not used]
    return {
        "photometry": [photometry_point(point, band) for point in result["points"]],
        "left_out": missing + [f"{label(o['image'])}: {o['why']}" for o in result["left_out"]],
        "templates_from": iso_date(min(dates)),
        "templates_to": iso_date(max(dates)),
        "position": {"ra": ra, "dec": dec, "measured": result["detected"]},
        "offset_arcsec": result["offset"] and round(result["offset"], 3),
    }


def label(name: str) -> str:
    return re.sub(r"_(cal\.asdf|(sci|ref)img\.fits)$", "", name)


def photometry_point(point: dict, band: str) -> dict:
    offset = point["zero_point"]
    return {
        "mjd": point["mjd"],
        "filter": band.lower(),
        "flux": point["flux"],
        "fluxerr": point["error"],
        "zp": NJY_ZP,
        # What the templates show at the position, the host included; none under bad pixels.
        "ref_flux": point.get("reference"),
        "ref_fluxerr": point.get("reference_error"),
        "ref_zp": NJY_ZP,
        "obs_id": label(point["image"]),
        # Without enough shared stars the zero point is the image's own, unchecked.
        "zp_stars": point["stars"],
        "zp_offset": None if offset is None else round(offset, 3),
        "templates": [label(name) for name in point["templates"]],
    }


def iso_date(mjd: float) -> str:
    return (date(1858, 11, 17) + timedelta(days=int(mjd))).isoformat()


def measure_bands(ra, dec, chosen: dict, work: Path, cores: int, fetch=None) -> tuple[dict, dict]:
    """({band: its photometry}, {band: why it failed}), measuring a band on each core.

    Bands where the source is too faint to centre on are measured again where the band that
    shows it best found it.
    """
    done, failed = {}, {}
    # The cores left over when there are fewer bands than cores.
    os.environ["RAYON_NUM_THREADS"] = str(max(1, cores // len(chosen)))

    def measure(bands, ra, dec, known=False) -> None:
        with ThreadPoolExecutor(cores) as pool:
            runs = {
                band: pool.submit(
                    measure_band, ra, dec, band, *chosen[band], work / band, known, fetch
                )
                for band in bands
            }
        for band, run in runs.items():
            try:
                done[band] = run.result()
            except Exception as e:  # noqa: BLE001 — one band's failure leaves the others
                failed[band] = str(e)
                done.pop(band, None)

    def best_signal(band: str) -> float:
        points = done[band]["photometry"]
        return max((point["flux"] / point["fluxerr"] for point in points), default=0)

    measure(chosen, ra, dec)
    seen = [band for band, result in done.items() if result["position"]["measured"]]
    if seen:
        position = done[max(seen, key=best_signal)]["position"]
        again = [band for band in done if band not in seen]
        measure(again, position["ra"], position["dec"], known=True)
    return done, failed


def run_from_skyportal_inputs(payload: dict, resource_id: str = "obj", work_dir=".") -> dict:
    ra, dec = source_position(payload)
    if ra is None:
        return {"status": "failure", "message": "No source position in the request"}
    params = parse_params(payload)
    images = find_images(ra, dec, params["bands"])
    chosen, refused = select_images(images, params["start"], params["end"], params["max_visits"])
    if not chosen:
        why = "; ".join(f"{band}: {reason}" for band, reason in refused.items()) or NO_IMAGES
        return {"status": "failure", "message": why}

    cores = int(os.environ.get("OSG_NUM_CPUS", "1"))
    bands, failed = measure_bands(ra, dec, chosen, Path(work_dir).resolve(), cores)
    return report(bands, {**refused, **failed}, "Roman")


def report(bands: dict, failed: dict, telescope: str) -> dict:
    """What SkyPortal gets: the points of all bands, and a sentence about them."""
    photometry = [point for result in bands.values() for point in result.pop("photometry")]
    if not photometry:
        notes = [f"{band}: {why}" for band, why in failed.items()]
        notes += [note for result in bands.values() for note in result["left_out"]]
        return {"status": "failure", "message": "No usable measurement. " + "; ".join(notes)}
    skipped = sum(len(result["left_out"]) for result in bands.values())
    measured = {band for band in bands if any(p["filter"] == band.lower() for p in photometry)}
    first = min(bands[band]["templates_from"] for band in measured)
    last = max(bands[band]["templates_to"] for band in measured)
    message = (
        f"{len(photometry)} {telescope} flux(es) measured against images from {first} to {last}"
    )
    if skipped:
        message += f"; {skipped} exposure(s) left out"
    without = sorted({*bands, *failed} - measured)
    if without:
        message += f"; no result in {', '.join(without)}"
    return {
        "status": "success",
        "message": message,
        "results": {"photometry": photometry, "bands": bands, "failed": failed},
    }
