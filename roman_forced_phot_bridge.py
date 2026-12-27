"""Roman WFI forced photometry of a source: difference imaging with the SN PIT's phrosty.

For each band, two exposures of each visit inside the requested dates are differenced
against the earliest images of the position, and the PSF flux is measured at the source's
position. Only a cutout around the source is used, which fits an ordinary CPU
slot; the whole detector needs a 40 GB GPU. L2 positions and catalogued
positions can disagree, so a source bright enough to centre on is measured
again where it is.

Only the image selection runs on the plugin host, which has no phrosty.
"""

from __future__ import annotations

import copy
import math
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from roman_slitless_bridge import _list, _number, _vertices, source_position

TAP_URL = "https://mast.stsci.edu/vo-tap/api/v0.1/caom/sync"
L2_URL = "https://stpubdata.s3.amazonaws.com/roman/public/{program}/L2/{obs_id}_cal.asdf"
BANDS = ("F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213")

DEFAULT_MAX_VISITS = 6
MAX_TEMPLATES = 2
# Some early images are off in position or calibration; the next visit's are then tried.
MAX_TEMPLATE_VISITS = 3
VISIT_GAP_DAYS = 0.5
# Dithered exposures put the source on different pixels, so one bad pixel does not lose the visit.
EXPOSURES_PER_VISIT = 2
# The kernel fit and the PSF stamps need this much image around the source.
EDGE_MARGIN_DEG = 15 / 3600
NO_IMAGES = "No public Roman image covers this position in the requested dates"


def parse_params(payload: dict) -> dict:
    from astropy.time import Time

    params = payload.get("analysis_parameters") or {}

    def mjd(name, default):
        value = params.get(name)
        return default if value in (None, "") else float(Time(str(value).replace(" ", "T")).mjd)

    asked = [b.upper() for b in _list(params.get("filters"))]
    return {
        "start": mjd("start_date", 0.0),
        # a date alone means through the end of that day
        "end": mjd("end_date", 1e6) + (len(str(params.get("end_date") or "")) == 10),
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


def search(query: str, timeout: float, tries: int):
    """MAST's answer to an ADQL query as a table, asked again after a dropped answer or a 5xx."""
    import io
    import warnings

    import requests
    from astropy.io.votable import parse_single_table

    data = {"LANG": "ADQL", "MAXREC": "500000", "QUERY": query}
    for k in range(tries):
        try:
            answer = requests.post(TAP_URL, data=data, timeout=timeout)
            answer.raise_for_status()
            break
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if k == tries - 1 or (status is not None and status < 500):
                raise
            time.sleep(10 * 2**k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parse_single_table(io.BytesIO(answer.content), verify="ignore").to_table()


def find_images(ra: float, dec: float, bands, timeout: float = 120.0, tries: int = 5) -> list[dict]:
    """Public L2 images holding the position away from their edges, oldest first."""
    # A detector's corners are 0.09 deg from its centre.
    r = 0.12
    cosd = max(math.cos(math.radians(dec)), 1e-3)
    # Naming filters in the query can run it into the service's time limit.
    table = search(
        "SELECT obs_id, filters, t_min, t_exptime, s_region FROM dbo.ObsPointing "
        "WHERE obs_collection = 'ROMAN' AND calib_level = 2 "
        f"AND s_dec BETWEEN {dec - r} AND {dec + r} "
        f"AND s_ra BETWEEN {ra - r / cosd} AND {ra + r / cosd}",
        timeout,
        tries,
    )
    rows = []
    for row in table:
        edge = edge_distance(_vertices(str(row["s_region"])), ra, dec)
        if str(row["filters"]) in bands and edge > EDGE_MARGIN_DEG:
            exptime = float(row["t_exptime"])
            rows.append(
                {
                    "obs_id": str(row["obs_id"]),
                    "band": str(row["filters"]),
                    "mjd": float(row["t_min"]) + exptime / 172800,
                    "exptime": exptime,
                    "edge": edge,
                }
            )
    return sorted(rows, key=lambda row: row["mjd"])


def visits(images: list[dict]) -> list[list[dict]]:
    """Images in time order, split wherever consecutive ones are over VISIT_GAP_DAYS apart."""
    out: list[list[dict]] = []
    for image in images:
        if out and image["mjd"] - out[-1][-1]["mjd"] <= VISIT_GAP_DAYS:
            out[-1].append(image)
        else:
            out.append([image])
    return out


def best(visit: list[dict], n: int) -> list[dict]:
    """The n longest exposures of a visit, those with the source furthest from an edge first.

    Exposures that hold the source at a new place on the detectors go before repeats of one.
    """
    left = sorted(visit, key=lambda i: (-round(i["exptime"]), -i["edge"]))
    chosen, places = [], set()
    while left and len(chosen) < n:
        new = [i for i in left if place(i) not in places]
        image = (new or left)[0]
        left.remove(image)
        places.add(place(image))
        chosen.append(image)
    return sorted(chosen, key=lambda i: i["mjd"])


def place(image: dict) -> tuple:
    """The detector and the distance from its edge, to half an arcsecond."""
    return image["obs_id"].split("_")[-2], round(image["edge"] * 7200)


def select_images(
    images: list[dict], start: float, end: float, max_visits: int
) -> tuple[dict, dict]:
    """({band: (science, templates to try in turn)}, {band: why it has none}).

    Science images come from the newest max_visits visits in [start, end]. Templates come from the
    band's earliest visits, whatever the dates, as those are the likeliest to predate the source.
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
            [i for visit in science for i in best(visit, EXPOSURES_PER_VISIT)],
            [best(visit, MAX_TEMPLATES) for visit in earlier[:MAX_TEMPLATE_VISITS]],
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


# --- On the worker, inside the phrosty image ---------------------------------------------------

CUTOUT = 1024
# phrosty holds every image at once; this many science images keep it under 6 GB.
BATCH = 12
PIXEL_ARCSEC = 0.11
# phrosty reports nJy, whose AB zero point this is.
NJY_ZP = 31.4
PHROSTY_CONFIG = Path("/phrosty/phrosty_config_default.yaml")
PHROSTY_SYSTEM_CONFIG = Path("/phrosty/container_nodb.yaml")
GAUSSIAN_PSF = "      type: gaussian\n      params: {'sigmax': 0.43, 'sigmay': 0.43}\n"
STAR_PSF = "      type: image_epsf\n      params: {}\n"

PSF_OVERSAMPLE = 3
MAX_PSF_STARS = 300
# An exposure whose stars are this far (mag) from those of the others has a bad zero point.
MAX_ZP_OFFSET = 0.1
# Matching a template that shows the same sky scales it as the two calibrations say, to about 5%.
MAX_SCALE_ERROR = 0.2

MIN_CENTRE_SNR = 10.0
# A source farther than this from the given position is a different one.
MAX_OFFSET_ARCSEC = 0.6
# Forcing this close to the source loses under 1% of its flux.
MIN_OFFSET_ARCSEC = 0.02


def file_name(image: dict) -> str:
    return f"{image['obs_id']}_cal.asdf"


def download(image: dict, folder: Path, tries: int = 4) -> Path:
    import urllib.request

    url = L2_URL.format(program=int(image["obs_id"][1:6]), obs_id=image["obs_id"])
    path = folder / file_name(image)
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, path)
            return path
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def cut_out(
    source: Path, target: Path, ra: float, dec: float, size: int = CUTOUT
) -> tuple[str, float]:
    """Write the size x size part of an L2 image nearest the position, its WCS shifted to match.

    snappl multiplies an image by the detector's pixel-area map when it reads it, so the map goes
    into the cutout here and flat_area() stands in for it later. Returns the map's path and the
    image's MJy/sr per DN/s.
    """
    import asdf
    import crds
    import numpy as np
    import roman_datamodels as rdm
    from astropy.modeling.models import Shift

    with rdm.open(source) as dm:
        wcs = copy.deepcopy(dm.meta.wcs)
        ny, nx = dm.data.shape
        x, y = (float(v) for v in wcs.invert(ra, dec, with_bounding_box=False))
        area_path = crds.getreferences(
            dm.get_crds_parameters(), reftypes=["area"], observatory="roman"
        )["area"]
        try:
            np.save(psf_path(target), star_psf(dm, x, y))
        except ValueError as e:
            # phrosty skips an image without a PSF.
            print(f"{target.name}: {e}", file=sys.stderr)
        calibration = float(dm.meta.photometry.conversion_megajanskys)
    x0 = int(np.clip(round(x) - size // 2, 0, nx - size))
    y0 = int(np.clip(round(y) - size // 2, 0, ny - size))
    box = (slice(y0, y0 + size), slice(x0, x0 + size))
    with rdm.open(area_path) as reference:
        area = np.array(reference.data[box])
    wcs.insert_transform(wcs.available_frames[0], Shift(x0) & Shift(y0), after=True)
    wcs.bounding_box = ((-0.5, size - 0.5), (-0.5, size - 0.5))
    with asdf.open(source) as af:
        tree = copy.copy(af.tree)
        roman = tree["roman"]
        for key in list(roman.keys()):
            if getattr(roman[key], "shape", ())[-2:] == (ny, nx):
                piece = np.array(roman[key][(..., *box)])
                roman[key] = piece * area.astype(piece.dtype) if key in ("data", "err") else piece
        roman["meta"]["wcs"] = wcs
        asdf.AsdfFile(tree).write_to(target)
    return area_path, calibration


def psf_path(cutout: Path) -> Path:
    return cutout.with_suffix(".psf.npy")


def on_star_line(image, xs, ys):
    """Which sources are stars: those whose share of light in the core is the most common one."""
    import numpy as np

    yy, xx = np.indices((25, 25)) - 12
    share = np.zeros(len(xs))
    for i, (x, y) in enumerate(zip(xs, ys)):
        ix, iy = round(float(x)), round(float(y))
        r = np.hypot(xx - (x - ix), yy - (y - iy))
        cut = image[iy - 12 : iy + 13, ix - 12 : ix + 13]
        cut = cut - np.median(cut[r > 9.5])
        total = cut[r <= 6].sum()
        share[i] = cut[r <= 1.5].sum() / total if total > 0 else 0.0
    # Galaxies fall below this range, hot pixels above.
    centres = np.arange(0.45, 0.9, 0.005)
    counts = (np.abs(share[:, None] - centres) < 0.03).sum(axis=0)
    return np.abs(share - centres[counts.argmax()]) < 0.05


def star_psf(dm, x: float, y: float):
    """The PSF, PSF_OVERSAMPLE times finer than the pixels, from the stars all over the detector.

    snappl picks its stars by brightness and isolation alone, which in a sparse field takes in
    more galaxies than stars.
    """
    from types import SimpleNamespace

    import numpy as np
    from snappl.psf import ImageEPSF

    class StarPSF(ImageEPSF):
        def _stars(self, data, flags, region_radius):
            image, bad, xs, ys = super()._stars(data, flags, region_radius)
            stars = np.flatnonzero(on_star_line(image, xs, ys))[:MAX_PSF_STARS]
            return image, bad, xs[stars], ys[stars]

    image = SimpleNamespace(
        data=np.array(dm.data, dtype=float),
        flags=np.array(dm.dq),
        band=str(dm.meta.instrument.optical_element),
    )
    psf = StarPSF(
        x=float(round(x)),
        y=float(round(y)),
        image=image,
        band=image.band,
        sca=int(str(dm.meta.instrument.detector)[-2:]),
        oversample_factor=PSF_OVERSAMPLE,
        region_radius=None,
        nstars_max=10 * MAX_PSF_STARS,
        _called_from_get_psf_object=True,
    )
    return psf.oversampled_data


def flat_area(area_path: str, target: Path, size: int = CUTOUT) -> None:
    import asdf
    import numpy as np

    with asdf.open(area_path) as af:
        tree = copy.copy(af.tree)
        tree["roman"]["data"] = np.ones((size, size), dtype=np.float32)
        asdf.AsdfFile(tree).write_to(target)


def run_batches(ra, dec, band, science, templates, work: Path, area: Path) -> list[dict]:
    """run_phrosty on up to BATCH science images at a time, each batch spread over the dates."""
    import shutil

    shutil.rmtree(work / "products", ignore_errors=True)
    n = math.ceil(len(science) / BATCH)
    rows = []
    for k in range(n):
        products = work / "products" / str(k)
        rows += run_phrosty(ra, dec, band, science[k::n], templates, work, area, products)
    return rows


def run_phrosty(
    ra: float, dec: float, band: str, science, templates, work: Path, area: Path, products: Path
) -> list[dict]:
    """phrosty's light-curve rows, one per science and template pair, forced at the position."""
    from astropy.table import Table

    for name in ("temp", "dev"):
        (products / name).mkdir(parents=True)
    system = PHROSTY_SYSTEM_CONFIG.read_text()
    system = system.replace("/temp_dir", str(products / "temp"))
    (work / "system.yaml").write_text(system.replace("/dev_storage", str(products / "dev")))
    config = PHROSTY_CONFIG.read_text()
    if config.count(GAUSSIAN_PSF) != 1:
        raise RuntimeError("phrosty's default PSF setting is not where it was expected")
    (work / "phrosty.yaml").write_text(config.replace(GAUSSIAN_PSF, STAR_PSF))
    for name, images in (("science", science), ("templates", templates)):
        lines = ["path observation_id sca mjd band"]
        lines += [
            f"{file_name(i)} {i['obs_id']} {i['obs_id'][-7:-5]} {i['mjd']} {band}" for i in images
        ]
        (work / f"{name}.csv").write_text("\n".join(lines) + "\n")
    argv = ["--oid", "source", "-oc", "manual", "-r", str(ra), "-d", str(dec), "-b", band]
    argv += ["-ic", "manual_rdm", "--base-path", str(work / "cutouts"), "--backend", "numpy"]
    argv += ["-t", str(work / "templates.csv"), "-s", str(work / "science.csv")]
    argv += ["--photometry-phrosty-nprocs", "1"]
    env = {
        **os.environ,
        "SNPIT_DEFAULT_CONFIG": str(work / "system.yaml"),
        "SNPIT_CONFIG": str(work / "phrosty.yaml"),
    }
    # phrosty keeps its configuration for the life of the process, so each run gets its own.
    done = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(area), *argv],
        env=env,
        cwd=work,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    (work / f"phrosty_{products.name}.log").write_text(done.stdout)
    tables = sorted((products / "dev").rglob("*.pq"))
    if done.returncode or not tables:
        raise RuntimeError(f"phrosty failed: {done.stdout.strip()[-400:]}")
    table = Table.read(tables[0], format="parquet")
    return [{name: row[name] for name in table.colnames} for row in table]


def usable(row: dict) -> bool:
    values = (row["flux"], row["flux_err"], row["mjd"])
    return bool(row["success"]) and all(math.isfinite(v) for v in values) and row["flux_err"] > 0


def measured_offset(rows: list[dict], products: Path, ra: float, dec: float):
    """(east, north) arcsec from the position to the source in its best-detected difference image.

    None when no difference image shows the source well enough to centre on.
    """
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    bright = [r for r in rows if usable(r) and r["flux"] / r["flux_err"] >= MIN_CENTRE_SNR]
    if not bright:
        return None
    best = max(bright, key=lambda r: r["flux"] / r["flux_err"])
    names = [str(best[k]).removesuffix(".asdf") for k in ("sci_name", "templ_name")]
    stamps = [
        path
        for path in products.rglob("stamp_decorr_diff_*")
        if all(name in path.name for name in names)
    ]
    if not stamps:
        return None
    with fits.open(stamps[0]) as hdus:
        hdu = next(h for h in hdus if h.data is not None)
        image, wcs = np.nan_to_num(np.asarray(hdu.data, float)), WCS(hdu.header)
    x, y = (float(v) for v in wcs.world_to_pixel_values(ra, dec))
    found = centroid(image, x, y, MAX_OFFSET_ARCSEC / PIXEL_ARCSEC)
    if found is None:
        return None
    ra1, dec1 = (float(v) for v in wcs.pixel_to_world_values(*found))
    east = ((ra1 - ra + 180) % 360 - 180) * math.cos(math.radians(dec)) * 3600
    return east, (dec1 - dec) * 3600


def centroid(image, x: float, y: float, reach: float):
    """Gaussian centre of the peak within reach pixels of (x, y); None if it ends up farther."""
    import numpy as np
    from scipy.optimize import least_squares

    yy, xx = np.indices(image.shape)
    near = np.hypot(xx - x, yy - y) <= reach
    if not near.any():
        return None
    py, px = np.unravel_index(np.argmax(np.where(near, image, -np.inf)), image.shape)
    core = np.hypot(xx - px, yy - py) <= 2.5
    u, v, flux = xx[core], yy[core], image[core]

    def residual(p):
        return p[0] * np.exp(-((u - p[1]) ** 2 + (v - p[2]) ** 2) / (2 * p[3] ** 2)) + p[4] - flux

    fit = least_squares(
        residual, [flux.max(), px, py, 0.8, 0.0], x_scale=[flux.max(), 1, 1, 1, flux.max()]
    )
    cx, cy = fit.x[1], fit.x[2]
    return (cx, cy) if fit.x[0] > 0 and math.hypot(cx - x, cy - y) <= reach else None


def shows_same_sky(row: dict, calibration: dict[str, float]) -> bool:
    """Whether the kernel and the stars both scale the template as the two calibrations say."""
    expected = calibration[str(row["templ_name"])] / calibration[str(row["sci_name"])]
    ratios = [row["kernel_sum"]]
    # NaN with too few stars to compare.
    if math.isfinite(row["star_ratio"]):
        ratios.append(row["star_ratio"])
    return all(abs(ratio / expected - 1) <= MAX_SCALE_ERROR for ratio in ratios)


def matching(rows: list[dict], calibration: dict[str, float]) -> list[dict]:
    """The usable pairs that show the same sky, from templates that can be trusted.

    A template whose coordinates are wrong can still match an image by chance, so it must match
    at least half of them, and its stars must have been compared in one that it matches.
    """
    pairs = [(r, shows_same_sky(r, calibration)) for r in rows if usable(r)]
    trusted = set()
    for name in {str(r["templ_name"]) for r, _ in pairs}:
        mine = [(r, same) for r, same in pairs if str(r["templ_name"]) == name]
        compared = any(same and math.isfinite(r["star_ratio"]) for r, same in mine)
        if compared and 2 * sum(same for _, same in mine) >= len(mine):
            trusted.add(name)
    return [r for r, same in pairs if same and str(r["templ_name"]) in trusted]


def combine(
    rows: list[dict], band: str, calibration: dict[str, float], no_psf=()
) -> tuple[list[dict], list[str]]:
    """(photometry points, the exposures left out and why).

    The pairs of one science image share its noise, so their fluxes and errors are averaged.
    """
    points, left_out = [], []
    by_image: dict[str, list[dict]] = {}
    matches = matching(rows, calibration)
    for row in rows:
        by_image.setdefault(str(row["sci_name"]), []).append(row)
    for name, pairs in by_image.items():
        measured = [r for r in pairs if usable(r)]
        matched = [r for r in matches if str(r["sci_name"]) == name]
        good = [r for r in matched if abs(r["dzp_star"]) <= MAX_ZP_OFFSET and not r["dq_flag"]]
        label = name.removesuffix("_cal.asdf")
        if not good:
            why = "the subtraction failed"
            if name in no_psf:
                why = "too few stars to measure its PSF"
            elif any(r["dq_flag"] for r in pairs):
                why = "bad pixels under the source"
            elif matched:
                why = "its stars disagree with the zero point"
            elif measured:
                why = "no earlier image matches it"
            left_out.append(f"{label}: {why}")
            continue
        n = len(good)
        points.append(
            {
                "mjd": float(good[0]["mjd"]),
                "filter": band.lower(),
                "flux": float(sum(r["flux"] for r in good) / n),
                "fluxerr": float(sum(r["flux_err"] for r in good) / n),
                "zp": NJY_ZP,
                "obs_id": label,
                # Without matched stars the zero point is the image's own, unchecked.
                "zp_stars": int(good[0]["n_zp_stars"]),
                "zp_offset": round(float(good[0]["dzp_star"]), 3),
                "templates": [str(r["templ_name"]).removesuffix("_cal.asdf") for r in good],
            }
        )
    return sorted(points, key=lambda p: p["mjd"]), left_out


def cut_out_all(images, ra: float, dec: float, work: Path, area: Path) -> dict[str, float]:
    """Download and cut out every image, returning their calibrations by file name."""
    calibration = {}
    for image in images:
        name = file_name(image)
        try:
            full = download(image, work)
            area_path, calibration[name] = cut_out(full, work / "cutouts" / name, ra, dec)
            full.unlink()
            if not area.exists():
                flat_area(area_path, area)
        except Exception as e:
            # Some exceptions, HTTPError among them, cannot be handed between processes.
            raise RuntimeError(f"{name}: {type(e).__name__}: {e}") from None
    return calibration


def prepare(images, ra: float, dec: float, work: Path, area: Path) -> dict[str, float]:
    """cut_out_all in a process of its own, which gives back the 1.5 GB that making PSFs takes."""
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("fork")) as pool:
        return pool.submit(cut_out_all, images, ra, dec, work, area).result()


def measure_band(ra, dec, band, science, choices, work: Path) -> dict:
    """Photometry of one band against the first of the template choices that matches the sky.

    The flux is forced a second time where the source is, if that differs.
    """
    (work / "cutouts").mkdir(parents=True, exist_ok=True)
    area = work / "area.asdf"
    calibration = prepare(science, ra, dec, work, area)
    for templates in choices:
        try:
            calibration |= prepare(templates, ra, dec, work, area)
            rows = run_batches(ra, dec, band, science, templates, work, area)
        except RuntimeError:
            if templates is choices[-1]:
                raise
            continue
        matched = matching(rows, calibration)
        if matched:
            break
    offset = measured_offset(matched, work / "products", ra, dec)
    if offset is not None and math.hypot(*offset) > MIN_OFFSET_ARCSEC:
        ra += offset[0] / 3600 / math.cos(math.radians(dec))
        dec += offset[1] / 3600
        rows = run_batches(ra, dec, band, science, templates, work, area)
    no_psf = {
        file_name(i) for i in science if not psf_path(work / "cutouts" / file_name(i)).exists()
    }
    points, left_out = combine(rows, band, calibration, no_psf)
    return {
        "photometry": points,
        "left_out": left_out,
        "templates_from": iso_date(templates[0]["mjd"]),
        "position": {"ra": ra, "dec": dec, "measured": offset is not None},
        "offset_arcsec": None if offset is None else round(math.hypot(*offset), 3),
    }


def iso_date(mjd: float) -> str:
    return (date(1858, 11, 17) + timedelta(days=int(mjd))).isoformat()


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

    photometry, bands, failed = [], {}, dict(refused)
    root = Path(work_dir).resolve()
    for band, (science, choices) in chosen.items():
        try:
            result = measure_band(ra, dec, band, science, choices, root / band)
        except Exception as e:  # noqa: BLE001 — one band's failure leaves the others
            failed[band] = str(e)
            continue
        photometry += result.pop("photometry")
        bands[band] = result
        if result["position"]["measured"]:
            ra, dec = result["position"]["ra"], result["position"]["dec"]
    if not photometry:
        notes = [f"{band}: {why}" for band, why in failed.items()]
        notes += [note for result in bands.values() for note in result["left_out"]]
        return {"status": "failure", "message": "No usable measurement. " + "; ".join(notes)}
    skipped = sum(len(result["left_out"]) for result in bands.values())
    measured = {point["filter"].upper() for point in photometry}
    against = [f"{bands[band]['templates_from']} ({band})" for band in sorted(measured)]
    message = f"{len(photometry)} Roman flux(es) measured against images from {', '.join(against)}"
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


def _phrosty_process(area: str, argv: list[str]) -> None:
    """phrosty's command line, given the pixel-area map and PSFs that go with the cutouts."""
    import numpy as np
    import snappl.image
    from snappl.psf import PSF, Sampling_OversampledImagePSF

    snappl.image.crds.getreferences = lambda *a, **k: {"area": area}
    make = PSF.get_psf_object

    def saved_psf(kind, **kwargs):
        if kind != "image_epsf":
            return make(kind, **kwargs)
        return Sampling_OversampledImagePSF(
            x=kwargs["x"],
            y=kwargs["y"],
            oversample_factor=PSF_OVERSAMPLE,
            data=np.load(psf_path(Path(kwargs["image"].path))),
            _called_from_get_psf_object=True,
        )

    PSF.get_psf_object = saved_psf
    import phrosty.pipeline

    sys.argv = ["phrosty", *argv]
    phrosty.pipeline.main()


if __name__ == "__main__":
    _phrosty_process(sys.argv[1], sys.argv[2:])
