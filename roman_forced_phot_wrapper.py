"""
Roman forced photometry wrapper — runs inside the phrosty image on an OSG worker.

Same contract as roman_slitless_wrapper: ``inputs.json`` in, SkyPortal's
analysis-callback JSON on stdout and optionally in ``$OSDF_OUTPUT_URL``. The
fluxes are in ``analysis.results.data.photometry``.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

from roman_slitless_wrapper import bundle_for_skyportal, load_inputs, upload

# Where the image keeps the STPSF data that normalises the star-built PSF.
IMAGE_STPSF_PATH = "/opt/stpsf-data"


def runtime_env(work: Path) -> None:
    """Writable caches in the sandbox and the math libraries pinned to the slot's cores."""
    for name, folder in {
        "HOME": "home",
        "XDG_CONFIG_HOME": "config",
        "XDG_CACHE_HOME": "cache",
        "MPLCONFIGDIR": "matplotlib",
        "CRDS_PATH": "crds",
    }.items():
        path = work / folder
        path.mkdir(exist_ok=True)
        os.environ[name] = str(path)
    os.environ.setdefault("CRDS_SERVER_URL", "https://roman-crds.stsci.edu")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("STPSF_PATH", IMAGE_STPSF_PATH)
    cpus = os.environ.get("OSG_NUM_CPUS")
    if cpus:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = str(cpus)


def run(inputs: dict) -> dict:
    work = Path.cwd()
    runtime_env(work)
    from roman_forced_phot_bridge import run_from_skyportal_inputs  # shipped per-job

    return run_from_skyportal_inputs(inputs, work_dir=work)


def main() -> int:
    try:
        bundle = bundle_for_skyportal(run(load_inputs()))
    except Exception as e:  # noqa: BLE001 — every failure becomes a SkyPortal "failure"
        bundle = {
            "status": "failure",
            "message": str(e),
            "analysis": {},
            "_traceback": traceback.format_exc()[-2048:],
        }
    print(json.dumps(bundle))
    try:
        upload(bundle)
    except Exception as e:  # noqa: BLE001 — non-fatal; plugin can scrape stdout
        print(f"warning: OSDF upload failed: {e}", file=sys.stderr)
    return 0 if bundle["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
