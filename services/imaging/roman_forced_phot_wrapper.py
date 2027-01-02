"""
Roman forced photometry wrapper — runs inside the roman-phot image on an OSG worker.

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

try:
    from .roman_slitless_wrapper import bundle_for_skyportal, load_inputs, upload
except ImportError:
    from roman_slitless_wrapper import bundle_for_skyportal, load_inputs, upload  # shipped per-job


def runtime_env(work: Path) -> None:
    """A writable home for astropy."""
    home = work / "home"
    home.mkdir(exist_ok=True)
    os.environ["HOME"] = str(home)


def run(inputs: dict) -> dict:
    work = Path.cwd()
    runtime_env(work)
    try:
        from .roman_forced_phot_bridge import run_from_skyportal_inputs
    except ImportError:
        from roman_forced_phot_bridge import run_from_skyportal_inputs  # shipped per-job

    return run_from_skyportal_inputs(inputs, work_dir=work)


def main(run=run) -> int:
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
