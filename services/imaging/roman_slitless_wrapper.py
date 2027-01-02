"""
roman-slitless wrapper — runs inside the roman-slitless image on an OSG worker.

Contract (same as alma_wrapper):
- Reads ``inputs.json`` from cwd (staged by HTCondor file transfer).
- Extracts the source's Roman prism and grism spectra via ``roman_slitless_bridge``
  (shipped alongside), reading the exposures from MAST.
- Bundles the result as SkyPortal's analysis-callback JSON
  ``{status, message, analysis: {results, plots, annotations}}``; one plot per
  element and visit.
- Optionally PUTs the bundle to ``$OSDF_OUTPUT_URL``; always writes it to stdout
  so the plugin's poller can scrape it.
"""

from __future__ import annotations

import base64
import json
import os
import sys
import traceback
from pathlib import Path

try:
    import requests  # only needed for OSDF upload; bare workers may lack it
except ImportError:
    requests = None

# Where the image bakes the CRDS reference tables the extraction reads.
IMAGE_CRDS_PATH = "/opt/crds"


def runtime_env(work: Path) -> None:
    """Writable caches in the sandbox, and BLAS and Rayon pinned to the slot's cores.

    The CVMFS image is read-only and a sandbox may not apply the image's ENV, so
    these are set here too; values already in the environment win.
    """
    os.environ.setdefault("ROMAN_SLITLESS_CACHE", str(work / "roman_slitless_cache"))
    os.environ.setdefault("MPLCONFIGDIR", str(work / ".matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(work / ".cache"))
    os.environ.setdefault("MPLBACKEND", "Agg")
    if "CRDS_PATH" not in os.environ and Path(IMAGE_CRDS_PATH).is_dir():
        os.environ["CRDS_PATH"] = IMAGE_CRDS_PATH
    cpus = os.environ.get("OSG_NUM_CPUS")
    if cpus:
        for name in ("OMP", "OPENBLAS", "MKL", "RAYON"):
            os.environ.setdefault(f"{name}_NUM_THREADS", str(cpus))


def load_inputs(path: Path = Path("inputs.json")) -> dict:
    return json.loads(path.read_text())


def run(inputs: dict) -> dict:
    runtime_env(Path.cwd())
    try:
        from .roman_slitless_bridge import run_from_skyportal_inputs
    except ImportError:
        from roman_slitless_bridge import run_from_skyportal_inputs  # shipped per-job

    resource_id = inputs.get("resource_id") or (inputs.get("obj") or {}).get("id") or "obj"
    return run_from_skyportal_inputs(inputs, resource_id=resource_id, work_dir=".")


def bundle_for_skyportal(result: dict) -> dict:
    """Pack the bridge output into SkyPortal's analysis-callback schema."""
    if result.get("status") == "failure":
        return {
            "status": "failure",
            "message": result.get("message", "roman-slitless extraction failed"),
            "analysis": {},
        }

    analysis: dict = {}
    if result.get("results") is not None:
        analysis["results"] = {"format": "json", "data": result["results"]}

    plots = []
    for path in result.get("plot_files") or []:
        png = Path(path)
        if png.exists():
            plots.append({"format": "png", "data": base64.b64encode(png.read_bytes()).decode()})
    if plots:
        analysis["plots"] = plots

    if result.get("annotations"):
        analysis["annotations"] = result["annotations"]
    return {
        "status": "success",
        "message": result.get("message", "roman-slitless extraction complete"),
        "analysis": analysis,
    }


def _bearer() -> str | None:
    if "BEARER_TOKEN" in os.environ:
        return os.environ["BEARER_TOKEN"].strip() or None
    token_file = os.environ.get("BEARER_TOKEN_FILE")
    if token_file and os.path.exists(token_file):
        return Path(token_file).read_text().strip()
    return None


def upload(bundle: dict) -> bool:
    output_url = os.environ.get("OSDF_OUTPUT_URL")
    if not output_url:
        return False
    if requests is None:
        print("warning: requests unavailable; skipping OSDF upload", file=sys.stderr)
        return False
    token = _bearer()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    r = requests.put(output_url, data=json.dumps(bundle), headers=headers, timeout=300)
    r.raise_for_status()
    return True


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
