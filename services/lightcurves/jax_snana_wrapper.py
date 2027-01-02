"""
jax-snana wrapper — runs inside the jax-snana runtime image on an OSG worker.

Contract (same as fiesta_wrapper / fleet_wrapper):
- Reads ``inputs.json`` from cwd (staged by HTCondor file transfer).
- Fits the light curve via ``jax_snana_bridge`` (shipped alongside this file).
- Bundles the result as SkyPortal's analysis-callback JSON
  ``{status, message, analysis: {results, model_lightcurve, model_name}}``.
- Optionally PUTs the bundle to ``$OSDF_OUTPUT_URL``; always writes it to stdout
  so the plugin's poller can scrape it.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

try:
    import requests  # only needed for OSDF upload; bare workers may lack it
except ImportError:
    requests = None


def load_inputs(path: Path = Path("inputs.json")) -> dict:
    return json.loads(path.read_text())


def run(inputs: dict) -> dict:
    try:
        from .jax_snana_bridge import run_from_skyportal_inputs
    except ImportError:
        from jax_snana_bridge import run_from_skyportal_inputs  # shipped per-job

    resource_id = (
        inputs.get("resource_id")
        or (inputs.get("analysis_parameters") or {}).get("obj_id")
        or "obj"
    )
    return run_from_skyportal_inputs(inputs, resource_id=resource_id, work_dir=".")


def bundle_for_skyportal(result: dict) -> dict:
    """Pack the bridge output into SkyPortal's analysis-callback schema."""
    if result.get("status") == "failure":
        return {
            "status": "failure",
            "message": result.get("message", "jax-snana fit failed"),
            "analysis": {},
        }
    analysis: dict = {"results": {"format": "json", "data": result.get("results", {})}}
    if result.get("source"):
        analysis["model_name"] = result["source"]  # label the overlay by the fitted model
    if result.get("model_lightcurve"):
        analysis["model_lightcurve"] = result["model_lightcurve"]
    if result.get("posterior_samples"):
        analysis["posterior_samples"] = result["posterior_samples"]  # SkyPortal corner plot
    if result.get("n_detections") is not None:
        analysis["n_detections"] = result["n_detections"]
    return {
        "status": "success",
        "message": result.get("message", "jax-snana fit complete"),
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
    headers = {"Content-Type": "application/json"}
    token = _bearer()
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
