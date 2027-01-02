"""survey-sim wrapper — runs inside the survey-sim container on an OSG worker.

Contract (same as astranet_wrapper / jax_snana_wrapper):
- Pins RAYON_NUM_THREADS to OSG_NUM_CPUS before importing survey_sim so Rayon
  does not oversubscribe the Condor slot and trigger a hold.
- Reads ``inputs.json`` from cwd (staged by HTCondor file transfer).
- Runs ``survey_sim_bridge.run_from_skyportal_inputs``.
- Bundles the result as SkyPortal's analysis-callback JSON
  ``{status, message, analysis: {results, annotations}}``.
- Optionally PUTs the bundle to ``$OSDF_OUTPUT_URL``; always writes it to stdout
  so the plugin's poller can scrape it.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
import urllib.request
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None


def _pin_rayon_threads() -> None:
    cpus = os.environ.get("OSG_NUM_CPUS")
    if cpus:
        os.environ.setdefault("RAYON_NUM_THREADS", str(cpus))


def load_inputs(path: Path = Path("inputs.json")) -> dict:
    return json.loads(path.read_text())


def run(inputs: dict) -> dict:
    _pin_rayon_threads()
    try:
        from .survey_sim_bridge import run_from_skyportal_inputs
    except ImportError:
        from survey_sim_bridge import run_from_skyportal_inputs  # shipped per-job

    resource_id = (
        inputs.get("resource_id")
        or (inputs.get("gcn_event") or {}).get("dateobs")
        or (inputs.get("analysis_parameters") or {}).get("obj_id")
    )
    return run_from_skyportal_inputs(inputs, resource_id=resource_id, workdir=Path("."))


def bundle_for_skyportal(result: dict) -> dict:
    """Pack the bridge output into SkyPortal's analysis-callback schema."""
    if result.get("status") == "failure":
        return {
            "status": "failure",
            "message": result.get("message", "survey-sim failed"),
            "analysis": {},
        }
    analysis: dict = {}
    if result.get("results") is not None:
        analysis["results"] = {"format": "json", "data": result["results"]}
    if result.get("annotations"):
        analysis["annotations"] = result["annotations"]
    return {
        "status": "success",
        "message": result.get("message", "survey-sim complete"),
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
    token = _bearer()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = json.dumps(bundle).encode()
    if requests is not None:
        r = requests.put(output_url, data=body, headers=headers, timeout=300)
        r.raise_for_status()
        return True
    req = urllib.request.Request(output_url, data=body, headers=headers, method="PUT")
    with urllib.request.urlopen(req, timeout=300):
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
