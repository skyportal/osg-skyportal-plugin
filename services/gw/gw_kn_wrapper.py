"""Joint GW + kilonova wrapper — runs inside the gw-kn GPU image on an OSG worker.

Contract (matching fiesta_wrapper / pygrb_wrapper):
- Reads ``inputs.json`` from cwd (staged by HTCondor file transfer).
- Runs ``gw_kn_bridge`` (shipped alongside) or returns a stub when ``dry_run`` is set.
- Bundles the result as SkyPortal's analysis-callback JSON
  ``{status, message, analysis: {model_name, results, model_lightcurve, posterior_samples}}``.
- Optionally PUTs the bundle to ``$OSDF_OUTPUT_URL``; always writes it to stdout.
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

try:
    import requests
except ImportError:
    requests = None

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(Path.cwd() / ".jax_cache"))
os.environ.setdefault("JAX_PLATFORMS", "")


def _limit_cpu_affinity() -> None:
    """Pin process affinity to request_cpus before JAX initializes its threadpool."""
    n = os.environ.get("OSG_NUM_CPUS")
    if not n or not hasattr(os, "sched_setaffinity"):
        return
    try:
        keep = sorted(os.sched_getaffinity(0))[: max(1, int(n))]
        if keep:
            os.sched_setaffinity(0, set(keep))
    except (ValueError, OSError):
        pass


_limit_cpu_affinity()


def load_inputs(path: Path = Path("inputs.json")) -> dict[str, Any]:
    return json.loads(path.read_text())


def _materialize_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    for key in ("photometry", "redshift"):
        val = inputs.get(key)
        if isinstance(val, str) and "\n" in val:
            path = Path(f"{key}.csv")
            path.write_text(val)
            inputs[key] = str(path)
    candidates = inputs.get("candidates")
    if isinstance(candidates, list):
        for idx, cand in enumerate(candidates):
            if not isinstance(cand, dict):
                continue
            rid = str(cand.get("resource_id") or f"cand_{idx}")
            for key in ("photometry", "redshift"):
                val = cand.get(key)
                if isinstance(val, str) and "\n" in val:
                    path = Path(f"{rid}_{key}.csv")
                    path.write_text(val)
                    cand[key] = str(path)
    return inputs


def run(inputs: dict[str, Any]) -> dict[str, Any]:
    params = inputs.get("analysis_parameters") or {}
    dry_run = str(params.get("dry_run", "")).strip().lower() in ("true", "1", "yes", "t")
    candidates = inputs.get("candidates")
    if dry_run:
        if isinstance(candidates, list) and candidates:
            ranked = [
                {
                    "resource_id": str(c.get("resource_id") or f"cand_{i}"),
                    "status": "success",
                    "log_bayes_factor_assoc": round(2.0 - 0.5 * i, 3),
                }
                for i, c in enumerate(candidates)
            ]
            return {
                "status": "success",
                "message": f"gw_kn batch dry-run complete ({len(ranked)} candidates)",
                "source": f"gw_kn_{params.get('source', 'Bu2026_MLP')}",
                "log_bayes_factor": ranked[0]["log_bayes_factor_assoc"],
                "ranked_candidates": ranked,
                "_stub": True,
            }
        return {
            "status": "success",
            "message": "gw_kn dry-run complete",
            "source": f"gw_kn_{params.get('source', 'Bu2026_MLP')}",
            "log_bayes_factor": 1.23,
            "_stub": True,
        }

    try:
        from .gw_kn_bridge import run_batch_from_skyportal_inputs, run_from_skyportal_inputs
    except ImportError:
        from gw_kn_bridge import (  # shipped per-job
            run_batch_from_skyportal_inputs,
            run_from_skyportal_inputs,
        )

    inputs = _materialize_inputs(inputs)
    if isinstance(candidates, list) and candidates:
        return run_batch_from_skyportal_inputs(inputs)
    resource_id = inputs.get("resource_id", "obj")
    return run_from_skyportal_inputs(inputs, resource_id=resource_id)


def bundle_for_skyportal(result: dict[str, Any]) -> dict[str, Any]:
    if result.get("status") == "failure":
        return {
            "status": "failure",
            "message": result.get("message", "gw_kn fit failed"),
            "analysis": {},
        }

    analysis: dict[str, Any] = {"model_name": result.get("source", "gw_kn")}
    result_file = result.get("json_result_file")
    if result_file and Path(result_file).exists():
        analysis["results"] = {"format": "json", "data": json.loads(Path(result_file).read_text())}
    elif result.get("_stub"):
        analysis["results"] = {"format": "json", "data": result}
    if result.get("model_lightcurve"):
        analysis["model_lightcurve"] = result["model_lightcurve"]
    if result.get("posterior_samples"):
        analysis["posterior_samples"] = result["posterior_samples"]
    if result.get("n_detections") is not None:
        analysis["n_detections"] = result["n_detections"]

    return {
        "status": "success",
        "message": result.get("message", "gw_kn fit complete"),
        "analysis": analysis,
    }


def _bearer() -> str | None:
    if "BEARER_TOKEN" in os.environ:
        return os.environ["BEARER_TOKEN"].strip() or None
    token_file = os.environ.get("BEARER_TOKEN_FILE")
    if token_file and os.path.exists(token_file):
        return Path(token_file).read_text().strip()
    return None


def upload(bundle: dict[str, Any]) -> bool:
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


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if "--prewarm-cache" in args:
        import argparse

        p = argparse.ArgumentParser(description="Pre-warm JAX compilation cache for gw_kn GPU jobs")
        p.add_argument("--prewarm-cache", required=True, help="Target JAX_COMPILATION_CACHE_DIR")
        p.add_argument("--source", default="Bu2026_MLP")
        p.add_argument("--surrogate-dir", default=None)
        p.add_argument("--filters", default="ps1::g,ps1::r,ps1::i,ps1::z")
        p.add_argument("--coupling", choices=("extrinsic", "coupled"), default="extrinsic")
        p.add_argument("--n-live", type=int, default=1024)
        p.add_argument("--n-delete", type=int, default=512)
        ns = p.parse_args(args)
        os.environ["JAX_COMPILATION_CACHE_DIR"] = str(Path(ns.prewarm_cache).resolve())
        try:
            from .gw_kn_bridge import prewarm_jax_cache
        except ImportError:
            from gw_kn_bridge import prewarm_jax_cache  # shipped per-job

        out = prewarm_jax_cache(
            ns.prewarm_cache,
            source=ns.source,
            surrogate_dir=ns.surrogate_dir,
            filters=[f.strip() for f in ns.filters.split(",") if f.strip()],
            coupling=ns.coupling,
            n_live=ns.n_live,
            n_delete=ns.n_delete,
        )
        print(json.dumps({"status": "success", "jax_cache_dir": str(out)}))
        return 0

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
