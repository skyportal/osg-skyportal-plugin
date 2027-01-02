"""
Stage FLARE's external context from BOOM so a FLARE job can run its context block
offline, instead of fetching Gaia/AllWISE/PS1/photo-z live from MAST + NOIRLab Data
Lab on the worker (which silently NaNs every context feature if a node lacks egress
or an archive is down). Runs on the listener at submit time, like oracle_staging.

Opt-in: only runs when ``flare.use_boom_context`` is set in the plugin config.
Without it, nothing is staged and the FLARE job keeps its live-fetch behaviour.

In-pod via the ORM: find the active BOOM broker, read the object's alert aux
(``cross_matches`` + ``host_galaxy``) and map the nearest-source rows into the
contract flare.context.context_features(provided=...) expects:
``{gaia, wise, pos, photoz}``. The point-source rows are passed through with their
native catalogue columns (FLARE computes the features). The host 30" aggregation is
NOT reproducible from BOOM and is left out (FLARE then NaNs that block) pending a
host contract with the FLARE maintainer.

Best-effort: standalone (no SkyPortal/DB), no broker, or no crossmatches -> [], and
the job falls back to live fetch.
"""

from __future__ import annotations

import json
from pathlib import Path

# Must match flare_bridge.CONTEXT_FILE (kept local to avoid importing the bridge).
CONTEXT_FILE = "flare_context.json"
# The BOOM record flare.rare scores; must match flare_bridge.ALERT_FILE.
ALERT_FILE = "flare_alert.json"
SURVEY = "ZTF"

_DB_INITED = False


def _ensure_db() -> None:
    global _DB_INITED
    if _DB_INITED:
        return
    from baselayer.app.env import load_env
    from baselayer.app.models import init_db

    _, app_cfg = load_env()
    init_db(**app_cfg["database"])
    _DB_INITED = True


def _nearest(cross_matches: dict, *keys):
    """The first (nearest) matched row under the first present catalogue key."""
    for k in keys:
        rows = cross_matches.get(k)
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            return rows[0]
    return None


def _photoz(cross_matches: dict) -> dict:
    """z_phot block from the Legacy Survey (LSDR10) or NED, in FLARE's field names."""
    ls = _nearest(cross_matches, "LSDR10", "LS_DR10_PHOTOZ")
    if ls and ls.get("z_phot_median") is not None:
        return {"z_phot": ls.get("z_phot_median"), "z_phot_std": ls.get("z_phot_std")}
    ned = _nearest(cross_matches, "NED")
    if ned and ned.get("z") is not None:
        return {"z_phot": ned.get("z")}
    return {}


AUX_FIELDS = ("prv_candidates", "prv_nondetections", "fp_hists", "cross_matches")


def alert_record(latest: dict, aux: dict) -> dict:
    """The record flare.rare reads, from the newest alert and the aux document."""
    return {
        "candid": latest.get("candid") or latest.get("_id"),
        "candidate": latest.get("candidate") or {},
        "properties": latest.get("properties") or {},
        "prv_candidates": aux.get("prv_candidates") or [],
        "prv_nondetections": aux.get("prv_nondetections") or [],
        "fp_hists": aux.get("fp_hists") or [],
        "cross_matches": aux.get("cross_matches") or {},
    }


def stage_context(cfg: dict, inputs: dict, job_dir: Path, log=print) -> list[Path]:
    """Stage FLARE context from BOOM; return [path] ([] if disabled/unavailable)."""
    if not (cfg.get("flare") or {}).get("use_boom_context"):
        return []  # opt-in; default keeps FLARE's live fetch

    obj = inputs.get("obj") or {}
    obj_id = obj.get("id") or inputs.get("resource_id")
    if not obj_id:
        log("flare staging: no obj id in inputs; nothing staged")
        return []

    job_dir = Path(job_dir)
    try:
        import sqlalchemy as sa

        _ensure_db()
        from baselayer.app.models import DBSession
        from skyportal.broker_apis import boom as boom_api
        from skyportal.models import Broker

        with DBSession() as session:
            broker = session.scalars(
                sa.select(Broker)
                .where(Broker.broker_classname == "BOOMBROKER", Broker.active.is_(True))
                .order_by(Broker.default_alert_search.desc(), Broker.id)
            ).first()
            if broker is None:
                log("flare staging: no active BOOM broker; nothing staged")
                return []

            res = boom_api._request(
                broker,
                "POST",
                "queries/find",
                json={
                    "catalog_name": f"{SURVEY}_alerts_aux",
                    "filter": {"_id": {"$in": [obj_id]}},
                    "projection": {"cross_matches": 1},
                },
            )
            docs = res.get("data") if isinstance(res, dict) else res
            if isinstance(docs, dict):
                docs = docs.get("data", docs)
            doc = (docs or [{}])[0] if isinstance(docs, list) and docs else {}
            cm = doc.get("cross_matches") or {}

            # Point-source blocks: pass the nearest row through with its native
            # catalogue columns; flare.context computes the features (and the
            # separation from the obj ra/dec it already has).
            context = {}
            gaia = _nearest(cm, "Gaia_DR3", "Gaia_EDR3")
            if gaia:
                context["gaia"] = gaia
            wise = _nearest(cm, "AllWISE")  # absent until Caltech ingests it -> live/NaN parity
            if wise:
                context["wise"] = wise
            pos = _nearest(cm, "PS1_DR2", "PS1_DR1")
            if pos:
                context["pos"] = pos
            pz = _photoz(cm)
            if pz:
                context["photoz"] = pz

            if not context:
                log(f"flare staging: no usable BOOM context for {obj_id}; live fetch")
                return []

            out = job_dir / CONTEXT_FILE
            out.write_text(json.dumps(context))
            log(f"flare staging: staged context for {obj_id} ({sorted(context)})")
            return [out]
    except Exception as e:  # noqa: BLE001 — staging is optional; the job runs live
        log(f"flare staging: fetch failed for {obj_id}: {e!r}")
        return []


def stage_alert(cfg: dict, inputs: dict, job_dir: Path, log=print) -> list[Path]:
    """Stage the BOOM record flare.rare scores (latest candidate, alert history,
    non-detections, forced photometry, cross-matches); [] if disabled/unavailable.
    Opt-in via ``flare.use_boom_rare``: the worker cannot reach BOOM."""
    if not (cfg.get("flare") or {}).get("use_boom_rare"):
        return []

    obj = inputs.get("obj") or {}
    obj_id = obj.get("id") or inputs.get("resource_id")
    if not obj_id:
        log("flare staging: no obj id in inputs; no alert record staged")
        return []

    job_dir = Path(job_dir)
    try:
        import sqlalchemy as sa

        _ensure_db()
        from baselayer.app.models import DBSession
        from skyportal.broker_apis import boom as boom_api
        from skyportal.broker_apis.interface import survey_permissions
        from skyportal.models import Broker, Group, Source

        from .oracle_staging import _latest_alert

        with DBSession() as session:
            broker = session.scalars(
                sa.select(Broker)
                .where(Broker.broker_classname == "BOOMBROKER", Broker.active.is_(True))
                .order_by(Broker.default_alert_search.desc(), Broker.id)
            ).first()
            if broker is None:
                log("flare staging: no active BOOM broker; no alert record staged")
                return []

            # Same scope as oracle: only alerts the source's own groups can see.
            groups = (
                session.scalars(
                    sa.select(Group)
                    .join(Source, Source.group_id == Group.id)
                    .where(Source.obj_id == obj_id)
                )
                .unique()
                .all()
            )
            permissions = survey_permissions([s for g in groups for s in g.streams])
            latest = _latest_alert(
                broker.broker_class.query_alerts(
                    broker, session, objectId=obj_id, permissions=permissions
                )
            )
            if latest is None:
                log(f"flare staging: no accessible BOOM alert for {obj_id}; nothing staged")
                return []

            res = boom_api._request(
                broker,
                "POST",
                "queries/find",
                json={
                    "catalog_name": f"{SURVEY}_alerts_aux",
                    "filter": {"_id": {"$in": [obj_id]}},
                    "projection": {k: 1 for k in AUX_FIELDS},
                },
            )
            docs = res.get("data") if isinstance(res, dict) else res
            if isinstance(docs, dict):
                docs = docs.get("data", docs)
            aux = (docs or [{}])[0] if isinstance(docs, list) and docs else {}

            record = alert_record(latest, aux)
            if not record["prv_candidates"]:
                log(f"flare staging: no BOOM alert history for {obj_id}; nothing staged")
                return []
            out = job_dir / ALERT_FILE
            out.write_text(json.dumps(record))
            log(
                f"flare staging: staged alert record for {obj_id} "
                f"({len(record['prv_candidates'])} prv_candidates)"
            )
            return [out]
    except Exception as e:  # noqa: BLE001 — staging is optional; the job runs without it
        log(f"flare staging: alert fetch failed for {obj_id}: {e!r}")
        return []


def stage(cfg: dict, inputs: dict, job_dir: Path, log=print) -> list[Path]:
    """Everything a FLARE job may ship: the context and the alert record."""
    return stage_context(cfg, inputs, job_dir, log=log) + stage_alert(cfg, inputs, job_dir, log=log)
