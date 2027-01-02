"""Smoke + contract tests against `main` using fake htcondor + baselayer shims."""

import json
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import pytest
import tornado.testing

import main


def test_submit_job_round_trips_into_jobs(plugin_cfg, fake_queue):
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url="http://callback/x",
        callback_method="POST",
        inputs={"analysis_parameters": {"arguments": "5"}},
    )
    assert (cid, 0) in main.JOBS
    rec = main.JOBS[(cid, 0)]
    assert rec.analysis_name == "fiesta_osg"
    assert rec.resource_id == "ZTF20abc"
    assert rec.callback_url == "http://callback/x"
    assert any(ad["ClusterId"] == cid for ad in fake_queue)


def test_poll_marks_completed_via_history(plugin_cfg, fake_queue, fake_history):
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id=None,
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    # Pretend the job left the live queue and landed in history.
    fake_queue.clear()
    fake_history.append({"ClusterId": cid, "JobStatus": 4, "CompletionDate": 1700000000})

    main.poll_once(plugin_cfg)
    rec = main.JOBS[(cid, 0)]
    assert rec.status == "completed"
    assert rec.completed_at == 1700000000


def test_poll_posts_callback_with_skyportal_shape(
    plugin_cfg, fake_queue, fake_history, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)  # output files write here
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id="ZTF1",
        callback_url="http://sp/api/obj/x/analysis/1",
        callback_method="POST",
        inputs={},
    )
    (tmp_path / f"job.{cid}.0.out").write_bytes(b"results-from-job\n")
    fake_queue.clear()
    fake_history.append({"ClusterId": cid, "JobStatus": 4, "CompletionDate": 1700000000})

    with patch("main.requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        main.poll_once(plugin_cfg)
        assert mock_post.called
        args, kwargs = mock_post.call_args
        assert args[0] == "http://sp/api/obj/x/analysis/1"
        body = kwargs["json"]
        assert body["status"] == "success"
        # The analysis result is base64'd stdout per the SkyPortal contract.
        assert body["analysis"]["results"]["format"] == "text"
    assert main.JOBS[(cid, 0)].callback_posted is True


def test_poll_marks_held_job_failure_in_callback(plugin_cfg, fake_queue, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id="ZTF1",
        callback_url="http://sp/api/obj/x/analysis/1",
        callback_method="POST",
        inputs={},
    )
    # Live queue says held.
    fake_queue.clear()
    fake_queue.append(
        {"ClusterId": cid, "JobStatus": 5, "HoldReason": "scitoken expired", "HoldReasonCode": 26}
    )
    main.poll_once(plugin_cfg)
    rec = main.JOBS[(cid, 0)]
    assert rec.status == "held"
    assert rec.hold_reason == "scitoken expired"
    # Held isn't terminal — callback shouldn't fire yet.
    assert rec.callback_posted is False


# ---- HTTP layer -----------------------------------------------------------------------------


class _AppTestCase(tornado.testing.AsyncHTTPTestCase):
    def get_app(self):
        cfg = _CONFIG_FOR_HTTP
        return main.build_app(cfg)


# Built once at module import so tornado.testing can pick it up.
_CONFIG_FOR_HTTP = {
    "listener": {"host": "127.0.0.1", "port": 0},
    "htcondor": {
        "collector": None,
        "schedd": None,
        "scitoken_path": "/nonexistent",
        "project_name": "T",
    },
    "defaults": {
        "request_cpus": 1,
        "request_memory": 256,
        "request_disk": 256,
        "max_runtime_seconds": 60,
        "singularity_image": None,
    },
    "poller": {"interval_seconds": 1},
    "caps": {
        "max_concurrent_total": None,
        "max_concurrent_per_analysis": None,
        "max_concurrent_per_resource_per_analysis": 1,
    },
    "osdf": {"output_prefix": None, "read_token_path": None, "write_token_path": None},
    "staging_dir": "staging-test",
    "auth": {"incoming_bearer_token": "secret-test-token"},
    "skyportal": {"base_url": "http://localhost", "api_token": "x"},
}


class TestAnalysisEndpoint(_AppTestCase):
    def test_get_returns_status_active(self):
        r = self.fetch("/analysis/fiesta_osg")
        assert r.code == 200
        body = json.loads(r.body)
        assert body == {"status": "active", "analysis": "fiesta_osg"}

    def test_post_requires_bearer(self):
        r = self.fetch(
            "/analysis/fiesta_osg",
            method="POST",
            body=json.dumps({"inputs": {}, "callback_url": "x", "callback_method": "POST"}),
            headers={},
        )
        assert r.code == 401

    def test_post_rejects_invalid_json(self):
        r = self.fetch(
            "/analysis/fiesta_osg",
            method="POST",
            body=b"not-json",
            headers={"Authorization": "Bearer secret-test-token"},
        )
        assert r.code == 400

    def test_post_requires_keys(self):
        r = self.fetch(
            "/analysis/fiesta_osg",
            method="POST",
            body=json.dumps({"inputs": {}}),
            headers={"Authorization": "Bearer secret-test-token"},
        )
        assert r.code == 400
        assert b"missing required keys" in r.body

    def test_post_happy_path_returns_cluster_id(self):
        r = self.fetch(
            "/analysis/fiesta_osg",
            method="POST",
            body=json.dumps(
                {
                    "inputs": {"analysis_parameters": {"arguments": "5"}},
                    "callback_url": "http://callback/x",
                    "callback_method": "POST",
                    "resource_id": "ZTF1",
                }
            ),
            headers={"Authorization": "Bearer secret-test-token"},
        )
        assert r.code == 200, r.body
        body = json.loads(r.body)
        assert body["status"] == "pending"
        assert isinstance(body["cluster_id"], int)
        assert (body["cluster_id"], 0) in main.JOBS


class TestJobsEndpoint(_AppTestCase):
    def test_status_404_for_unknown(self):
        r = self.fetch("/jobs/999999")
        assert r.code == 404

    def test_list_jobs_empty(self):
        r = self.fetch("/jobs")
        assert r.code == 200
        assert json.loads(r.body) == {"jobs": []}


# ---- schedd-as-DB rehydrate -----------------------------------------------------------------


def test_submit_stamps_skyportal_classads(plugin_cfg, last_submit_desc):
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url="http://sp/api/obj/ZTF20abc/analysis/42",
        callback_method="POST",
        inputs={},
    )
    assert last_submit_desc["+SkyPortalAnalysisName"] == '"fiesta_osg"'
    assert last_submit_desc["+SkyPortalCallback"] == '"http://sp/api/obj/ZTF20abc/analysis/42"'
    assert last_submit_desc["+SkyPortalCallbackMethod"] == '"POST"'
    assert last_submit_desc["+SkyPortalResourceId"] == '"ZTF20abc"'


def test_gpu_params_route_to_gpu_image_and_slots(plugin_cfg, last_submit_desc):
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={
            "analysis_parameters": {
                "request_gpus": 1,
                "singularity_image": "osdf:///ospool/ap41/data/x/fiesta-gpu.sif",
                "gpu_requirements": "(GPUs_GlobalMemoryMb >= 8000)",
            }
        },
    )
    assert last_submit_desc["request_gpus"] == "1"
    assert last_submit_desc["+SingularityImage"] == '"osdf:///ospool/ap41/data/x/fiesta-gpu.sif"'
    assert "GPUs_GlobalMemoryMb >= 8000" in last_submit_desc["requirements"]


def test_require_gpus_constraint_applied(plugin_cfg, last_submit_desc):
    """require_gpus (driver-version pin) is stamped for GPU jobs."""
    main.submit_job(
        plugin_cfg,
        analysis_name="redback_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={
            "analysis_parameters": {
                "request_gpus": 1,
                "require_gpus": "DriverVersion >= 12.0",
            }
        },
    )
    assert last_submit_desc["require_gpus"] == "DriverVersion >= 12.0"


def test_redback_named_wrapper_defaults_to_gpu_image_and_slot(plugin_cfg, last_submit_desc):
    """redback is its own named wrapper: a bare request gets its CVMFS GPU image
    and a default request_gpus/memory, no per-request GPU params needed."""
    main.submit_job(
        plugin_cfg,
        analysis_name="redback_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={"analysis_parameters": {"wrapper": "redback", "backend": "redback"}},
    )
    assert last_submit_desc["request_gpus"] == "1"
    assert last_submit_desc["request_memory"] == "8192MB"
    assert (
        last_submit_desc["+SingularityImage"]
        == '"/cvmfs/singularity.opensciencegrid.org/nsarinastro/redback-jax:gpu"'
    )


def test_redback_wrapper_spec_ships_only_the_redback_bridge():
    """The named redback wrapper reuses the fiesta JAX entrypoint but ships only
    the redback bridge (the redback-jax image has no fiesta)."""
    from pathlib import Path

    name, files = main._wrapper_spec("redback", Path(main.__file__).parent)
    assert name == "fiesta_wrapper.py"
    assert {f.name for f in files} == {"fiesta_wrapper.py", "redback_bridge.py"}


def test_no_gpu_params_stays_cpu_only(plugin_cfg, last_submit_desc):
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    assert "request_gpus" not in last_submit_desc
    assert "require_gpus" not in last_submit_desc


def test_igwn_ap_knobs_applied(plugin_cfg, last_submit_desc):
    """IGWN AP knobs (use_oauth_services / accounting_group / pools) are stamped
    onto the submit desc for submission to an IGWN-credentialed AP."""
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={
            "analysis_parameters": {
                "use_oauth_services": "scitokens",
                "accounting_group": "ligo.dev.o4.burst.allsky.stamp",
                "accounting_group_user": "michael.coughlin",
                "pools": "IGWN,CIT",
            }
        },
    )
    assert last_submit_desc["use_oauth_services"] == "scitokens"
    assert last_submit_desc["accounting_group"] == "ligo.dev.o4.burst.allsky.stamp"
    assert last_submit_desc["accounting_group_user"] == "michael.coughlin"
    assert last_submit_desc["+POOLS"] == '"IGWN,CIT"'


def test_no_igwn_knobs_by_default(plugin_cfg, last_submit_desc):
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    for k in ("use_oauth_services", "accounting_group", "+POOLS"):
        assert k not in last_submit_desc


def test_rehydrate_picks_up_jobs_from_schedd(plugin_cfg, fake_queue):
    # Simulate a restart: pre-populate the schedd as if jobs are still running.
    fake_queue.append(
        {
            "ClusterId": 42,
            "JobStatus": 2,  # running
            "QDate": 1700000000,
            "ProjectName": "Test",
            "SkyPortalAnalysisName": "fiesta_osg",
            "SkyPortalCallback": "http://sp/api/obj/X/analysis/7",
            "SkyPortalCallbackMethod": "POST",
            "SkyPortalResourceId": "ZTF99",
        }
    )
    assert main.JOBS == {}
    n = main.rehydrate_jobs(plugin_cfg)
    assert n == 1
    rec = main.JOBS[(42, 0)]
    assert rec.status == "running"
    assert rec.analysis_name == "fiesta_osg"
    assert rec.callback_url == "http://sp/api/obj/X/analysis/7"
    assert rec.resource_id == "ZTF99"


# ---- caps ----------------------------------------------------------------------------------


def test_check_caps_blocks_global(plugin_cfg, monkeypatch):
    plugin_cfg["caps"] = {"max_concurrent_total": 1}
    main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id="A",
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    reason = main.check_caps(plugin_cfg, "x", "B")
    assert reason and "global cap" in reason


def test_check_caps_blocks_per_analysis(plugin_cfg):
    plugin_cfg["caps"] = {"max_concurrent_per_analysis": 1}
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="A",
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    assert main.check_caps(plugin_cfg, "fiesta_osg", "B") is not None
    assert main.check_caps(plugin_cfg, "different", "B") is None


def test_check_caps_blocks_per_resource(plugin_cfg):
    plugin_cfg["caps"] = {"max_concurrent_per_resource_per_analysis": 1}
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF1",
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    assert main.check_caps(plugin_cfg, "fiesta_osg", "ZTF1") is not None
    assert main.check_caps(plugin_cfg, "fiesta_osg", "ZTF2") is None


def test_check_caps_ignores_completed_jobs(plugin_cfg):
    plugin_cfg["caps"] = {"max_concurrent_total": 1}
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id="A",
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    main.JOBS[(cid, 0)].completed_at = 1.0  # mark terminal
    assert main.check_caps(plugin_cfg, "x", "B") is None


class TestCapHttp(_AppTestCase):
    def get_app(self):
        cfg = dict(_CONFIG_FOR_HTTP)
        cfg["caps"] = {"max_concurrent_per_resource_per_analysis": 1, "max_waiting": 1}
        return main.build_app(cfg)

    def test_waits_then_429_on_per_resource_cap(self):
        body = json.dumps(
            {
                "inputs": {},
                "callback_url": "http://cb",
                "callback_method": "POST",
                "resource_id": "ZTF1",
            }
        )
        headers = {"Authorization": "Bearer secret-test-token"}
        r1 = self.fetch("/analysis/fiesta_osg", method="POST", body=body, headers=headers)
        assert r1.code == 200
        r2 = self.fetch("/analysis/fiesta_osg", method="POST", body=body, headers=headers)
        assert r2.code == 200
        assert "per-resource cap" in json.loads(r2.body)["waiting"]
        r3 = self.fetch("/analysis/fiesta_osg", method="POST", body=body, headers=headers)
        assert r3.code == 429
        assert r3.headers.get("Retry-After") == "60"


# ---- NMMA wrapper bridging -----------------------------------------------------------------


def test_submit_with_wrapper_stages_inputs_and_records_osdf_url(plugin_cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plugin_cfg["osdf"] = {"output_prefix": "https://origin/jobs"}
    plugin_cfg["staging_dir"] = str(tmp_path / "stg")
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF1",
        callback_url="http://cb",
        callback_method="POST",
        inputs={"analysis_parameters": {"use_wrapper": True, "dry_run": True}},
    )
    rec = main.JOBS[(cid, 0)]
    assert rec.osdf_output_url
    assert rec.osdf_output_url.startswith("https://origin/jobs/")
    # inputs.json was staged
    staged = list((tmp_path / "stg").glob("*/inputs.json"))
    assert staged, "expected one staged inputs.json"
    assert "use_wrapper" in staged[0].read_text()


def test_wrapper_supplies_default_image_when_request_omits_it(
    plugin_cfg, last_submit_desc, tmp_path, monkeypatch
):
    # A bare snid trigger must not fall through to the global default image,
    # which lacks the sage binary.
    monkeypatch.chdir(tmp_path)
    plugin_cfg["staging_dir"] = str(tmp_path / "stg")
    main.submit_job(
        plugin_cfg,
        analysis_name="snid_osg",
        resource_id="ZTF1",
        callback_url=None,
        callback_method="POST",
        inputs={"analysis_parameters": {"wrapper": "snid"}},
    )
    assert last_submit_desc["+SingularityImage"] == f'"{main.WRAPPER_DEFAULT_IMAGE["snid"]}"'


def test_batch_supplies_wrapper_default_image(plugin_cfg, last_submit_desc, tmp_path, monkeypatch):
    # The batch path must apply the per-wrapper image too; else a batchable
    # wrapper (snid/flare/...) silently falls to the global default image.
    monkeypatch.chdir(tmp_path)
    plugin_cfg["staging_dir"] = str(tmp_path / "stg")
    main.submit_jobs_batch(
        plugin_cfg,
        [
            {
                "analysis_name": "snid_osg",
                "resource_id": "ZTF1",
                "callback_url": None,
                "callback_method": "POST",
                "inputs": {"analysis_parameters": {"wrapper": "snid"}},
            }
        ],
    )
    assert last_submit_desc["+SingularityImage"] == f'"{main.WRAPPER_DEFAULT_IMAGE["snid"]}"'


def test_batch_ships_correct_wrapper_for_flare(plugin_cfg, last_submit_desc, tmp_path, monkeypatch):
    # A batchable wrapper must run its own entrypoint; flare fell through to the
    # fiesta wrapper (No module named 'fiesta') when the batch dispatch lacked it.
    monkeypatch.chdir(tmp_path)
    plugin_cfg["staging_dir"] = str(tmp_path / "stg")
    main.submit_jobs_batch(
        plugin_cfg,
        [
            {
                "analysis_name": "flare_osg",
                "resource_id": "ZTF1",
                "callback_url": None,
                "callback_method": "POST",
                "inputs": {"analysis_parameters": {"wrapper": "flare"}},
            }
        ],
    )
    assert "flare_wrapper.py" in last_submit_desc["arguments"]
    assert "flare_bridge.py" in last_submit_desc["transfer_input_files"]
    assert "fiesta_wrapper.py" not in last_submit_desc["transfer_input_files"]


def test_aframe_wrapper_stages_files_image_and_model(
    plugin_cfg, last_submit_desc, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    plugin_cfg["staging_dir"] = str(tmp_path / "stg")
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights")
    conf = tmp_path / "c.yaml"
    conf.write_text("sample_rate: 2048")
    plugin_cfg["aframe"] = {"weights": str(weights), "config": str(conf)}
    main.submit_job(
        plugin_cfg,
        analysis_name="aframe_osg",
        resource_id="S190521",
        callback_url=None,
        callback_method="POST",
        inputs={"analysis_parameters": {"wrapper": "aframe", "t_event": 1242442967.4}},
    )
    assert last_submit_desc["+SingularityImage"] == f'"{main.WRAPPER_DEFAULT_IMAGE["aframe"]}"'
    transfer = last_submit_desc["transfer_input_files"]
    for name in ("aframe_wrapper.py", "aframe_bridge.py", "aframe.pt", "aframe_config_bbh.yaml"):
        assert name in transfer, name


def test_explicit_image_overrides_wrapper_default(
    plugin_cfg, last_submit_desc, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    plugin_cfg["staging_dir"] = str(tmp_path / "stg")
    main.submit_job(
        plugin_cfg,
        analysis_name="snid_osg",
        resource_id="ZTF1",
        callback_url=None,
        callback_method="POST",
        inputs={
            "analysis_parameters": {
                "wrapper": "snid",
                "singularity_image": "docker://ghcr.io/fiorenst/snid-sage",
            }
        },
    )
    assert last_submit_desc["+SingularityImage"] == '"docker://ghcr.io/fiorenst/snid-sage"'


def test_build_callback_body_prefers_osdf_bundle(plugin_cfg, monkeypatch):
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id="ZTF1",
        callback_url="http://cb",
        callback_method="POST",
        inputs={},
    )
    rec = main.JOBS[(cid, 0)]
    rec.osdf_output_url = "https://origin/jobs/abc.json"
    rec.status = "completed"

    fake_bundle = {"status": "success", "message": "from wrapper", "analysis": {"x": 1}}

    def fake_fetch(r, cfg):
        return fake_bundle

    monkeypatch.setattr(main, "fetch_osdf_bundle", fake_fetch)
    body = main.build_callback_body(rec, plugin_cfg)
    assert body == fake_bundle


def test_build_callback_body_falls_back_when_no_osdf(plugin_cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id=None,
        callback_url="http://cb",
        callback_method="POST",
        inputs={},
    )
    (tmp_path / f"job.{cid}.0.out").write_bytes(b"hi")
    rec = main.JOBS[(cid, 0)]
    rec.status = "completed"
    body = main.build_callback_body(rec, plugin_cfg)
    assert body["status"] == "success"
    assert body["analysis"]["results"]["format"] == "text"


def test_build_callback_body_parses_wrapper_bundle_from_stdout(plugin_cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id=None,
        callback_url="http://cb",
        callback_method="POST",
        inputs={},
    )
    # Wrapper prints its SkyPortal bundle as the last stdout line (no OSDF).
    wrapper_bundle = {"status": "success", "message": "lnZ=1.23", "analysis": {"results": {"x": 1}}}
    (tmp_path / f"job.{cid}.0.out").write_text("NMMA chatter...\n" + json.dumps(wrapper_bundle))
    rec = main.JOBS[(cid, 0)]
    rec.status = "completed"
    assert main.build_callback_body(rec, plugin_cfg) == wrapper_bundle


def test_submit_desc_is_remote_safe(plugin_cfg, last_submit_desc):
    main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id=None,
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    # Target OSPool Linux/x86_64 (+ x86_64-v3 for the AVX2 torch/jax wheels); don't
    # ship the local executable.
    assert last_submit_desc["requirements"].startswith(
        '(Arch == "X86_64") && (OpSys == "LINUX") && (Microarch >= "x86_64-v3") && '
    )
    assert last_submit_desc["transfer_executable"] == "False"
    # The schedd event log violates OSPool's home-dir policy for remote submit.
    assert "log" not in last_submit_desc
    # Basenames (no logs/ subdir) so spool retrieves them to cwd.
    assert last_submit_desc["output"] == "job.$(ClusterId).$(ProcId).out"
    # Explicit units: bare RequestDisk is KiB in HTCondor.
    assert last_submit_desc["request_disk"].endswith("MB")
    assert last_submit_desc["request_memory"].endswith("MB")


def test_spool_defaults_on_and_is_configurable(plugin_cfg):
    cid = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id=None,
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    assert main.JOBS[(cid, 0)].spooled is True  # htcondor.spool defaults true

    plugin_cfg["htcondor"]["spool"] = False
    cid2 = main.submit_job(
        plugin_cfg,
        analysis_name="x",
        resource_id=None,
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    assert main.JOBS[(cid2, 0)].spooled is False


def test_wrapper_mode_via_config_default(plugin_cfg, last_submit_desc, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plugin_cfg["defaults"]["use_wrapper"] = True
    plugin_cfg["staging_dir"] = str(tmp_path / "stg")
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF1",
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    # Wrapper mode forced by config: ships the wrapper + bridge + inputs.json, runs python3.
    # env resolves python3 via PATH so any image layout works.
    assert last_submit_desc["executable"] == "/usr/bin/env"
    assert last_submit_desc["arguments"] == "python3 fiesta_wrapper.py"
    transfer = last_submit_desc["transfer_input_files"]
    assert "fiesta_wrapper.py" in transfer
    assert "fiesta_bridge.py" in transfer
    assert "initialdir" not in last_submit_desc  # spool owns the sandbox


def test_rehydrate_skips_other_instances_jobs(plugin_cfg, fake_queue, fake_history, monkeypatch):
    monkeypatch.setitem(plugin_cfg, "instance_url", "https://orcus.example")

    def ad(cid, callback):
        return {
            "ClusterId": cid,
            "JobStatus": 4,
            "QDate": 1700000000,
            "CompletionDate": 1700000100,
            "ProjectName": "Test",
            "SkyPortalAnalysisName": "fiesta_osg",
            "SkyPortalCallback": callback,
            "SkyPortalCallbackMethod": "POST",
            "SkyPortalResourceId": "ZTF99",
        }

    fake_queue.append(ad(1, "https://orcus.example/api/webhook/obj_analysis/a"))
    fake_queue.append(ad(2, "https://fritz.example/api/webhook/obj_analysis/b"))
    fake_history.append(ad(3, "https://orcus.example.evil/api/webhook/obj_analysis/c"))
    assert main.rehydrate_jobs(plugin_cfg) == 1
    assert list(main.JOBS) == [(1, 0)]


def test_rehydrate_is_idempotent(plugin_cfg, fake_queue):
    fake_queue.append(
        {
            "ClusterId": 100,
            "JobStatus": 1,
            "QDate": 1700000000,
            "ProjectName": "Test",
            "SkyPortalAnalysisName": "x",
            "SkyPortalCallback": "http://cb",
            "SkyPortalCallbackMethod": "POST",
            "SkyPortalResourceId": "",
        }
    )
    main.rehydrate_jobs(plugin_cfg)
    main.rehydrate_jobs(plugin_cfg)  # should not double-adopt
    assert len(main.JOBS) == 1


def test_ensure_keepalive_disabled_is_noop(plugin_cfg, fake_queue):
    plugin_cfg["htcondor"].pop("keepalive", None)
    main.ensure_keepalive(plugin_cfg)
    assert fake_queue == []


def test_ensure_keepalive_submits_held_marker_job(plugin_cfg, fake_queue, last_submit_desc):
    plugin_cfg["htcondor"]["keepalive"] = True
    try:
        main.ensure_keepalive(plugin_cfg)
        assert last_submit_desc["hold"] == "true"
        assert last_submit_desc["+SkyPortalKeepalive"] == "true"
        assert last_submit_desc["executable"] == "/bin/true"
        assert len(fake_queue) == 1
        # Idempotent: a second call sees the queued job and adds nothing.
        main.ensure_keepalive(plugin_cfg)
        assert len(fake_queue) == 1
    finally:
        plugin_cfg["htcondor"].pop("keepalive", None)


def test_ensure_keepalive_renews_old_job_before_removing_it(plugin_cfg, fake_queue, monkeypatch):
    plugin_cfg["htcondor"]["keepalive"] = True
    old_entered = time.time() - main._KEEPALIVE_RENEW_S - 60
    fake_queue.append(
        {
            "ClusterId": 1,
            "JobStatus": 5,
            "SkyPortalKeepalive": True,
            "EnteredCurrentStatus": old_entered,
        }
    )
    schedd = main.get_schedd(plugin_cfg)
    real_act = schedd.act
    queued_at_removal = []

    def act(action, constraint, reason=None):
        queued_at_removal.append([ad["ClusterId"] for ad in fake_queue])
        real_act(action, constraint, reason=reason)

    schedd.act = act
    monkeypatch.setattr(main, "get_schedd", lambda cfg, ap=None: schedd)
    try:
        main.ensure_keepalive(plugin_cfg)
        assert len(fake_queue) == 1
        new_cluster = fake_queue[0]["ClusterId"]
        assert new_cluster != 1
        assert fake_queue[0]["SkyPortalKeepalive"] == "true"
        assert queued_at_removal == [[1, new_cluster]]
    finally:
        plugin_cfg["htcondor"].pop("keepalive", None)


def test_submit_jobs_batch_one_cluster_many_procs(plugin_cfg, tmp_path, last_submit_desc):
    """A batch submits as one cluster with one proc per request, and each proc's
    JobRecord keeps its own request's callback/resource (no crossed wires)."""
    plugin_cfg["staging_dir"] = str(tmp_path / "staging")
    items = [
        {
            "analysis_name": "fiesta_osg",
            "resource_id": f"OBJ{i}",
            "callback_url": f"http://cb/{i}",
            "callback_method": "POST",
            "inputs": {"analysis_parameters": {}},
        }
        for i in range(3)
    ]
    keys = main.submit_jobs_batch(plugin_cfg, items)

    assert len(keys) == 3
    assert len({c for c, _p in keys}) == 1  # all under one cluster
    assert sorted(p for _c, p in keys) == [0, 1, 2]  # procs 0..2
    for c, p in keys:
        rec = main.JOBS[(c, p)]
        assert rec.proc_id == p
        assert rec.resource_id == f"OBJ{p}"
        assert rec.callback_url == f"http://cb/{p}"
    # The submit carries per-proc macros + the microarch requirement.
    assert last_submit_desc["+SkyPortalResourceId"] == '"$(sp_rid)"'
    assert "Microarch" in last_submit_desc["requirements"]


def test_batch_oracle_ships_all_staged_files(plugin_cfg, tmp_path, last_itemdata, monkeypatch):
    """A batched oracle proc's extra_files carries every staged path (alert metadata
    AND cutout), not just the first -- each as a leading-comma append."""
    from services.classifiers import oracle_staging

    staged = [tmp_path / "oracle_alert.json", tmp_path / "oracle_cutout.fits.gz"]
    for p in staged:
        p.write_text("x")
    monkeypatch.setattr(oracle_staging, "stage_cutout", lambda *a, **k: staged)

    main.submit_jobs_batch(
        plugin_cfg,
        [
            {
                "analysis_name": "oracle_osg",
                "resource_id": "OBJ",
                "inputs": {"analysis_parameters": {"wrapper": "oracle"}},
            }
        ],
    )
    extra = last_itemdata[0]["extra_files"]
    assert extra == "".join("," + str(p) for p in staged)


def test_merge_jax_cache_folds_returned_entries(plugin_cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Shared cache lives outside cwd; a job's returned dir shares its basename.
    shared = tmp_path / "store" / "jax_cache"
    shared.mkdir(parents=True)
    (shared / "old.bin").write_bytes(b"OLD")
    plugin_cfg["jax_cache_dir"] = str(shared)

    returned = tmp_path / "jax_cache"
    (returned / "sub").mkdir(parents=True)
    (returned / "new.bin").write_bytes(b"NEW")
    (returned / "sub" / "k.bin").write_bytes(b"K")
    (returned / "old.bin").write_bytes(b"CLOBBER")  # content-addressed: must not win

    main._merge_jax_cache(plugin_cfg)

    assert (shared / "new.bin").read_bytes() == b"NEW"  # new entry folded in
    assert (shared / "sub" / "k.bin").read_bytes() == b"K"  # nested preserved
    assert (shared / "old.bin").read_bytes() == b"OLD"  # existing not clobbered
    assert not returned.exists()  # returned dir cleared for the next job


def test_merge_jax_cache_noop_without_config(plugin_cfg, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plugin_cfg.pop("jax_cache_dir", None)
    (tmp_path / "jax_cache").mkdir()
    main._merge_jax_cache(plugin_cfg)  # no config -> no-op, no crash
    assert (tmp_path / "jax_cache").exists()


def test_merge_jax_cache_guards_against_self_delete(plugin_cfg, tmp_path, monkeypatch):
    # If the shared dir *is* cwd/<basename>, never merge-into-self and delete it.
    monkeypatch.chdir(tmp_path)
    shared = tmp_path / "jax_cache"
    shared.mkdir()
    (shared / "keep.bin").write_bytes(b"KEEP")
    plugin_cfg["jax_cache_dir"] = str(shared)
    main._merge_jax_cache(plugin_cfg)
    assert (shared / "keep.bin").exists()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


MB = 1024**2
ALMA_DEFAULTS = {"request_disk": 1024, "max_runtime_seconds": 3600}


def test_alma_scratch_never_drops_below_the_default():
    sizing = main.alma_job_sizing(20 * MB, {}, ALMA_DEFAULTS)
    disk_mb = int(sizing.get("request_disk", "1024MB").removesuffix("MB"))
    assert disk_mb >= ALMA_DEFAULTS["request_disk"]


def test_alma_scratch_covers_the_archives_and_their_extraction():
    sizing = main.alma_job_sizing(8020 * MB, {}, ALMA_DEFAULTS)
    disk_mb = int(sizing["request_disk"].removesuffix("MB"))
    # Room for the 8 GB of tarballs plus what they unpack into.
    assert disk_mb > 2 * 8020
    assert int(sizing["+MaxRuntime"]) > ALMA_DEFAULTS["max_runtime_seconds"]


def test_an_explicit_request_wins_over_the_staged_size():
    params = {"request_disk": 4096, "max_runtime_seconds": 600}
    assert main.alma_job_sizing(8020 * MB, params, ALMA_DEFAULTS) == {}


# ---- fiesta physics/surrogate resource + auto-GPU defaults ----------------------------------


def test_fiesta_physics_source_gets_memory_floor(plugin_cfg, last_submit_desc):
    # Unspecified source defaults to the physics surrogate (Bu2025_MLP); it peaks
    # ~5-6 GB, so the memory floor is raised. No CUDA image configured -> stays CPU.
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={},
    )
    assert last_submit_desc["request_memory"] == "6144MB"
    assert "request_gpus" not in last_submit_desc


def test_fiesta_phenomenological_source_unchanged(plugin_cfg, last_submit_desc):
    # Bazin is fast and small on CPU: keeps the generic memory default, no GPU.
    main.submit_job(
        plugin_cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={"analysis_parameters": {"source": "BazinModel"}},
    )
    assert last_submit_desc["request_memory"] == "256MB"
    assert "request_gpus" not in last_submit_desc


def test_fiesta_physics_autoroutes_to_gpu_when_image_configured(plugin_cfg, last_submit_desc):
    import copy

    cfg = copy.deepcopy(plugin_cfg)
    cfg["defaults"]["gpu_singularity_image"] = "osdf:///x/fiesta-gpu.sif"
    main.submit_job(
        cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={"analysis_parameters": {"source": "ArnettModel"}},
    )
    assert last_submit_desc["request_gpus"] == "1"
    assert last_submit_desc["+SingularityImage"] == '"osdf:///x/fiesta-gpu.sif"'
    assert last_submit_desc["request_memory"] == "6144MB"


def test_explicit_request_gpus_zero_keeps_cpu_image(plugin_cfg, last_submit_desc):
    # Forcing CPU on a physics source must not leave the CUDA image stamped.
    import copy

    cfg = copy.deepcopy(plugin_cfg)
    cfg["defaults"]["gpu_singularity_image"] = "osdf:///x/fiesta-gpu.sif"
    cfg["defaults"]["singularity_image"] = "osdf:///x/fiesta-cpu.sif"
    main.submit_job(
        cfg,
        analysis_name="fiesta_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={"analysis_parameters": {"source": "ArnettModel", "request_gpus": 0}},
    )
    assert "request_gpus" not in last_submit_desc
    assert last_submit_desc["+SingularityImage"] == '"osdf:///x/fiesta-cpu.sif"'


def test_named_wrapper_not_affected_by_fiesta_overrides(plugin_cfg, last_submit_desc):
    # oracle is a named wrapper, not the fiesta runtime: no memory/GPU override.
    main.submit_job(
        plugin_cfg,
        analysis_name="oracle_osg",
        resource_id="ZTF20abc",
        callback_url=None,
        callback_method="POST",
        inputs={"analysis_parameters": {"wrapper": "oracle"}},
    )
    assert last_submit_desc["request_memory"] == "256MB"


def test_submit_signature_separates_physics_from_phenomenological(plugin_cfg):
    phys = main._submit_signature(plugin_cfg, {})  # unspecified -> physics
    phen = main._submit_signature(plugin_cfg, {"source": "VillarModel"})
    assert phys != phen


# ---- callback retry on transient 5xx / connection error -------------------------------------


def _rec():
    return main.JobRecord(
        cluster_id=1,
        analysis_name="x",
        resource_id="z",
        callback_url="http://sp/cb",
        callback_method="POST",
        status="completed",
    )


def test_post_callback_retries_5xx_then_succeeds(monkeypatch):
    monkeypatch.setattr(main, "build_callback_body", lambda rec, cfg=None: {"status": "success"})
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    codes = [502, 503, 200]
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append(url)
        from unittest.mock import MagicMock

        r = MagicMock()
        r.status_code = codes[len(calls) - 1]
        return r

    monkeypatch.setattr(main.requests, "post", fake_post)
    assert main.post_callback(_rec()) is True
    assert len(calls) == 3  # two 5xx retries, then the 200


def test_post_callback_gives_up_after_max_on_persistent_5xx(monkeypatch):
    monkeypatch.setattr(main, "build_callback_body", lambda rec, cfg=None: {"status": "success"})
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append(url)
        from unittest.mock import MagicMock

        r = MagicMock()
        r.status_code = 500
        return r

    monkeypatch.setattr(main.requests, "post", fake_post)
    assert main.post_callback(_rec()) is False
    assert len(calls) == main._CALLBACK_ATTEMPTS


def test_post_callback_does_not_retry_4xx(monkeypatch):
    # A 4xx (e.g. the analysis already timed out) is definitive: send once, no retry.
    monkeypatch.setattr(main, "build_callback_body", lambda rec, cfg=None: {"status": "success"})
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    calls = []

    def fake_post(url, json=None, timeout=None):
        calls.append(url)
        from unittest.mock import MagicMock

        r = MagicMock()
        r.status_code = 400
        return r

    monkeypatch.setattr(main.requests, "post", fake_post)
    assert main.post_callback(_rec()) is True
    assert len(calls) == 1


def test_batch_transfer_ships_extra_files_for_fleet(
    plugin_cfg, last_submit_desc, last_itemdata, tmp_path, monkeypatch
):
    """fleet (like oracle/flare) stages a per-proc file; the batch transfer list must
    carry $(extra_files) so the staged host reaches the job -- not only for oracle."""
    from services.classifiers import fleet_staging

    staged = [tmp_path / "fleet_host.json"]
    staged[0].write_text("{}")
    monkeypatch.setattr(fleet_staging, "stage_host", lambda *a, **k: staged)
    main.submit_jobs_batch(
        plugin_cfg,
        [
            {
                "analysis_name": "fleet_osg",
                "resource_id": "OBJ",
                "inputs": {"analysis_parameters": {"wrapper": "fleet"}},
            }
        ],
    )
    assert "$(extra_files)" in last_submit_desc["transfer_input_files"]
    assert last_itemdata[0]["extra_files"] == "," + str(staged[0])


def test_batch_transfer_ships_extra_files_for_survey_sim(
    plugin_cfg, last_submit_desc, last_itemdata, tmp_path, monkeypatch
):
    """survey_sim stages per-proc skymap and observation files onto batch procs too."""
    from services.surveys import survey_sim_staging

    staged = [tmp_path / "survey_sim_skymap.npz", tmp_path / "survey_sim_observations.json"]
    for p in staged:
        p.write_text("{}")
    monkeypatch.setattr(survey_sim_staging, "stage", lambda *a, **k: staged)
    main.submit_jobs_batch(
        plugin_cfg,
        [
            {
                "analysis_name": "survey_sim_osg",
                "resource_id": "2026-12-01T00:00:00",
                "inputs": {
                    "gcn_event": {"dateobs": "2026-12-01T00:00:00"},
                    "analysis_parameters": {"wrapper": "survey_sim"},
                },
            }
        ],
    )
    assert last_submit_desc["+SingularityImage"] == f'"{main.WRAPPER_DEFAULT_IMAGE["survey_sim"]}"'
    assert "$(extra_files)" in last_submit_desc["transfer_input_files"]
    assert last_itemdata[0]["extra_files"] == "," + ",".join(str(p) for p in staged)


_ROMAN_WPY = {"obj": {"id": "2026wpy", "ra": 243.8978, "dec": 57.7320}}


class TestRomanSlitlessEndpoint(_AppTestCase):
    def _post(self, covering):
        from unittest import mock

        from services.imaging import roman_slitless_bridge

        body = {"inputs": _ROMAN_WPY, "callback_url": "http://cb/x", "callback_method": "POST",
                "resource_id": "2026wpy"}  # fmt: skip
        with mock.patch.object(
            roman_slitless_bridge, "covering_exposures", lambda *a, **k: covering
        ):
            return self.fetch(
                "/analysis/roman_slitless_osg",
                method="POST",
                body=json.dumps(body),
                headers={"Authorization": "Bearer secret-test-token"},
            )

    def test_service_name_routes_to_the_wrapper_and_refuses_no_coverage(self):
        from services.imaging import roman_slitless_bridge

        r = self._post([])
        assert r.code == 422
        assert json.loads(r.body) == {
            "error": "insufficient_data",
            "reason": roman_slitless_bridge.NO_COVERAGE,
        }

    def test_covered_source_is_submitted(self):
        r = self._post(["r0102206124001002001_0001_wfi04_prism"])
        assert r.code == 200, r.body
        assert json.loads(r.body)["status"] == "pending"


class TestRomanForcedPhotEndpoint(_AppTestCase):
    def _post(self, images):
        from unittest import mock

        from services.imaging import roman_forced_phot_bridge

        inputs = {**_ROMAN_WPY, "analysis_parameters": {"start_date": "2026-11-01"}}
        body = {"inputs": inputs, "callback_url": "http://cb/x", "callback_method": "POST",
                "resource_id": "2026wpy"}  # fmt: skip
        with mock.patch.object(roman_forced_phot_bridge, "find_images", lambda *a, **k: images):
            return self.fetch(
                "/analysis/roman_forced_phot_osg",
                method="POST",
                body=json.dumps(body),
                headers={"Authorization": "Bearer secret-test-token"},
            )

    def test_a_position_without_images_is_refused(self):
        from services.imaging import roman_forced_phot_bridge

        r = self._post([])
        assert r.code == 422
        assert json.loads(r.body)["reason"] == roman_forced_phot_bridge.NO_IMAGES

    def test_a_coverable_request_is_submitted(self):
        images = [{"obs_id": f"r{m}", "band": "F146", "mjd": m} for m in (61300.0, 61350.0)]
        r = self._post(images)
        assert r.code == 200, r.body
        assert json.loads(r.body)["status"] == "pending"


def test_roman_forced_phot_runs_on_cpus(plugin_cfg, last_submit_desc):
    main.submit_job(
        plugin_cfg,
        analysis_name="roman_forced_phot_osg",
        resource_id="2026wpy",
        callback_url=None,
        callback_method="POST",
        inputs={**_ROMAN_WPY, "analysis_parameters": {"wrapper": "roman_forced_phot"}},
    )
    assert "request_gpus" not in last_submit_desc
    assert last_submit_desc["request_memory"] == "4096MB"
    assert "roman_forced_phot_bridge.py" in last_submit_desc["transfer_input_files"]


@pytest.mark.parametrize("batch", [False, True])
def test_a_restarted_job_avoids_its_last_machines_unless_it_needs_a_gpu(
    plugin_cfg, last_submit_desc, batch
):
    def submitted(gpus):
        item = {
            "analysis_name": "x",
            "resource_id": "2026wpy",
            "callback_url": None,
            "callback_method": "POST",
            "inputs": {"analysis_parameters": {"request_gpus": gpus}},
        }
        if batch:
            main.submit_jobs_batch(plugin_cfg, [item])
        else:
            main.submit_job(plugin_cfg, **item)
        return last_submit_desc

    cpu = submitted(0)
    assert cpu["job_machine_attrs"] == "Machine"
    assert cpu["job_machine_attrs_history_length"] == "4"
    for i in (1, 2, 3):
        assert f"(TARGET.Machine =!= MY.MachineAttrMachine{i})" in cpu["requirements"]
    assert "MachineAttrMachine" not in submitted(1)["requirements"]


@pytest.mark.parametrize("batch", [False, True])
def test_roman_forced_phot_needs_v3_cpus_whatever_the_config(plugin_cfg, last_submit_desc, batch):
    plugin_cfg["defaults"]["cpu_requirements"] = ""

    def requirements(wrapper):
        item = {
            "analysis_name": "x",
            "resource_id": "2026wpy",
            "callback_url": None,
            "callback_method": "POST",
            "inputs": {**_ROMAN_WPY, "analysis_parameters": {"wrapper": wrapper}},
        }
        if batch:
            main.submit_jobs_batch(plugin_cfg, [item])
        else:
            main.submit_job(plugin_cfg, **item)
        return last_submit_desc["requirements"]

    assert '(Microarch >= "x86_64-v3")' in requirements("roman_forced_phot")
    assert "Microarch" not in requirements("roman_slitless")


def test_insufficient_data_reason_checks_redshift_for_redback_and_fiesta():
    phot = (
        "mjd,filter,mag,magerr,flux,fluxerr,limiting_mag\n"
        "61370.5,ztfg,18.8,0.05,110,5,20.5\n"
        "61371.5,ztfr,18.9,0.05,100,5,20.5\n"
    )
    redback_no_z = {
        "resource_id": "ZTF1",
        "inputs": {
            "photometry": phot,
            "redshift": "redshift\n--\n",
            "analysis_parameters": {"backend": "redback"},
        },
    }
    assert "redshift" in (main._insufficient_data_reason(redback_no_z) or "")

    redback_with_z = {
        "resource_id": "ZTF1",
        "inputs": {
            "photometry": phot,
            "redshift": "redshift\n0.1\n",
            "analysis_parameters": {"backend": "redback"},
        },
    }
    assert main._insufficient_data_reason(redback_with_z) is None

    fiesta_req_z = {
        "resource_id": "ZTF1",
        "inputs": {
            "photometry": phot,
            "redshift": "redshift\n--\n",
            "analysis_parameters": {"source": "ArnettModel", "require_redshift": True},
        },
    }
    assert "redshift" in (main._insufficient_data_reason(fiesta_req_z) or "")

    # Phenomenological models don't need a redshift even if require_redshift is passed.
    fiesta_phenom = {
        "resource_id": "ZTF1",
        "inputs": {
            "photometry": phot,
            "redshift": "redshift\n--\n",
            "analysis_parameters": {"source": "BazinModel", "require_redshift": True},
        },
    }
    assert main._insufficient_data_reason(fiesta_phenom) is None


class TestZtfForcedPhotEndpoint(_AppTestCase):
    @pytest.fixture(autouse=True)
    def _setup(self, irsa, monkeypatch, tmp_path, last_submit_desc):
        self.irsa, self.monkeypatch, self.desc, self.logs = irsa, monkeypatch, last_submit_desc, []
        self.staging = tmp_path
        monkeypatch.setitem(_CONFIG_FOR_HTTP, "staging_dir", str(tmp_path))
        monkeypatch.setattr(main, "log", self.logs.append)

    def _post(self, **inputs):
        inputs = {"obj": {"ra": 10.0, "dec": 20.0}, **inputs}
        inputs.setdefault("analysis_parameters", {})["start_date"] = "2026-09-01"
        body = {"inputs": inputs, "callback_url": "http://cb/x", "callback_method": "POST",
                "resource_id": "ZTF1"}  # fmt: skip
        r = self.fetch(
            "/analysis/ztf_forced_phot_osg",
            method="POST",
            body=json.dumps(body),
            headers={"Authorization": "Bearer secret-test-token"},
        )
        if r.code == 200:
            main._SUBMIT_POOL.submit(lambda: None).result()
            deadline = time.time() + 5
            while main._SUBMITTING and time.time() < deadline:
                time.sleep(0.01)
        return r

    def _told(self, r) -> str:
        """Everything this host answered, stored or logged, and what it told the access point."""
        files = [f"{p.name} {p.read_text()}" for p in self.staging.rglob("*") if p.is_file()]
        jobs = self.fetch("/jobs").body.decode()
        return "\n".join([r.body.decode(), *files, *map(str, self.logs), jobs, str(self.desc)])

    def _login(self, password=None):
        return {
            "irsa_username": self.irsa.username,
            "irsa_password": password or self.irsa.password,
        }

    def test_a_position_without_images_is_refused(self):
        from services.imaging import ztf_forced_phot_bridge

        r = self._post()
        assert r.code == 422
        assert json.loads(r.body)["reason"] == ztf_forced_phot_bridge.NO_IMAGES

    def test_a_request_without_a_login_sends_no_session(self):
        self.irsa.exposures = [self.irsa.exposure(61300.0)]
        assert self._post().code == 200
        assert "ztf_forced_phot_bridge.py" in self.desc["transfer_input_files"]
        assert "irsa_session" not in self.desc["transfer_input_files"]
        assert main.JOBS and all(rec.session_file is None for rec in main.JOBS.values())

    def test_only_the_job_gets_the_session_and_nobody_the_password(self):
        # listed only with a login
        self.irsa.exposures = [self.irsa.exposure(61300.0, gid=2)]
        sent, submit = {}, main._commit_submit

        def commit(schedd, sub, spool):
            path = Path(sub.desc["transfer_input_files"].split(",")[-1])
            sent.update(
                cookies=json.loads(path.read_text()), mode=stat.S_IMODE(path.stat().st_mode)
            )
            return submit(schedd, sub, spool)

        self.monkeypatch.setattr(main, "_commit_submit", commit)
        for inputs in (self._login(), {"analysis_parameters": self._login()}):
            sent.clear()
            main.JOBS.clear()
            r = self._post(**inputs)
            assert r.code == 200, r.body
            assert sent == {"cookies": {"JOSSO_SESSIONID": self.irsa.session}, "mode": 0o600}
            told = self._told(r)
            assert "inputs.json" in told
            for secret in (self.irsa.username, self.irsa.password, self.irsa.session):
                assert secret not in told

    def test_a_refused_login_stops_the_request(self):
        self.irsa.exposures = [self.irsa.exposure(61300.0)]
        r = self._post(**self._login("wrong-made-up"))
        assert r.code == 422
        assert json.loads(r.body)["reason"] == "IRSA refused the username and password"
        assert not main.JOBS
        assert "wrong-made-up" not in self._told(r)

    def test_the_configured_login_is_used_without_one_in_the_request(self):
        self.irsa.exposures = [self.irsa.exposure(61300.0, gid=2)]
        login = {"username": self.irsa.username, "password": self.irsa.password}
        self.monkeypatch.setitem(_CONFIG_FOR_HTTP, "irsa", login)
        assert self._post().code == 200
        assert "irsa_session.json" in self.desc["transfer_input_files"]


@pytest.mark.parametrize("wrapper", ["roman_forced_phot", "ztf_forced_phot"])
def test_forced_photometry_runs_with_only_the_files_it_ships(tmp_path, wrapper):
    script, files = main._wrapper_spec(wrapper, Path(main.__file__).parent)
    for file in files:
        shutil.copy(file, tmp_path)
    (tmp_path / "inputs.json").write_text(json.dumps({"analysis_parameters": {}}))
    run = subprocess.run([sys.executable, script], cwd=tmp_path, capture_output=True)
    assert json.loads(run.stdout)["message"] == "No source position in the request"


@pytest.mark.parametrize("spool", [True, False])
def test_the_session_is_deleted_once_the_job_has_it(
    plugin_cfg, fake_queue, monkeypatch, tmp_path, spool
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(plugin_cfg, "staging_dir", str(tmp_path))
    monkeypatch.setitem(plugin_cfg["htcondor"], "spool", spool)
    item = {
        "analysis_name": "ztf_forced_phot_osg",
        "resource_id": "ZTF1",
        "callback_url": None,
        "callback_method": "POST",
        "inputs": {"analysis_parameters": {"wrapper": "ztf_forced_phot"}},
        "irsa_session": {"JOSSO_SESSIONID": "made-up-session"},
    }
    cid = main.submit_job(plugin_cfg, **item)
    sessions = list(tmp_path.glob("*/irsa_session.json"))
    assert len(sessions) == (0 if spool else 1)

    # a restarted plugin knows it from the job's ad
    main.JOBS.clear()
    main.rehydrate_jobs(plugin_cfg)
    fake_queue[-1]["JobStatus"] = 4
    main.poll_once(plugin_cfg)
    assert not list(tmp_path.glob("*/irsa_session.json"))
    # the access point keeps the files of a spooled job while it is in the queue
    assert any(ad["ClusterId"] == cid for ad in fake_queue) != spool


def test_the_session_of_a_job_that_could_not_be_submitted_is_deleted(
    plugin_cfg, monkeypatch, tmp_path
):
    def fail(*a, **k):
        raise RuntimeError("no schedd")

    monkeypatch.setitem(plugin_cfg, "staging_dir", str(tmp_path))
    monkeypatch.setattr(main, "_commit_submit", fail)
    with pytest.raises(RuntimeError):
        main.submit_job(
            plugin_cfg,
            analysis_name="ztf_forced_phot_osg",
            resource_id="ZTF1",
            callback_url=None,
            callback_method="POST",
            inputs={"analysis_parameters": {"wrapper": "ztf_forced_phot"}},
            irsa_session={"JOSSO_SESSIONID": "made-up-session"},
        )
    assert not list(tmp_path.glob("*/irsa_session.json"))


def test_enrich_extinction_populates_mosfit_and_jax_snana_without_overwriting(monkeypatch):
    monkeypatch.setattr(main, "_lookup_obj_ebv", lambda rid: 0.25 if rid == "ZTF1" else None)

    mosfit_in = {"analysis_parameters": {"wrapper": "mosfit"}}
    main._enrich_extinction("mosfit", "ZTF1", mosfit_in)
    assert mosfit_in["analysis_parameters"]["ebv"] == 0.25

    jax_in = {"analysis_parameters": {"wrapper": "jax_snana"}}
    main._enrich_extinction("jax_snana", "ZTF1", jax_in)
    assert jax_in["analysis_parameters"]["mwebv"] == 0.25

    # Explicit value must win over ORM lookup.
    explicit = {"analysis_parameters": {"wrapper": "mosfit", "ebv": 0.05}}
    main._enrich_extinction("mosfit", "ZTF1", explicit)
    assert explicit["analysis_parameters"]["ebv"] == 0.05


def test_insufficient_data_reason_checks_mosfit_require_redshift():
    phot = (
        "mjd,filter,mag,magerr,flux,fluxerr,limiting_mag\n"
        "61370.5,ztfg,18.8,0.05,110,5,20.5\n"
        "61371.5,ztfr,18.9,0.05,100,5,20.5\n"
    )
    no_z = {
        "resource_id": "ZTF1",
        "inputs": {
            "photometry": phot,
            "redshift": "redshift\n--\n",
            "analysis_parameters": {"wrapper": "mosfit", "require_redshift": True},
        },
    }
    assert "redshift" in (main._insufficient_data_reason(no_z) or "")

    with_z = {
        "resource_id": "ZTF1",
        "inputs": {
            "photometry": phot,
            "redshift": "redshift\n0.1\n",
            "analysis_parameters": {"wrapper": "mosfit", "require_redshift": True},
        },
    }
    assert main._insufficient_data_reason(with_z) is None


@pytest.mark.parametrize("wrapper", ["", *sorted(main.WRAPPER_FILES)])
def test_wrapper_spec_files_exist_with_bare_entry_and_unique_basenames(wrapper):
    plugin_dir = Path(main.__file__).parent
    script, files = main._wrapper_spec(wrapper, plugin_dir)
    # HTCondor flattens transfer_input_files into the worker cwd.
    assert Path(script).name == script
    assert all(f.is_file() for f in files)
    basenames = [f.name for f in files]
    assert len(basenames) == len(set(basenames))
    assert script == basenames[0]
