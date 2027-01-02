"""Shared test fixtures: a fake `htcondor` module + the standard plugin config."""

import gzip
import re
import sys
import threading
import time
import types
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

# ---- Fake htcondor module -------------------------------------------------------------------

_FAKE_QUEUE: list[dict] = []
_FAKE_HISTORY: list[dict] = []
_NEXT_CLUSTER_ID = [10000]


class _FakeTxn:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_LAST_SUBMIT_DESC: dict = {}
_LAST_ITEMDATA: list = []


def _strip_classad_quotes(value):
    """Unquote ClassAd-style string literals (e.g. `"foo"` → `foo`)."""
    if isinstance(value, str) and len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    return value


class _FakeSubmit:
    def __init__(self, desc):
        self.desc = dict(desc)
        _LAST_SUBMIT_DESC.clear()
        _LAST_SUBMIT_DESC.update(self.desc)

    def queue(self, _txn, count=1):
        cid = _NEXT_CLUSTER_ID[0]
        _NEXT_CLUSTER_ID[0] += 1
        # JobStatus 1 = idle. Carry SkyPortal* ClassAds onto the queued ad so
        # rehydrate sees the same values it would on a real schedd.
        ad = {
            "ClusterId": cid,
            "JobStatus": 1,
            "QDate": 1700000000,
            "EnteredCurrentStatus": time.time(),
        }
        for k, v in self.desc.items():
            if k.startswith("+SkyPortal"):
                ad[k[1:]] = _strip_classad_quotes(v)
            elif k == "+ProjectName":
                ad["ProjectName"] = _strip_classad_quotes(v)
        _FAKE_QUEUE.append(ad)
        return cid


class _FakeSubmitResult:
    """Stand-in for htcondor2's SubmitResult (cluster + proc count)."""

    def __init__(self, cluster_id, num_procs):
        self._cluster_id = cluster_id
        self._num_procs = num_procs

    def cluster(self):
        return self._cluster_id

    def num_procs(self):
        return self._num_procs


class _FakeSchedd:
    def transaction(self):
        return _FakeTxn()

    def submit(self, sub, count=1, spool=False, itemdata=None):
        # htcondor2 path: one cluster, one proc per itemdata row (or `count`).
        items = list(itemdata) if itemdata is not None else [None] * count
        _LAST_ITEMDATA.clear()
        _LAST_ITEMDATA.extend(items)
        cid = _NEXT_CLUSTER_ID[0]
        _NEXT_CLUSTER_ID[0] += 1
        for proc, _item in enumerate(items):
            ad = {"ClusterId": cid, "ProcId": proc, "JobStatus": 1, "QDate": 1700000000}
            for k, v in sub.desc.items():
                if k.startswith("+SkyPortal"):
                    ad[k[1:]] = _strip_classad_quotes(v)
                elif k == "+ProjectName":
                    ad["ProjectName"] = _strip_classad_quotes(v)
            _FAKE_QUEUE.append(ad)
        return _FakeSubmitResult(cid, len(items))

    def spool(self, _result):
        pass

    def query(self, constraint=None, projection=None):
        return list(_FAKE_QUEUE)

    def history(self, constraint=None, projection=None, match=None):
        # Yield from a copy so we don't expose the mutable backing list.
        return list(_FAKE_HISTORY)

    def act(self, action, constraint, reason=None):
        clusters = {int(c) for c in re.findall(r"ClusterId == (\d+)", constraint)}
        _FAKE_QUEUE[:] = [ad for ad in _FAKE_QUEUE if ad["ClusterId"] not in clusters]


def _install_fake_htcondor():
    mod = types.ModuleType("htcondor")
    mod.Schedd = lambda *a, **k: _FakeSchedd()
    mod.Collector = lambda *a, **k: None
    mod.DaemonTypes = types.SimpleNamespace(Schedd="Schedd")
    mod.JobAction = types.SimpleNamespace(Remove="Remove")
    mod.Submit = _FakeSubmit
    sys.modules["htcondor"] = mod


def _install_fake_baselayer():
    """Shim baselayer so `import main` works in tests without skyportal installed."""
    pkg = types.ModuleType("baselayer")
    app = types.ModuleType("baselayer.app")
    env = types.ModuleType("baselayer.app.env")
    log = types.ModuleType("baselayer.log")

    def load_env():
        return None, _TEST_CONFIG

    def make_log(_name):
        # Quiet by default; tests can capture via capsys if they want.
        return lambda msg: None

    env.load_env = load_env
    log.make_log = make_log

    sys.modules.setdefault("baselayer", pkg)
    sys.modules.setdefault("baselayer.app", app)
    sys.modules["baselayer.app.env"] = env
    sys.modules["baselayer.log"] = log


# ---- Plugin config used by tests ------------------------------------------------------------


class _DottedDict(dict):
    """Dict that supports `cfg["a.b.c"]` and falls back to nested-dict for `cfg[key]`."""

    def __getitem__(self, key):
        if "." in key:
            d = self
            for part in key.split("."):
                d = dict.__getitem__(d, part) if isinstance(d, dict) else d[part]
            return d
        return dict.__getitem__(self, key)


_TEST_CONFIG = _DottedDict(
    {
        "services": {
            "external": {
                "osg": {
                    "params": {
                        "listener": {"host": "127.0.0.1", "port": 17100},
                        "htcondor": {
                            "collector": None,
                            "schedd": None,
                            "scitoken_path": "/nonexistent/token",
                            "project_name": "Test",
                        },
                        "defaults": {
                            "request_cpus": 1,
                            "request_memory": 256,
                            "request_disk": 256,
                            "max_runtime_seconds": 60,
                            "singularity_image": None,
                        },
                        "poller": {"interval_seconds": 0.05},
                        "caps": {
                            "max_concurrent_total": None,
                            "max_concurrent_per_analysis": None,
                            "max_concurrent_per_resource_per_analysis": None,
                        },
                        "osdf": {
                            "output_prefix": None,
                            "read_token_path": None,
                            "write_token_path": None,
                        },
                        "staging_dir": "staging-test",
                        "auth": {"incoming_bearer_token": "secret-test-token"},
                        "skyportal": {
                            "base_url": "http://localhost:5000",
                            "api_token": "fake_api_token",
                        },
                    }
                }
            }
        }
    }
)


# Install shims BEFORE the test session imports main.
_install_fake_baselayer()
_install_fake_htcondor()


@pytest.fixture(autouse=True)
def _isolate_jobs() -> Iterator[None]:
    """Reset the in-memory JOBS dict + fake schedd state between tests."""
    import main

    main.JOBS.clear()
    main._WAITING.clear()
    main._SUBMITTING.clear()
    _FAKE_QUEUE.clear()
    _FAKE_HISTORY.clear()
    yield
    main.JOBS.clear()
    main._WAITING.clear()
    main._SUBMITTING.clear()
    _FAKE_QUEUE.clear()
    _FAKE_HISTORY.clear()


@pytest.fixture
def plugin_cfg() -> dict:
    return _TEST_CONFIG["services.external.osg.params"]


@pytest.fixture
def fake_queue() -> list[dict]:
    return _FAKE_QUEUE


@pytest.fixture
def fake_history() -> list[dict]:
    return _FAKE_HISTORY


@pytest.fixture
def last_submit_desc() -> dict:
    return _LAST_SUBMIT_DESC


@pytest.fixture
def last_itemdata() -> list:
    return _LAST_ITEMDATA


# ---- Fake IRSA ------------------------------------------------------------------------------


class FakeIrsa:
    """What the archive holds and was asked. Images of a program other than 1 are not released
    and are listed and sent only to a logged-in session."""

    username, password = "made-up-name@example.org", "made-up-password"
    session = "made-up-session"
    image = b"SIMPLE  = made-up image"

    def __init__(self):
        self.exposures, self.paths, self.busy, self.redirect = [], [], 0, None
        self.packed = gzip.compress(self.image)

    @staticmethod
    def exposure(mjd, code="zr", half=0.2, gid=1):
        """The list's row for an exposure of (10, 20) that reaches `half` degrees to each side."""
        row = dict(field=504, rcid=60, ccdid=16, qid=1, filtercode=code, seeing=2.0, maglimit=20.5)
        row |= dict(filefracday=f"20260903{int(mjd * 10):06d}", obsjd=mjd + 2400000.5, exptime=30.0)
        row |= dict(ipac_gid=gid, ipac_pub_date="2019-05-08" if gid == 1 else "2999-01-01")
        for i, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)), 1):
            row |= {f"ra{i}": 10.0 + x * half, f"dec{i}": 20.0 + y * half}
        return row

    def answer(self, path, cookies):
        """(status, body, headers) of a GET."""
        self.paths.append(path)
        if self.busy:
            self.busy -= 1
            return 503, b"busy", {}
        if self.redirect:
            return 302, b"", {"Location": self.redirect}
        address = urlsplit(path)
        if "/ibe/data/" in address.path:
            return 200, self.packed, {}
        logged_in = f"JOSSO_SESSIONID={self.session}" in cookies
        rows = [e for e in self.exposures if e["ipac_gid"] == 1 or logged_in]
        if "ipac_gid=2" in parse_qs(address.query)["WHERE"][0]:
            rows = [e for e in rows if e["ipac_gid"] == 2]
        if address.path.endswith("/ref"):
            rows = []
        names = ["in_row_id", *(rows[0] if rows else [])]
        lines = [names, *(["1", *row.values()] for row in rows)]
        return 200, "\n".join(",".join(map(str, line)) for line in lines).encode(), {}

    def log_in(self, form):
        right = (form["josso_username"], form["josso_password"]) == (
            [self.username],
            [self.password],
        )
        return 302, b"", {"Set-Cookie": f"JOSSO_SESSIONID={self.session if right else '-'}; Path=/"}


@pytest.fixture
def irsa(monkeypatch) -> Iterator[FakeIrsa]:
    """An archive on this machine in IRSA's place, whose 503s cost no waiting."""
    from services.imaging import ztf_forced_phot_bridge

    fake = FakeIrsa()

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, headers):
            self.send_response(status)
            for name, value in {**headers, "Content-Length": len(body)}.items():
                self.send_header(name, str(value))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.send(*fake.answer(self.path, self.headers.get("Cookie", "")))

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"])).decode()
            self.send(*fake.log_in(parse_qs(body)))

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(ztf_forced_phot_bridge, "IRSA", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(ztf_forced_phot_bridge.random, "uniform", lambda a, b: 0)
    yield fake
    server.shutdown()
    server.server_close()
