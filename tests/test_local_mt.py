import hashlib
import json
import sys
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

import local_mt

HEALTH_SCRIPT = """
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?", 1)[0] == "/health":
            body = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def log_message(self, fmt, *args):
        return

if __name__ == "__main__":
    print("boot", flush=True)
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


@pytest.fixture
def origin():
    state = {"files": {}, "ranges": [], "hits": []}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            state["hits"].append(path)
            state["ranges"].append(self.headers.get("Range"))
            data = state["files"].get(path)
            if data is None:
                body = b"missing"
                self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            start = 0
            end = len(data) - 1
            status = 200
            header = self.headers.get("Range")
            if header:
                spec = header.split("=", 1)[1]
                left, _, right = spec.partition("-")
                start = int(left) if left else 0
                end = int(right) if right else len(data) - 1
                if start >= len(data):
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(data)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                end = min(end, len(data) - 1)
                status = 206
            body = data[start : end + 1]
            self.send_response(status)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(len(body)))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    state["base"] = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        yield state
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_download_resumes_with_range(origin, tmp_path):
    payload = b"abcdefghijklmnopqrstuvwxyz" * 80
    origin["files"]["/file.bin"] = payload
    dest = tmp_path / "file.bin"
    dest.with_name("file.bin.part").write_bytes(payload[:100])

    local_mt.download(
        [origin["base"] + "/file.bin"],
        dest,
        sha256=_sha(payload),
        size=len(payload),
        proxy="none",
        chunk_size=64,
    )

    assert dest.read_bytes() == payload
    assert not dest.with_name("file.bin.part").exists()
    assert "bytes=100-" in origin["ranges"]


def test_download_falls_back_when_first_source_404(origin, tmp_path):
    payload = b"second-source"
    origin["files"]["/ok.bin"] = payload
    dest = tmp_path / "ok.bin"

    local_mt.download(
        [origin["base"] + "/missing.bin", origin["base"] + "/ok.bin"],
        dest,
        sha256=_sha(payload),
        size=len(payload),
        proxy="none",
    )

    assert dest.read_bytes() == payload
    assert origin["hits"] == ["/missing.bin", "/ok.bin"]


def test_download_cancel_leaves_partial(origin, tmp_path):
    origin["files"]["/big.bin"] = b"x" * 400
    dest = tmp_path / "big.bin"
    cancel = threading.Event()

    def progress(done, total, source):
        cancel.set()

    with pytest.raises(local_mt.DownloadCancelled):
        local_mt.download(
            [origin["base"] + "/big.bin"],
            dest,
            size=400,
            progress=progress,
            cancel=cancel,
            proxy="none",
            chunk_size=32,
        )

    assert not dest.exists()
    assert dest.with_name("big.bin.part").is_file()


def test_download_sha256_mismatch(origin, tmp_path):
    origin["files"]["/bad.bin"] = b"hello"
    dest = tmp_path / "bad.bin"

    with pytest.raises(local_mt.ChecksumError):
        local_mt.download(
            [origin["base"] + "/bad.bin"],
            dest,
            sha256="0" * 64,
            size=5,
            proxy="none",
        )

    assert not dest.exists()
    assert not dest.with_name("bad.bin.part").exists()


def test_manifest_roundtrip(origin, tmp_path, monkeypatch):
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")
    blob = _zip_bytes({"llama-server.exe": b"fake-server", "llama.dll": b"dll"})
    weights = b"GGUF-demo-weights"
    origin["files"]["/srv.zip"] = blob
    origin["files"]["/model.gguf"] = weights
    monkeypatch.setattr(
        local_mt,
        "SERVER_VARIANTS",
        {
            "cpu": {
                "asset": "srv.zip",
                "sha256": _sha(blob),
                "size": len(blob),
                "urls": [origin["base"] + "/srv.zip"],
            }
        },
    )
    monkeypatch.setattr(
        local_mt,
        "MODELS",
        {
            "demo": {
                "name": "Demo",
                "filename": "m.gguf",
                "version": "Q4_K_M",
                "sha256": _sha(weights),
                "size": len(weights),
                "urls": [origin["base"] + "/model.gguf"],
            }
        },
    )

    root = tmp_path / "models" / "llm"
    stale = root / "bin" / "b1-cpu" / "llama-server.exe"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    entry = local_mt.install("demo", variant="cpu", proxy="none")
    assert not stale.parent.exists()
    assert (root / "gguf" / "demo" / "m.gguf").read_bytes() == weights
    assert (root / "bin" / f"{local_mt.LLAMA_TAG}-cpu" / "llama-server.exe").read_bytes() == b"fake-server"
    assert entry["id"] == "demo"
    assert entry["sha256"] == _sha(weights)
    assert entry["size"] == len(weights)
    assert entry["files"] == ["gguf/demo/m.gguf"]
    assert entry["installed_at"].endswith("Z")

    items = {item["id"]: item for item in local_mt.installed()}
    assert set(items) == {"demo", local_mt.SERVER_ID}
    server = items[local_mt.SERVER_ID]
    assert server["version"] == local_mt.LLAMA_TAG
    assert server["variant"] == "cpu"
    assert server["sha256"] == _sha(blob)
    assert server["size"] == len(blob)
    assert any(name.endswith("llama-server.exe") for name in server["files"])

    hits = list(origin["hits"])
    again = local_mt.install("demo", variant="cpu", proxy="none")
    assert again["id"] == "demo"
    assert origin["hits"] == hits

    disk = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert disk["items"] == local_mt.installed()


def test_rejects_zip_slip(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../evil.txt", b"nope")

    with pytest.raises(local_mt.DownloadError):
        local_mt._extract_zip(archive, tmp_path / "out")

    assert list(tmp_path.rglob("evil.txt")) == []


def test_model_entry():
    entry = local_mt.model_entry("hy-mt1.5-1.8b", "http://127.0.0.1:9/v1")
    assert entry == {
        "name": "Local HY-MT1.5 1.8B",
        "api_base": "http://127.0.0.1:9/v1",
        "api_key": "local",
        "model": "hy-mt1.5-1.8b",
        "proxy": "none",
        "thinking_style": "off",
        "streaming": True,
        "json_response": False,
        "local": "hy-mt1.5-1.8b",
        "context_turns": 0,
        "system_prompt": local_mt.MODELS["hy-mt1.5-1.8b"]["prompt"],
        "no_system_role": True,
        "overrides": {"temperature": 0.7, "top_p": 0.6},
        "extra_body": {"top_k": 20, "repeat_penalty": 1.05},
    }
    assert "{target_lang}" in entry["system_prompt"]


def test_detect_variant_is_known():
    assert local_mt.detect_variant() in {"vulkan", "cpu"}


def test_local_server_start_stop_and_port(tmp_path, monkeypatch):
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(local_mt, "logs_dir", lambda: tmp_path / "logs")
    script = tmp_path / "health.py"
    script.write_text(HEALTH_SCRIPT, encoding="utf-8")
    seen = {}

    def command(port):
        seen["port"] = port
        return [sys.executable, str(script), str(port)]

    server = local_mt.LocalServer()
    try:
        server.start("demo", port=0, command=command, ready_timeout=5)
        assert seen["port"] > 0
        assert server.base_url == f"http://127.0.0.1:{seen['port']}/v1"
        with httpx.Client(trust_env=False, timeout=2) as client:
            response = client.get(f"http://127.0.0.1:{seen['port']}/health")
        assert response.status_code == 200
        assert "boot" in (tmp_path / "logs" / "llama-server.log").read_text(encoding="utf-8")
        pid = server._proc.pid
        server.start("demo", port=0, command=command, ready_timeout=5)
        assert server._proc.pid == pid
        server.start("other", port=0, command=command, ready_timeout=5)
        assert server._proc.pid != pid
        assert server.running
    finally:
        server.stop()
    assert not server.running


def test_local_server_health_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(local_mt, "logs_dir", lambda: tmp_path / "logs")
    server = local_mt.LocalServer()
    try:
        with pytest.raises(local_mt.ServerError):
            server.start(
                "demo",
                command=lambda port: [sys.executable, "-c", "import time; time.sleep(30)"],
                ready_timeout=1,
            )
        assert not server.running
    finally:
        server.stop()


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def test_older_server_is_used_until_upgrade(tmp_path, monkeypatch):
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")
    bin_dir = tmp_path / "models" / "llm" / "bin"
    for tag in ("b9000", "b12000"):
        exe = bin_dir / f"{tag}-vulkan" / "llama-server.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"")
    assert local_mt._installed_server("vulkan").parent.name == "b12000-vulkan"
    assert local_mt._installed_server("cpu") is None
    current = local_mt._server_dir("vulkan") / "llama-server.exe"
    current.parent.mkdir(parents=True)
    current.write_bytes(b"")
    assert local_mt._installed_server("vulkan") == current


def test_catalog_urls_and_prompts():
    for spec in local_mt.MODELS.values():
        assert all(url.endswith("/" + spec["filename"]) for url in spec["urls"])
        assert len(spec["sha256"]) == 64 and spec["size"] > 0
    entry = local_mt.model_entry("sakura-14b-v2.0", "http://127.0.0.1:9/v1")
    assert entry["no_system_role"] is True
    assert entry["overrides"] == {"temperature": 0.1, "top_p": 0.3}
    assert "extra_body" not in entry


def test_parse_extra_args_and_managed_flags():
    assert local_mt.parse_extra_args(None) == []
    assert local_mt.parse_extra_args("   ") == []
    assert local_mt.parse_extra_args('-ngl 10 -c 4096 --device "Vulkan0"') == [
        "-ngl",
        "10",
        "-c",
        "4096",
        "--device",
        "Vulkan0",
    ]
    with pytest.raises(local_mt.InvalidArgsError) as err:
        local_mt.parse_extra_args('-ngl "unterminated')
    assert err.value.managed_flag is None

    for bad in ("--port 8080", "--port=8080", "--host 0.0.0.0", "-m foo.gguf", "--model=x", "--alias y"):
        with pytest.raises(local_mt.InvalidArgsError) as err:
            local_mt.parse_extra_args(bad)
        assert err.value.managed_flag is not None


def test_vulkan_default_omits_ngl_and_appends_extra_args(tmp_path, monkeypatch):
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(local_mt, "logs_dir", lambda: tmp_path / "logs")
    monkeypatch.setattr(local_mt, "detect_variant", lambda: "vulkan")
    monkeypatch.setattr(local_mt, "MODELS", {"demo": {"filename": "demo.gguf"}})

    exe = local_mt._server_dir("vulkan") / "llama-server.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    model = local_mt._model_path("demo")
    model.parent.mkdir(parents=True)
    model.write_bytes(b"GGUF")

    seen_argvs = []

    class FakeProc:
        pid = 1234

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=None):
            return 0

    def fake_popen(argv, **kwargs):
        seen_argvs.append(list(argv))
        return FakeProc()

    monkeypatch.setattr(local_mt.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local_mt, "_kill_with_parent", lambda proc: None)

    server = local_mt.LocalServer()
    monkeypatch.setattr(server, "_wait_ready", lambda proc, url, timeout: None)
    try:
        server.start("demo")
        assert "-ngl" not in seen_argvs[-1]

        server.start("demo", extra_args="-ngl 10 --threads 6")
        assert seen_argvs[-1][-4:] == ["-ngl", "10", "--threads", "6"]
        assert "-c" in seen_argvs[-1]

        server.start("demo", extra_args="-c 4096 -ngl 10")
        assert seen_argvs[-1].count("-c") == 1
        assert seen_argvs[-1][-4:] == ["-c", "4096", "-ngl", "10"]
    finally:
        server.stop()


def test_local_server_restarts_when_extra_args_change(tmp_path, monkeypatch):
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(local_mt, "logs_dir", lambda: tmp_path / "logs")
    script = tmp_path / "health.py"
    script.write_text(HEALTH_SCRIPT, encoding="utf-8")

    server = local_mt.LocalServer()
    try:
        server.start("demo", extra_args="-ngl 10", command=lambda p: [sys.executable, str(script), str(p)], ready_timeout=5)
        pid1 = server._proc.pid
        server.start("demo", extra_args="-ngl 10", command=lambda p: [sys.executable, str(script), str(p)], ready_timeout=5)
        assert server._proc.pid == pid1
        server.start("demo", extra_args="-ngl 0", command=lambda p: [sys.executable, str(script), str(p)], ready_timeout=5)
        assert server._proc.pid != pid1
    finally:
        server.stop()


def test_local_server_falls_back_to_cpu_on_vulkan_oom(tmp_path, monkeypatch):
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(local_mt, "logs_dir", lambda: tmp_path / "logs")
    monkeypatch.setattr(local_mt, "detect_variant", lambda: "vulkan")
    monkeypatch.setattr(local_mt, "MODELS", {"demo": {"filename": "demo.gguf"}})

    exe = local_mt._server_dir("vulkan") / "llama-server.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    model = local_mt._model_path("demo")
    model.parent.mkdir(parents=True)
    model.write_bytes(b"GGUF")

    spawned = []

    class FakeProc:
        pid = 4321

        def poll(self):
            return None

        def terminate(self):
            return None

        def wait(self, timeout=None):
            return 0

    def fake_popen(argv, **kwargs):
        spawned.append(list(argv))
        return FakeProc()

    monkeypatch.setattr(local_mt.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(local_mt, "_kill_with_parent", lambda proc: None)

    server = local_mt.LocalServer()
    calls = {"n": 0}

    def fake_wait(proc, url, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise local_mt.ServerError("llama-server exited (1): ggml_vulkan: ErrorOutOfDeviceMemory")

    monkeypatch.setattr(server, "_wait_ready", fake_wait)
    try:
        server.start("demo")
        assert len(spawned) == 2
        assert "-ngl" not in spawned[0]
        assert spawned[1][-2:] == ["-ngl", "0"]
    finally:
        server.stop()

    # Explicit -ngl in extra_args must not be silently overridden to -ngl 0.
    spawned.clear()
    calls["n"] = 0
    with pytest.raises(local_mt.ServerError):
        server.start("demo", extra_args="-ngl 20")
    assert len(spawned) == 1
    assert spawned[0][-2:] == ["-ngl", "20"]
