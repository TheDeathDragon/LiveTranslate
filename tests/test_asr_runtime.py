import hashlib
import shutil
import sys
import zipfile

import pytest

import asr_runtime
import local_mt


def _wheel(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    fw_sha, fw_size = _wheel(src / "fw.whl", {"fakefw/__init__.py": "VALUE = 7\n", "fakefw-1.dist-info/METADATA": ""})
    cu_sha, cu_size = _wheel(src / "cu.whl", {
        "nvidia/cublas/bin/cublas64_12.dll": "a",
        "nvidia/cublas/bin/nvblas64_12.dll": "b",
        "nvidia/cublas/include/cublas.h": "c",
    })
    packs = {
        "whisper": {"version": "t1", "marker": "fakefw/__init__.py",
                    "wheels": [("fw.whl", "aa/bb", fw_sha, fw_size, None)]},
        "cuda": {"version": "t1", "marker": "bin/cublas64_12.dll",
                 "wheels": [("cu.whl", "cc/dd", cu_sha, cu_size, ("cublas64_12.dll",))]},
    }
    calls = []

    def fake_download(sources, dest, *, sha256, size, progress, cancel, proxy):
        calls.append(sources)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / dest.name, dest)
        progress(size, size, sources[0])
        return dest

    monkeypatch.setattr(asr_runtime, "PACKS", packs)
    monkeypatch.setattr(asr_runtime, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(asr_runtime, "_activated", set())
    monkeypatch.setattr(asr_runtime, "_dll_dirs", [])
    monkeypatch.setattr(local_mt, "download", fake_download)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PATH", "")
    return calls


def test_install_unpacks_activates_and_cleans_up(runtime):
    seen = []
    asr_runtime.install(["whisper", "cuda"], progress=lambda d, n, _s: seen.append((d, n)), hub="hf")
    assert asr_runtime.installed("whisper") and asr_runtime.installed("cuda")
    root = asr_runtime.runtime_dir()
    assert sorted(p.name for p in (root / "cuda" / "bin").iterdir()) == ["cublas64_12.dll"]
    assert not any((root / "downloads").iterdir())
    assert str(root / "whisper") in sys.path
    import fakefw

    assert fakefw.VALUE == 7
    assert seen[-1][0] == seen[-1][1] == asr_runtime.pack_size("whisper") + asr_runtime.pack_size("cuda")
    assert runtime[0][0].startswith(asr_runtime.PYPI)
    sys.modules.pop("fakefw", None)


def test_version_bump_means_not_installed(runtime, monkeypatch):
    asr_runtime.install(["whisper"], hub="ms")
    assert runtime[0][0].startswith(asr_runtime.PYPI_MIRRORS[0])
    monkeypatch.setitem(asr_runtime.PACKS["whisper"], "version", "t2")
    assert not asr_runtime.installed("whisper")
    asr_runtime.install(["whisper"])
    assert asr_runtime.installed("whisper")


def test_install_refuses_without_disk_space(runtime, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(1, 1, 1))
    with pytest.raises(OSError):
        asr_runtime.install(["whisper"])
    assert not asr_runtime.installed("whisper")


def _gpu(memory_gb, cc=(8, 9)):
    return {"index": 0, "name": "GPU", "memory": memory_gb * 1024 ** 3, "cc": cc}


@pytest.mark.parametrize("info, variant, model, reason", [
    ({"driver": 12080, "gpus": [_gpu(12)]}, "cuda", "large-v3-turbo", None),
    ({"driver": 12080, "gpus": [_gpu(4)]}, "cuda", "medium", None),
    ({"driver": 12080, "gpus": [_gpu(2)]}, "cuda", "small", None),
    ({"driver": 11080, "gpus": [_gpu(12)]}, "cpu", "small", "old_driver"),
    ({"driver": 12080, "gpus": [_gpu(4, (3, 5))]}, "cpu", "small", "old_gpu"),
    ({"driver": 12080, "gpus": []}, "cpu", "small", "no_gpu"),
    (None, "cpu", "small", "no_gpu"),
])
def test_recommend(info, variant, model, reason):
    rec = asr_runtime.recommend(info)
    assert (rec["variant"], rec["model"], rec.get("reason")) == (variant, model, reason)
    if variant == "cuda":
        assert rec["device"] == "cuda:0 (GPU)"


def test_packs_show_in_storage_list(runtime):
    import model_manager

    asr_runtime.install(["whisper", "cuda"])
    entries = [e for e in model_manager.scan_storage({"asr_engine": "whisper", "asr_device": "cpu"}) if e["kind"] == "runtime"]
    assert [(e["key"][1], e["in_use"]) for e in entries] == [("whisper", True), ("cuda", False)]
    sys.modules.pop("fakefw", None)
