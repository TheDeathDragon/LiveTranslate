from pathlib import Path

import pytest

import local_mt
import model_manager as mm


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path)
    return tmp_path


def _touch(p: Path, size=10):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * size)


def _nano_paths(root: Path):
    ms_org, ms_name = mm.asr_model_id("funasr", "ms", "funasr-nano-2512").split("/")
    hf_org, hf_name = mm.asr_model_id("funasr", "hf", "funasr-nano-2512").split("/")
    return (root / "modelscope" / ms_org / ms_name,
            root / "huggingface" / "hub" / f"models--{hf_org}--{hf_name}")


def test_duplicate_copy_flagged_and_current_hub_kept(models):
    ms, hf = _nano_paths(models)
    _touch(ms / "model.pt")
    _touch(hf / "blobs" / "a")
    settings = {"asr_engine": "funasr", "funasr_model": "funasr-nano-2512", "hub": "ms"}
    nano = {e["hub"]: e for e in mm.scan_storage(settings) if e["name"] == "Fun-ASR-Nano"}
    assert nano["ms"]["in_use"] and not nano["ms"]["duplicate"]
    assert nano["hf"]["duplicate"] and not nano["hf"]["in_use"]

    settings["hub"] = "hf"
    nano = {e["hub"]: e for e in mm.scan_storage(settings) if e["name"] == "Fun-ASR-Nano"}
    assert nano["ms"]["duplicate"] and nano["hf"]["in_use"]


def test_not_in_use_when_other_engine(models):
    ms, _ = _nano_paths(models)
    _touch(ms / "model.pt")
    entries = mm.scan_storage({"asr_engine": "whisper", "whisper_model_size": "small"})
    assert [e["in_use"] for e in entries if e["name"] == "Fun-ASR-Nano"] == [False]


def test_snapshot_layout_deletes_repo_root(models):
    ms_org, ms_name = mm.asr_model_id("funasr", "ms", "sensevoice-small").split("/")
    snap = models / "modelscope" / "models" / f"{ms_org}--{ms_name}" / "snapshots" / "rev1"
    _touch(snap / "model.pt")
    (entry,) = [e for e in mm.scan_storage({}) if e["name"] == "SenseVoice Small"]
    assert entry["path"] == snap.parent.parent
    mm.delete_storage_entry(entry)
    assert not snap.parent.parent.exists()


def test_delete_refuses_outside_models_dir(models, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    with pytest.raises(ValueError):
        mm.delete_storage_entry({"path": outside})
    assert outside.exists()


def test_local_llm_listed_and_active(models):
    _touch(models / "llm" / "gguf" / "hy" / "m.gguf")
    _touch(models / "llm" / "gguf" / "other" / "m.gguf")
    _touch(models / "llm" / "bin" / "b1-cpu" / "llama-server.exe")
    settings = {"models": [{"name": "a"}, {"name": "l", "local": "hy"}], "active_model": 1}
    llm = {e["key"][1]: e for e in mm.scan_storage(settings) if e["kind"] == "llm"}
    assert llm["hy"]["in_use"] and not llm["other"]["in_use"]
    assert llm["server"]["in_use"]
    settings["active_model"] = 0
    llm = {e["key"][1]: e for e in mm.scan_storage(settings) if e["kind"] == "llm"}
    assert not any(e["in_use"] for e in llm.values())
    mm.delete_storage_entry(llm["other"])
    assert not (models / "llm" / "gguf" / "other").exists()


def test_whisper_turbo_uses_its_own_repo(models, monkeypatch):
    assert "large-v3-turbo" in mm._WHISPER_SIZES
    repo = mm.whisper_repo("large-v3-turbo")
    assert repo == "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
    assert mm.whisper_repo("medium") == "Systran/faster-whisper-medium"
    assert not mm.is_asr_cached("whisper", "large-v3-turbo", "hf")

    snap = models / "huggingface" / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / "r1"
    _touch(snap / "model.bin", 900_000_000 // 1000)
    _touch(snap / "config.json")
    assert not mm.is_asr_cached("whisper", "large-v3-turbo", "hf")
    monkeypatch.setitem(mm._MODEL_SIZE_BYTES, "whisper-large-v3-turbo", 1000)
    assert mm.is_asr_cached("whisper", "large-v3-turbo", "hf")
    assert mm.list_local_faster_whisper_models() == []
    (entry,) = [e for e in mm.scan_storage({"asr_engine": "whisper", "whisper_model_size": "large-v3-turbo"})
                if e["key"] == ("whisper", "large-v3-turbo")]
    assert entry["in_use"] and entry["path"] == snap.parent.parent

    calls = []
    monkeypatch.setattr(mm, "hf_snapshot", lambda repo_id, **kw: calls.append(repo_id))
    monkeypatch.setattr(mm, "ensure_download_truststore", lambda: None)
    mm._download_asr("whisper", "large-v3-turbo", "hf", "none")
    assert calls == [repo]
