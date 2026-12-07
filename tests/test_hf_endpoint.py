import pytest

import model_manager as mm


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("HF_ENDPOINT", raising=False)


def test_prefers_official_when_reachable():
    assert mm.pick_hf_endpoint(probe=lambda ep, t: True) == "https://huggingface.co"


def test_falls_back_to_mirror():
    seen = []
    ep = mm.pick_hf_endpoint(probe=lambda ep, t: seen.append(ep) or "mirror" in ep)
    assert ep == "https://hf-mirror.com" and seen == list(mm.HF_ENDPOINTS)


def test_env_override(monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://example.org/")
    assert mm.pick_hf_endpoint(probe=lambda *a: pytest.fail("no probe")) == "https://example.org"


def test_snapshot_retries_on_mirror():
    calls = []

    def download(repo_id, endpoint, **kw):
        calls.append(endpoint)
        if "huggingface.co" in endpoint:
            raise ConnectionError("reset")
        return "ok"

    assert mm.hf_snapshot("a/b", probe=lambda *a: True, download=download, cache_dir="x") == "ok"
    assert calls == ["https://huggingface.co", "https://hf-mirror.com"]


def test_snapshot_no_retry_when_already_mirror():
    def download(repo_id, endpoint, **kw):
        raise ConnectionError("down")

    with pytest.raises(ConnectionError):
        mm.hf_snapshot("a/b", probe=lambda ep, t: "mirror" in ep, download=download)
