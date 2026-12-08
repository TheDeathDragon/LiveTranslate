import model_manager
from model_manager import choose_fallback_asr_engine, suggest_fallback_asr_engine


def test_cached_sherpa_is_the_first_fallback():
    patch = choose_fallback_asr_engine(
        "funasr",
        {
            "sherpa": True,
            "funasr": False,
            "whisper": True,
            "anime-whisper": False,
            "remote-whisper": True,
        },
    )

    assert patch == {"asr_engine": "sherpa"}


def test_missing_model_download_failure_falls_back_to_cached_engine():
    patch = choose_fallback_asr_engine(
        "funasr",
        {
            "funasr": False,
            "whisper": True,
            "anime-whisper": False,
            "remote-whisper": True,
        },
    )

    assert patch == {"asr_engine": "whisper"}


def test_failed_download_does_not_keep_the_engine_that_just_failed():
    patch = choose_fallback_asr_engine(
        "whisper",
        {
            "funasr": False,
            "whisper": True,
            "anime-whisper": False,
            "remote-whisper": False,
        },
    )

    assert patch is None


def test_failed_funasr_model_uses_another_cached_funasr_model():
    patch = choose_fallback_asr_engine(
        "funasr",
        {"funasr": False, "whisper": True, "remote-whisper": True},
        cached_funasr_models=["sensevoice-small"],
    )

    assert patch == {"asr_engine": "funasr", "funasr_model": "sensevoice-small"}


def test_no_cached_engine_leaves_startup_without_a_fallback():
    assert (
        choose_fallback_asr_engine(
            "anime-whisper",
            {
                "funasr": False,
                "whisper": False,
                "anime-whisper": False,
                "remote-whisper": False,
            },
        )
        is None
    )


def test_suggest_fallback_probes_the_model_cache(monkeypatch):
    def fake_cached(engine, model_size="medium", hub="ms"):
        return engine == "whisper" and model_size == "small"

    monkeypatch.setattr(model_manager, "is_asr_cached", fake_cached)

    patch = suggest_fallback_asr_engine(
        "funasr",
        hub="hf",
        whisper_model="small",
        funasr_model="funasr-nano-2512",
    )

    assert patch == {"asr_engine": "whisper"}
