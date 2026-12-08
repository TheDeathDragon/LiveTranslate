import model_manager as mm


def test_funasr_sensevoice_moves_to_sherpa_once():
    s = {"asr_engine": "funasr", "funasr_model": "sensevoice-small"}
    assert mm.migrate_to_sherpa(s)
    assert s["asr_engine"] == "sherpa" and s["sherpa_model"] == mm.DEFAULT_SHERPA_MODEL
    s["asr_engine"] = "funasr"
    assert not mm.migrate_to_sherpa(s)
    assert s["asr_engine"] == "funasr"


def test_other_engines_are_left_alone():
    for engine, extra in (("whisper", {}), ("anime-whisper", {}), ("funasr", {"funasr_model": "funasr-nano-2512"})):
        s = {"asr_engine": engine, **extra}
        assert not mm.migrate_to_sherpa(s)
        assert s["asr_engine"] == engine
        assert s["asr_migration"] == mm.ASR_MIGRATION_VERSION


def test_first_launch_has_nothing_to_migrate():
    assert not mm.migrate_to_sherpa(None)
    assert not mm.migrate_to_sherpa({})
