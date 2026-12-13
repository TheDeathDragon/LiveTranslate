import os
import sys

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import model_manager as mm


class _Input:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


class _Session:
    def __init__(self):
        self.feeds = []

    def get_inputs(self):
        return [
            _Input("input", ["batch", "seq"]),
            _Input("state", [2, 1, 128]),
            _Input("sr", []),
        ]

    def run(self, _names, feeds):
        self.feeds.append({key: np.array(value, copy=True) for key, value in feeds.items()})
        return [np.array([[[[0.75]]]], dtype=np.float32), feeds["state"] + 1]


def test_onnx_vad_chunk_confidence_keeps_state():
    from vad_processor import OnnxSilero

    session = _Session()
    vad = OnnxSilero("unused", sample_rate=16000, session=session)
    chunk = np.zeros(512, dtype=np.float32)

    assert vad.confidence(chunk) == pytest.approx(0.75)
    assert session.feeds[0]["input"].shape == (1, 576)
    assert session.feeds[0]["state"].sum() == 0

    assert vad.confidence(chunk) == pytest.approx(0.75)
    assert session.feeds[1]["state"].sum() == session.feeds[1]["state"].size


def test_processor_reads_onnx_confidence():
    from vad_processor import VADProcessor

    vad = VADProcessor.__new__(VADProcessor)
    vad.sample_rate = 16000
    vad.mode = "silero"
    vad._silero_backend = "onnx"

    class _Backend:
        def confidence(self, _chunk):
            return 0.42

    vad._onnx = _Backend()
    assert vad._silero_confidence(np.ones(512, dtype=np.float32)) == pytest.approx(0.42)


def test_merge_token_timestamps_keeps_cjk_and_joins_latin_subwords():
    import asr_sherpa

    words = asr_sherpa.merge_token_timestamps(
        ["The", " tri", "bal", " chief", "tain", " ", "5", "0", " code", "."],
        [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.9],
        audio_end=2.2,
    )
    assert [item["word"] for item in words] == [
        "The",
        "tribal",
        "chieftain",
        "50",
        "code.",
    ]
    assert words[1]["start"] == 0.2
    assert words[1]["end"] == 0.6
    assert words[-1]["end"] == 2.2

    cjk = asr_sherpa.merge_token_timestamps(
        ["<|zh|>", "开", "饭", "9", "点"],
        [0.0, 0.5, 0.8, 1.1, 1.4],
        audio_end=1.8,
    )
    assert cjk == [
        {"word": "开", "start": 0.5, "end": 0.8},
        {"word": "饭", "start": 0.8, "end": 1.1},
        {"word": "9", "start": 1.1, "end": 1.4},
        {"word": "点", "start": 1.4, "end": 1.8},
    ]
    assert asr_sherpa.merge_token_timestamps(["hello"], []) == []
    assert asr_sherpa.merge_token_timestamps(["hel", "lo"], [0.0], durations=[0.2, 0.2]) == []

    timed = asr_sherpa.merge_token_timestamps(
        ["hel", "lo"],
        [1.0, 1.4],
        durations=[0.4, 0.3],
    )
    assert timed == [{"word": "hello", "start": 1.0, "end": 1.7}]


def test_sherpa_transcribe_strips_sensevoice_tags(tmp_path, monkeypatch):
    import asr_sherpa

    (tmp_path / "model.int8.onnx").write_bytes(b"model")
    (tmp_path / "tokens.txt").write_text("a 1\n", encoding="utf-8")
    calls = []

    class _Result:
        text = "<|ja|><|HAPPY|><|Speech|>こんにちは"
        lang = "<|ja|>"
        tokens = ["<|ja|>", "こん", "にち", "は"]
        timestamps = [0.0, 0.1, 0.4, 0.7]

    class _Stream:
        def __init__(self):
            self.result = _Result()

        def accept_waveform(self, sample_rate, audio):
            calls.append((sample_rate, len(audio)))

    class _Recognizer:
        def create_stream(self):
            return _Stream()

        def decode_stream(self, _stream):
            calls.append("decode")

    class _Offline:
        @staticmethod
        def from_sense_voice(**kwargs):
            calls.append(kwargs)
            return _Recognizer()

        @staticmethod
        def from_paraformer(**_kwargs):
            raise AssertionError("paraformer")

    fake = type(sys)("sherpa_onnx")
    fake.OfflineRecognizer = _Offline
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    monkeypatch.setattr(asr_sherpa, "available_providers", lambda: ("cpu",))

    engine = asr_sherpa.SherpaOnnxEngine(
        model_key="sensevoice-int8",
        device="cuda:0",
        language="auto",
        model_dir=tmp_path,
    )
    result = engine.transcribe(np.zeros(16000, dtype=np.float32))

    assert calls[0]["use_itn"] is True
    assert calls[0]["provider"] == "cpu"
    assert calls[0]["language"] == "auto"
    assert result["text"] == "こんにちは"
    assert result["language"] == "ja"
    assert result["language_name"] == "ja"
    assert result["words"] == [
        {"word": "こん", "start": 0.1, "end": 0.4},
        {"word": "にち", "start": 0.4, "end": 0.7},
        {"word": "は", "start": 0.7, "end": 1.0},
    ]


def test_sherpa_provider_falls_back_to_cpu(tmp_path, monkeypatch):
    import asr_sherpa

    (tmp_path / "model.int8.onnx").write_bytes(b"model")
    (tmp_path / "tokens.txt").write_text("a 1\n", encoding="utf-8")
    providers = []

    class _Result:
        text = "hello"
        lang = "en"

    class _Stream:
        result = _Result()

        def accept_waveform(self, _sample_rate, _audio):
            return None

    class _Recognizer:
        def create_stream(self):
            return _Stream()

        def decode_stream(self, _stream):
            return None

    class _Offline:
        @staticmethod
        def from_sense_voice(**kwargs):
            providers.append(kwargs["provider"])
            if kwargs["provider"] == "cuda":
                raise RuntimeError("cuda missing")
            return _Recognizer()

    fake = type(sys)("sherpa_onnx")
    fake.OfflineRecognizer = _Offline
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    monkeypatch.setattr(asr_sherpa, "available_providers", lambda: ("cpu", "cuda"))

    engine = asr_sherpa.SherpaOnnxEngine(
        model_key="sensevoice-int8", device="cuda", model_dir=tmp_path
    )
    result = engine.transcribe(np.zeros(1600, dtype=np.float32))

    assert providers == ["cuda", "cpu"]
    assert result["text"] == "hello"
    assert result["language"] == "en"
    assert engine._provider == "cpu"


def test_worker_loads_sherpa(monkeypatch):
    import asr_sherpa
    import asr_worker

    seen = {}

    class _Fake:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(asr_sherpa, "SherpaOnnxEngine", _Fake)
    engine = asr_worker._load_engine(
        {
            "engine_type": "sherpa",
            "sherpa_model": "sensevoice-int8",
            "device": "cpu",
            "language": "zh",
            "hub": "ms",
        }
    )

    assert isinstance(engine, _Fake)
    assert seen["model_key"] == "sensevoice-int8"
    assert seen["device"] == "cpu"
    assert seen["language"] == "zh"


def test_sherpa_cache_and_github_mirrors(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "MODELS_DIR", tmp_path)
    monkeypatch.setitem(mm.sherpa_profile("sensevoice-int8"), "min_bytes", 4)
    key = "sensevoice-int8"
    assert mm.is_asr_cached("sherpa", key) is False
    root = mm.sherpa_model_dir(key)
    root.mkdir(parents=True)
    (root / "model.int8.onnx").write_bytes(b"1234")
    (root / "tokens.txt").write_text("a 1\n", encoding="utf-8")
    assert mm.is_asr_cached("sherpa", key) is True
    entries = mm.scan_storage({"asr_engine": "sherpa", "sherpa_model": key, "hub": "ms"})
    hit = [entry for entry in entries if entry["key"] == ("sherpa", key)]
    assert hit and hit[0]["in_use"]
    sources = mm._github_release_sources(
        "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
    )
    assert any(item.startswith("https://gh-proxy.com/") for item in sources)
    assert any(item.startswith("https://ghproxy.net/") for item in sources)


def test_imports_without_torch_and_sherpa_is_selectable(monkeypatch):
    from PySide6.QtWidgets import QApplication

    keys = ("MODELSCOPE_CACHE", "HF_HOME", "TORCH_HOME")
    previous = {key: os.environ.get(key) for key in keys}
    monkeypatch.setitem(sys.modules, "torch", None)
    for name in ("vad_processor", "control_panel", "main"):
        sys.modules.pop(name, None)
    try:
        before = set(sys.modules)
        import control_panel
        import main
        import vad_processor

        added = set(sys.modules) - before
        assert not any(
            name == "funasr"
            or name.startswith("funasr.")
            or name == "transformers"
            or name.startswith("transformers.")
            or name == "asr_sensevoice"
            for name in added
        )
        assert hasattr(vad_processor, "OnnxSilero")
        assert hasattr(main, "LiveTranslateApp")

        app = QApplication.instance() or QApplication([])
        assert app
        monkeypatch.setattr(control_panel, "_save_settings", lambda _data: None)
        monkeypatch.setattr(control_panel, "_load_saved_settings", lambda: None)
        config = main.load_config()
        panel = control_panel.ControlPanel(
            config,
            saved_settings={
                "asr_engine": "funasr",
                "hub": "ms",
                "asr_device": "cpu",
                "models": [
                    {
                        "name": "local",
                        "api_base": "http://127.0.0.1:9/v1",
                        "api_key": "test",
                        "model": "test",
                    }
                ],
                "active_model": 0,
            },
        )
        try:
            assert panel._engine() == "sherpa"
            assert panel._asr_engine.findData("sherpa") >= 0
            assert panel._asr_engine.findData("whisper") >= 0
            assert panel._asr_engine.findData("funasr") < 0
            assert panel._asr_engine.findData("anime-whisper") < 0
            assert not panel._row_engine.desc.isHidden()
            assert "PyTorch" in panel._row_engine.desc.text()
            assert not panel._row_sherpa.isHidden()
        finally:
            panel.close()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_missing_faster_whisper_offers_download(monkeypatch):
    from PySide6.QtWidgets import QApplication

    import control_panel
    import main

    monkeypatch.setattr(mm, "_module_available", lambda name: name != "faster_whisper")
    app = QApplication.instance() or QApplication([])
    assert app
    monkeypatch.setattr(control_panel, "_save_settings", lambda _data: None)
    monkeypatch.setattr(control_panel, "_load_saved_settings", lambda: None)
    panel = control_panel.ControlPanel(
        main.load_config(),
        saved_settings={
            "asr_engine": "whisper",
            "hub": "ms",
            "asr_device": "cpu",
            "models": [
                {
                    "name": "local",
                    "api_base": "http://127.0.0.1:9/v1",
                    "api_key": "test",
                    "model": "test",
                }
            ],
            "active_model": 0,
        },
    )
    try:
        index = panel._asr_engine.findData("whisper")
        assert index >= 0
        assert panel._asr_engine.itemText(index) == "Whisper"
        assert panel._engine() == "sherpa"
        offered = []
        monkeypatch.setattr(panel, "_install_whisper_runtime", lambda: offered.append(True) or False)
        panel._asr_engine.setCurrentIndex(index)
        QApplication.processEvents()
        assert offered == [True]
        assert panel._engine() == "sherpa"
    finally:
        panel.close()


def test_engine_available_checks_the_package(monkeypatch):
    monkeypatch.setattr(mm, "_module_available", lambda name: name == "sherpa_onnx")
    monkeypatch.setattr(mm, "torch_available", lambda: False)
    assert mm.engine_available("sherpa") is True
    assert mm.engine_available("whisper") is False
    assert mm.engine_available("funasr") is False
    assert mm.engine_available("anime-whisper") is False
    assert mm.engine_available("remote-whisper") is True
    assert mm.engine_available(None) is False


def test_silero_onnx_must_match_pinned_release(tmp_path):
    import model_manager

    old = tmp_path / "v5.onnx"
    old.write_bytes(b"x" * 2_327_000)
    assert not model_manager._silero_onnx_ready(old)
    pinned = tmp_path / "v6.onnx"
    pinned.write_bytes(b"x" * model_manager.SILERO_ONNX_SIZE)
    assert model_manager._silero_onnx_ready(pinned)


def test_every_sherpa_model_pins_hashes():
    import re

    for profile in mm.SHERPA_MODELS.values():
        for key in ("sha256", "tokens_sha256"):
            assert re.fullmatch(r"[0-9a-f]{64}", profile.get(key) or ""), key


def test_clean_text_drops_word_piece_spaces_in_japanese_only():
    from asr_sherpa import clean_sensevoice_text

    assert clean_sensevoice_text("<|ja|><|NEUTRAL|>漫画 を 買い ました 。 OK です") == ("漫画を買いました。 OK です", "ja")
    assert clean_sensevoice_text("<|ko|>안녕하세요 반갑습니다") == ("안녕하세요 반갑습니다", "ko")
    assert clean_sensevoice_text("<|en|>Go makes a cute spit.") == ("Go makes a cute spit.", "en")


def test_modelscope_http_fallback_verifies_pinned_hashes(monkeypatch, tmp_path):
    import local_mt

    calls = {}
    monkeypatch.setattr(local_mt, "download", lambda sources, dest, **kw: calls.__setitem__(dest.name, kw.get("sha256")))
    profile = mm.sherpa_profile("sensevoice-int8")
    mm._sherpa_modelscope_http("repo/id", profile, tmp_path, "none")
    assert calls == {profile["model_filename"]: profile["sha256"], profile["tokens_filename"]: profile["tokens_sha256"]}
