import local_agreement
from local_agreement import HypothesisBuffer, detokenize, prefix_token_count, tokenize


def _confirmed(buf: HypothesisBuffer) -> str:
    return detokenize([tok.text for tok in buf.confirmed])


def test_english_agreement_confirms_only_the_common_prefix():
    buf = HypothesisBuffer()
    assert buf.insert(tokenize("the cat sat on the mat")) == []
    new = buf.insert(tokenize("the cat sat on a rug"))
    assert detokenize(new) == "the cat sat on"
    assert _confirmed(buf) == "the cat sat on"
    assert detokenize([tok.text for tok in buf.previous]) == "a rug"
    assert "mat" not in _confirmed(buf)


def test_cjk_characters_agree_one_by_one():
    buf = HypothesisBuffer()
    assert buf.insert(tokenize("これはペンです")) == []
    new = buf.insert(tokenize("これは本です"))
    assert detokenize(new) == "これは"
    assert "ペ" not in _confirmed(buf)
    assert "ン" not in _confirmed(buf)
    newer = buf.insert(tokenize("これは本ですね"))
    assert detokenize(newer) == "本です"
    assert _confirmed(buf) == "これは本です"
    assert [tok.text for tok in buf.previous] == ["ね"]


def test_tail_revisions_are_never_confirmed():
    buf = HypothesisBuffer()
    buf.insert(tokenize("we go to the store now"))
    buf.insert(tokenize("we go to the shop today"))
    assert _confirmed(buf) == "we go to the"
    assert "store" not in _confirmed(buf)
    assert "shop" not in _confirmed(buf)
    buf.insert(tokenize("we go to the market later"))
    assert "today" not in _confirmed(buf)
    assert "shop" not in _confirmed(buf)
    assert "market" not in _confirmed(buf)
    assert _confirmed(buf) == "we go to the"


def test_punctuation_and_case_still_agree():
    buf = HypothesisBuffer()
    buf.insert(["Hello,", "WORLD"])
    new = buf.insert(["hello", "world!"])
    assert new == ["hello", "world!"]
    assert _confirmed(buf) == "hello world!"

    cjk = HypothesisBuffer()
    cjk.insert(list("你好。"))
    agreed = cjk.insert(["你", "好", "，", "世", "界"])
    assert detokenize(agreed).startswith("你好")
    assert "世" not in _confirmed(cjk)
    assert "界" not in _confirmed(cjk)


def test_echo_overlap_after_consume():
    buf = HypothesisBuffer()
    words = [
        {"word": " hello", "start": 0.0, "end": 0.4},
        {"word": " there", "start": 0.4, "end": 0.9},
        {"word": " friend", "start": 0.9, "end": 1.3},
    ]
    tokens = tokenize("hello there friend")
    buf.insert(tokens, words)
    buf.insert(tokens, words)
    assert buf.confirmed[1].end == 0.9
    assert buf.consume(2) == ["hello", "there"]
    buf.shift(0.9)
    assert [tok.text for tok in buf.confirmed] == ["friend"]
    assert buf.confirmed[0].start == 0.0
    assert abs(buf.confirmed[0].end - 0.4) < 1e-6

    new = buf.insert(tokenize("there friend how are you"))
    assert "there" not in new
    assert "there" not in _confirmed(buf)
    assert [tok.text for tok in buf.confirmed] == ["friend"]
    assert detokenize([tok.text for tok in buf.previous]) == "how are you"


def test_flush_confirms_the_whole_last_hypothesis():
    buf = HypothesisBuffer()
    buf.insert(tokenize("going home now"))
    buf.insert(tokenize("going home soon"))
    assert _confirmed(buf) == "going home"
    flushed = buf.flush()
    assert flushed == ["soon"]
    assert _confirmed(buf) == "going home soon"
    assert buf.previous == []
    assert buf.flush() == []


def test_consume_then_shift_timestamps():
    buf = HypothesisBuffer()
    words = [
        {"word": "one", "start": 0.0, "end": 0.5},
        {"word": "two", "start": 0.5, "end": 1.0},
        {"word": "three", "start": 1.0, "end": 1.6},
        {"word": "four", "start": 1.6, "end": 2.0},
    ]
    tokens = ["one", "two", "three", "four"]
    buf.insert(tokens, words)
    buf.insert(tokens, words)
    assert buf.confirmed[2].end == 1.6
    assert len(buf.consume(3)) == 3
    buf.shift(1.6)
    assert [tok.text for tok in buf.confirmed] == ["four"]
    assert buf.confirmed[0].start == 0.0
    assert abs(buf.confirmed[0].end - 0.4) < 1e-6


def test_sherpa_token_timestamps_drive_the_trim():
    words = [
        {"word": "こん", "start": 0.10, "end": 0.40},
        {"word": "にち", "start": 0.40, "end": 0.70},
        {"word": "は", "start": 0.70, "end": 1.00},
        {"word": "世", "start": 1.20, "end": 1.50},
        {"word": "界", "start": 1.50, "end": 1.80},
    ]
    tokens = tokenize("こんにちは世界")
    buf = HypothesisBuffer()
    buf.insert(tokens, words)
    buf.insert(tokens, words)
    assert [round(tok.end, 2) for tok in buf.confirmed] == [0.25, 0.40, 0.55, 0.70, 1.00, 1.50, 1.80]
    assert buf.confirmed[4].end == 1.0
    assert len(buf.consume(5)) == 5
    buf.shift(1.0)
    assert [tok.text for tok in buf.confirmed] == ["世", "界"]
    assert abs(buf.confirmed[0].start - 0.2) < 1e-6
    assert abs(buf.confirmed[0].end - 0.5) < 1e-6

    latin = HypothesisBuffer()
    latin_words = [
        {"word": "hello", "start": 0.0, "end": 0.5},
        {"word": "world.", "start": 0.5, "end": 1.1},
    ]
    latin_tokens = tokenize("hello world.")
    latin.insert(latin_tokens, latin_words)
    latin.insert(latin_tokens, latin_words)
    assert latin.confirmed[0].end == 0.5
    assert latin.consume(1) == ["hello"]
    latin.shift(0.5)
    assert [tok.text for tok in latin.confirmed] == ["world."]
    assert abs(latin.confirmed[0].end - 0.6) < 1e-6


def test_prefix_token_count_ignores_spacing():
    assert prefix_token_count(tokenize("Hello world. This"), "Hello world.") == 2
    assert prefix_token_count(list("你好世界"), "你好") == 2
    assert prefix_token_count(["Hello"], "") == 0


def test_whisper_revision_pattern_never_commits_the_replaced_word():
    passes = [
        "I think we should",
        "I think we should go to the",
        "I think we should go to the store and",
        "I think we should go to the shop and buy",
        "I think we should go to the shop and buy some milk.",
    ]
    buf = HypothesisBuffer()
    confirmed_runs = []
    for text in passes:
        new = buf.insert(tokenize(text))
        assert "store" not in detokenize(new)
        assert "store" not in _confirmed(buf)
        confirmed_runs.append(_confirmed(buf))
    assert confirmed_runs[0] == ""
    assert "shop" in _confirmed(buf)
    assert "milk" not in _confirmed(buf)
    flushed = detokenize(buf.flush())
    assert "milk" in flushed
    assert "store" not in _confirmed(buf)


def test_module_has_no_qt_or_asr_dependency():
    source = open(local_agreement.__file__, encoding="utf-8").read()
    assert "PySide6" not in source
    assert "transcribe" not in source


def test_single_cjk_char_repeat_is_not_treated_as_echo():
    from local_agreement import HypothesisBuffer, tokenize

    buf = HypothesisBuffer()
    buf.insert(tokenize("我的"))
    buf.insert(tokenize("我的"))
    buf.consume(len(buf.confirmed))
    buf.insert(tokenize("的确很好"))
    assert buf.insert(tokenize("的确很好")) == list("的确很好")


def test_jittery_timestamps_do_not_duplicate_or_drop_tokens():
    from local_agreement import HypothesisBuffer, tokenize

    passes = [
        ("The tribal", [0.9, 1.3]),
        ("The tribal chieftain called for", [0.9, 1.3, 1.9, 2.5, 2.8]),
        ("The tribal chieftain called for the boy", [0.9, 1.3, 1.9, 2.5, 2.8, 2.7, 3.1]),
        ("The tribal chieftain called for the boy and", [0.9, 1.3, 1.9, 2.5, 2.8, 2.9, 3.1, 3.6]),
    ]
    buf = HypothesisBuffer()
    for text, starts in passes:
        toks = tokenize(text)
        words = [{"word": w, "start": s, "end": s + 0.2} for w, s in zip(toks, starts)]
        buf.insert(toks, words)
    buf.flush()
    assert buf.confirmed_text() == "The tribal chieftain called for the boy and"


def test_detokenize_spacing():
    from local_agreement import detokenize, tokenize

    assert detokenize(tokenize("場合は50円の。")) == "場合は50円の。"
    assert detokenize(tokenize("boy, and him.")) == "boy, and him."
