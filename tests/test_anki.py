import json

import httpx
import pytest

import anki


def _transport(handler):
    calls = []

    def _h(request):
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(200, json=handler(body))

    return httpx.MockTransport(_h), calls


def test_add_card_maps_first_two_fields_and_escapes():
    def handler(body):
        if body["action"] == "modelFieldNames":
            return {"result": ["Front", "Back", "Extra"], "error": None}
        if body["action"] == "addNote":
            return {"result": 42, "error": None}
        return {"result": None, "error": "unknown"}

    tr, calls = _transport(handler)
    nid = anki.add_card(
        {"anki_deck": "JP", "anki_model": "Basic", "anki_back": "{sentence}<br>{translation} {time}"},
        "振り返る", "昨日の<事>を振り返る。", "回顾昨天的事。", "12:34", transport=tr,
    )
    assert nid == 42
    note = calls[-1]["params"]["note"]
    assert note["deckName"] == "JP" and note["modelName"] == "Basic"
    assert note["fields"] == {
        "Front": "振り返る",
        "Back": "昨日の&lt;事&gt;を振り返る。<br>回顾昨天的事。 12:34",
        "Extra": "",
    }
    assert calls[-1]["version"] == 6


def test_word_falls_back_to_sentence():
    fields = anki.build_fields(["F"], "{word}", "", {"word": "", "sentence": "s", "translation": "", "time": ""})
    assert fields == {"F": ""}
    tr, calls = _transport(lambda b: {"result": ["F"], "error": None} if b["action"] == "modelFieldNames" else {"result": 1, "error": None})
    anki.add_card({}, "", "whole sentence", "t", transport=tr)
    assert calls[-1]["params"]["note"]["fields"]["F"] == "whole sentence"


def test_error_surfaces():
    tr, _ = _transport(lambda b: {"result": None, "error": "cannot create note because it is a duplicate"})
    with pytest.raises(anki.AnkiError, match="duplicate"):
        anki.AnkiClient(transport=tr).add_note("d", "m", {"F": "x"})


def test_unreachable():
    def boom(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(anki.AnkiError, match="unreachable"):
        anki.AnkiClient(transport=httpx.MockTransport(boom)).version()


def test_non_json_reply_is_an_anki_error():
    tr = httpx.MockTransport(lambda request: httpx.Response(200, text="<html>not anki</html>"))
    with pytest.raises(anki.AnkiError, match="not an AnkiConnect"):
        anki.AnkiClient(transport=tr).version()


def test_render_does_not_expand_inserted_values():
    out = anki.render("{word}|{translation}|{other}", {"word": "{translation}", "translation": "t"})
    assert out == "{translation}|t|{other}"
