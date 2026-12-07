import logging

import httpx

log = logging.getLogger("LiveTranslate.Anki")

DEFAULT_URL = "http://127.0.0.1:8765"
DEFAULT_FRONT = "{word}"
DEFAULT_BACK = "{sentence}<br>{translation}"


class AnkiError(Exception):
    pass


class AnkiClient:
    def __init__(self, url: str = DEFAULT_URL, timeout: float = 5.0, transport=None):
        self._url = url or DEFAULT_URL
        self._client = httpx.Client(timeout=timeout, trust_env=False, transport=transport)

    def _call(self, action: str, **params):
        try:
            r = self._client.post(self._url, json={"action": action, "version": 6, "params": params})
            r.raise_for_status()
            data = r.json()
        except httpx.HTTPError as e:
            raise AnkiError(f"AnkiConnect unreachable at {self._url}: {e}") from e
        if not isinstance(data, dict) or "error" not in data:
            raise AnkiError("unexpected AnkiConnect response")
        if data["error"]:
            raise AnkiError(str(data["error"]))
        return data.get("result")

    def version(self) -> int:
        return int(self._call("version"))

    def deck_names(self) -> list[str]:
        return list(self._call("deckNames") or [])

    def model_names(self) -> list[str]:
        return list(self._call("modelNames") or [])

    def field_names(self, model: str) -> list[str]:
        return list(self._call("modelFieldNames", modelName=model) or [])

    def add_note(self, deck: str, model: str, fields: dict, tags=None, allow_duplicate=False) -> int:
        note = {
            "deckName": deck,
            "modelName": model,
            "fields": fields,
            "tags": list(tags or ["livetranslate"]),
            "options": {"allowDuplicate": bool(allow_duplicate)},
        }
        return int(self._call("addNote", note=note))


def _escape(text: str) -> str:
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render(template: str, values: dict) -> str:
    out = template or ""
    for k, v in values.items():
        out = out.replace("{" + k + "}", _escape(str(v)))
    return out


def build_fields(field_names: list[str], front: str, back: str, values: dict) -> dict:
    if not field_names:
        raise AnkiError("note type has no fields")
    fields = {name: "" for name in field_names}
    fields[field_names[0]] = render(front or DEFAULT_FRONT, values)
    if len(field_names) > 1:
        fields[field_names[1]] = render(back or DEFAULT_BACK, values)
    return fields


def add_card(settings: dict, word: str, sentence: str, translation: str, time: str = "", transport=None) -> int:
    deck = settings.get("anki_deck") or "Default"
    model = settings.get("anki_model") or "Basic"
    client = AnkiClient(settings.get("anki_url") or DEFAULT_URL, transport=transport)
    names = client.field_names(model)
    values = {"word": word or sentence, "sentence": sentence, "translation": translation, "time": time}
    fields = build_fields(names, settings.get("anki_front", DEFAULT_FRONT), settings.get("anki_back", DEFAULT_BACK), values)
    note_id = client.add_note(deck, model, fields)
    log.info(f"Anki note added: {note_id} ({deck}/{model})")
    return note_id
