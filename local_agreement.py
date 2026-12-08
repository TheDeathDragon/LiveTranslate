"""LocalAgreement-2 for incremental ASR. Pure logic, no Qt and no ASR calls."""

from __future__ import annotations

import unicodedata

_ECHO_MAX = 5


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x1100 <= o <= 0x11FF
        or 0x2E80 <= o <= 0x2FDF
        or 0x3040 <= o <= 0x30FF
        or 0x31F0 <= o <= 0x31FF
        or 0x3400 <= o <= 0x4DBF
        or 0x4E00 <= o <= 0x9FFF
        or 0xAC00 <= o <= 0xD7AF
        or 0xF900 <= o <= 0xFAFF
        or 0xFF66 <= o <= 0xFF9D
    )


def normalize_token(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(
        ch
        for ch in text
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            tokens.append("".join(buf))
            buf.clear()

    for ch in text or "":
        if ch.isspace():
            flush()
            continue
        if _is_cjk(ch):
            flush()
            tokens.append(ch)
            continue
        buf.append(ch)
    flush()
    return tokens


_NO_SPACE_BEFORE = set(".,!?;:%)]}'\"")
_NO_SPACE_AFTER = set("([{")


def _wide(ch: str) -> bool:
    o = ord(ch)
    return _is_cjk(ch) or 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF


def detokenize(tokens: list[str]) -> str:
    parts: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        if parts:
            prev = parts[-1][-1]
            if not (_wide(prev) or _wide(tok[0]) or tok[0] in _NO_SPACE_BEFORE or prev in _NO_SPACE_AFTER):
                parts.append(" ")
        parts.append(tok)
    return "".join(parts)


def prefix_token_count(tokens: list[str], taken: str) -> int:
    target = "".join((taken or "").split())
    if not target:
        return 0
    for i in range(1, len(tokens) + 1):
        key = "".join(detokenize(tokens[:i]).split())
        if key.startswith(target):
            return i
    return 0


class Token:
    __slots__ = ("text", "start", "end")

    def __init__(self, text: str, start: float | None = None, end: float | None = None):
        self.text = text
        self.start = start
        self.end = end


def _as_float(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class HypothesisBuffer:
    """Confirmed tokens still in the audio buffer, plus the previous tail.

    `insert` agrees the new hypothesis with the previous tail (LocalAgreement-2)
    and returns only the newly confirmed tokens. The rest stays tentative.
    """

    def __init__(self):
        self.confirmed: list[Token] = []
        self.previous: list[Token] = []
        self._echo: list[Token] = []

    def insert(self, hyp_tokens: list[str], words: list[dict] | None = None) -> list[str]:
        hyp = self._align(hyp_tokens or [], words)
        rest = self._strip_full_confirmed(hyp)
        if rest is not None:
            hyp = rest
        else:
            # timestamps jitter between passes, so time-based skipping is only the fallback
            hyp = self._skip_covered_time(hyp)
            hyp = self._skip_confirmed_prefix(hyp)
            hyp = self._skip_echo(hyp)
        newly, tail = self._longest_common_prefix(self.previous, hyp)
        self.confirmed.extend(newly)
        self.previous = tail
        return [tok.text for tok in newly]

    def flush(self) -> list[str]:
        newly = list(self.previous)
        self.confirmed.extend(newly)
        self.previous = []
        return [tok.text for tok in newly]

    def consume(self, count: int) -> list[str]:
        count = max(0, min(int(count), len(self.confirmed)))
        removed = self.confirmed[:count]
        self.confirmed = self.confirmed[count:]
        self._remember(removed)
        return [tok.text for tok in removed]

    def shift(self, seconds: float) -> None:
        if seconds <= 0:
            return
        for tok in (*self.confirmed, *self.previous):
            if tok.start is not None:
                tok.start = max(0.0, tok.start - seconds)
            if tok.end is not None:
                tok.end = max(0.0, tok.end - seconds)

    def confirmed_text(self) -> str:
        return detokenize([tok.text for tok in self.confirmed])

    def pending_text(self) -> str:
        return detokenize([tok.text for tok in (*self.confirmed, *self.previous)])

    def _align(self, hyp_tokens: list[str], words: list[dict] | None) -> list[Token]:
        tokens = [Token(text) for text in hyp_tokens if text]
        if not words:
            return tokens
        pieces: list[Token] = []
        for word in words:
            surface = str(word.get("word", "")).strip()
            start = _as_float(word.get("start"))
            end = _as_float(word.get("end"))
            parts = tokenize(surface)
            if not parts and surface:
                parts = [surface]
            if not parts:
                continue
            if start is None or end is None or len(parts) == 1:
                for part in parts:
                    pieces.append(Token(part, start, end))
                continue
            total = sum(max(len(part), 1) for part in parts)
            span = max(0.0, end - start)
            cursor = start
            for index, part in enumerate(parts):
                if index == len(parts) - 1:
                    piece_end = end
                else:
                    piece_end = cursor + span * (max(len(part), 1) / total)
                pieces.append(Token(part, cursor, piece_end))
                cursor = piece_end
        if len(pieces) == len(tokens) and all(
            normalize_token(a.text) == normalize_token(b.text) for a, b in zip(pieces, tokens)
        ):
            for tok, piece in zip(tokens, pieces):
                tok.start = piece.start
                tok.end = piece.end
        return tokens

    def _strip_full_confirmed(self, hyp: list[Token]) -> list[Token] | None:
        keys = [k for k in (normalize_token(t.text) for t in self.confirmed) if k]
        if not keys:
            return None
        j = 0
        for k in keys:
            while j < len(hyp) and not normalize_token(hyp[j].text):
                j += 1
            if j >= len(hyp) or normalize_token(hyp[j].text) != k:
                return None
            j += 1
        return hyp[j:]

    def _skip_covered_time(self, hyp: list[Token]) -> list[Token]:
        last_end = next((tok.end for tok in reversed(self.confirmed) if tok.end is not None), None)
        if last_end is None:
            return hyp
        cut = last_end - 0.1
        idx = 0
        for tok in hyp:
            if tok.start is None or tok.start > cut:
                break
            idx += 1
        return hyp[idx:]

    def _skip_confirmed_prefix(self, hyp: list[Token]) -> list[Token]:
        if not self.confirmed or not hyp:
            return hyp
        i = j = 0
        matched = False
        while i < len(self.confirmed) and j < len(hyp):
            ck = normalize_token(self.confirmed[i].text)
            hk = normalize_token(hyp[j].text)
            if not ck and not hk:
                i += 1
                j += 1
                continue
            if not ck:
                i += 1
                continue
            if not hk or ck != hk:
                break
            matched = True
            i += 1
            j += 1
        if not matched:
            return hyp
        return hyp[j:]

    def _skip_echo(self, hyp: list[Token]) -> list[Token]:
        boundary = (self._echo + self.confirmed)[-_ECHO_MAX:]
        if not boundary or not hyp:
            return hyp
        bkeys = [normalize_token(tok.text) for tok in boundary]
        hkeys = [normalize_token(tok.text) for tok in hyp]
        max_n = min(_ECHO_MAX, len(bkeys), len(hkeys))
        best = 0
        for n in range(1, max_n + 1):
            if bkeys[-n:] == hkeys[:n] and any(bkeys[-n:]):
                # a lone CJK char repeats too often by chance to count as echo
                if n == 1 and len(bkeys[-1]) == 1 and _is_cjk(bkeys[-1]):
                    continue
                best = n
        return hyp[best:]

    @staticmethod
    def _longest_common_prefix(prev: list[Token], hyp: list[Token]) -> tuple[list[Token], list[Token]]:
        i = j = 0
        confirmed: list[Token] = []
        while i < len(prev) and j < len(hyp):
            pk = normalize_token(prev[i].text)
            hk = normalize_token(hyp[j].text)
            if not pk and not hk:
                confirmed.append(hyp[j])
                i += 1
                j += 1
                continue
            if not pk or not hk or pk != hk:
                break
            confirmed.append(hyp[j])
            i += 1
            j += 1
        return confirmed, hyp[j:]

    def _remember(self, tokens: list[Token]) -> None:
        if not tokens:
            return
        self._echo.extend(tokens)
        if len(self._echo) > _ECHO_MAX:
            self._echo = self._echo[-_ECHO_MAX:]
