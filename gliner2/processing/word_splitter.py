"""Word-boundary splitters used before subword tokenization.

A splitter is any callable with signature
``(text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]``.
Each yield is ``(token, start, end)`` where ``start``/``end`` are exclusive-end
character offsets into the **original** ``text``. Lower-case only the token
value when ``lower=True``; never mutate the source string first, because
Unicode case folding can change length and corrupt offsets.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections.abc import Callable, Iterator
from re import Pattern
from typing import Any

from gliner2._native import FAST_CORE, FAST_WHITESPACE_AVAILABLE

WordSplitter = Callable[[str, bool], Iterator[tuple[str, int, int]]]
WordSplitterSpec = str | WordSplitter | type

# Precomputed compact Unicode combining-mark (General_Category M*) ranges for
# fast cold-start import without scanning all 1,114,112 code points. For any
# other Unicode database version, compact ranges are built once lazily.
_PRECOMPUTED_COMBINING_MARK_RANGES = {
    "15.0.0": (
        "\u0300-\u036f\u0483-\u0489\u0591-\u05bd\u05bf\u05c1-\u05c2\u05c4-\u05c5\u05c7"
        "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e4\u06e7-\u06e8\u06ea-\u06ed"
        "\u0711\u0730-\u074a\u07a6-\u07b0\u07eb-\u07f3\u07fd\u0816-\u0819\u081b-\u0823"
        "\u0825-\u0827\u0829-\u082d\u0859-\u085b\u0898-\u089f\u08ca-\u08e1\u08e3-\u0903"
        "\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962-\u0963\u0981-\u0983\u09bc\u09be-\u09c4"
        "\u09c7-\u09c8\u09cb-\u09cd\u09d7\u09e2-\u09e3\u09fe\u0a01-\u0a03\u0a3c\u0a3e-\u0a42"
        "\u0a47-\u0a48\u0a4b-\u0a4d\u0a51\u0a70-\u0a71\u0a75\u0a81-\u0a83\u0abc\u0abe-\u0ac5"
        "\u0ac7-\u0ac9\u0acb-\u0acd\u0ae2-\u0ae3\u0afa-\u0aff\u0b01-\u0b03\u0b3c\u0b3e-\u0b44"
        "\u0b47-\u0b48\u0b4b-\u0b4d\u0b55-\u0b57\u0b62-\u0b63\u0b82\u0bbe-\u0bc2\u0bc6-\u0bc8"
        "\u0bca-\u0bcd\u0bd7\u0c00-\u0c04\u0c3c\u0c3e-\u0c44\u0c46-\u0c48\u0c4a-\u0c4d"
        "\u0c55-\u0c56\u0c62-\u0c63\u0c81-\u0c83\u0cbc\u0cbe-\u0cc4\u0cc6-\u0cc8\u0cca-\u0ccd"
        "\u0cd5-\u0cd6\u0ce2-\u0ce3\u0cf3\u0d00-\u0d03\u0d3b-\u0d3c\u0d3e-\u0d44\u0d46-\u0d48"
        "\u0d4a-\u0d4d\u0d57\u0d62-\u0d63\u0d81-\u0d83\u0dca\u0dcf-\u0dd4\u0dd6\u0dd8-\u0ddf"
        "\u0df2-\u0df3\u0e31\u0e34-\u0e3a\u0e47-\u0e4e\u0eb1\u0eb4-\u0ebc\u0ec8-\u0ece"
        "\u0f18-\u0f19\u0f35\u0f37\u0f39\u0f3e-\u0f3f\u0f71-\u0f84\u0f86-\u0f87\u0f8d-\u0f97"
        "\u0f99-\u0fbc\u0fc6\u102b-\u103e\u1056-\u1059\u105e-\u1060\u1062-\u1064\u1067-\u106d"
        "\u1071-\u1074\u1082-\u108d\u108f\u109a-\u109d\u135d-\u135f\u1712-\u1715\u1732-\u1734"
        "\u1752-\u1753\u1772-\u1773\u17b4-\u17d3\u17dd\u180b-\u180d\u180f\u1885-\u1886\u18a9"
        "\u1920-\u192b\u1930-\u193b\u1a17-\u1a1b\u1a55-\u1a5e\u1a60-\u1a7c\u1a7f\u1ab0-\u1ace"
        "\u1b00-\u1b04\u1b34-\u1b44\u1b6b-\u1b73\u1b80-\u1b82\u1ba1-\u1bad\u1be6-\u1bf3"
        "\u1c24-\u1c37\u1cd0-\u1cd2\u1cd4-\u1ce8\u1ced\u1cf4\u1cf7-\u1cf9\u1dc0-\u1dff"
        "\u20d0-\u20f0\u2cef-\u2cf1\u2d7f\u2de0-\u2dff\u302a-\u302f\u3099-\u309a\ua66f-\ua672"
        "\ua674-\ua67d\ua69e-\ua69f\ua6f0-\ua6f1\ua802\ua806\ua80b\ua823-\ua827\ua82c"
        "\ua880-\ua881\ua8b4-\ua8c5\ua8e0-\ua8f1\ua8ff\ua926-\ua92d\ua947-\ua953\ua980-\ua983"
        "\ua9b3-\ua9c0\ua9e5\uaa29-\uaa36\uaa43\uaa4c-\uaa4d\uaa7b-\uaa7d\uaab0\uaab2-\uaab4"
        "\uaab7-\uaab8\uaabe-\uaabf\uaac1\uaaeb-\uaaef\uaaf5-\uaaf6\uabe3-\uabea\uabec-\uabed"
        "\ufb1e\ufe00-\ufe0f\ufe20-\ufe2f\U000101fd\U000102e0\U00010376-\U0001037a"
        "\U00010a01-\U00010a03\U00010a05-\U00010a06\U00010a0c-\U00010a0f\U00010a38-\U00010a3a"
        "\U00010a3f\U00010ae5-\U00010ae6\U00010d24-\U00010d27\U00010eab-\U00010eac"
        "\U00010efd-\U00010eff\U00010f46-\U00010f50\U00010f82-\U00010f85\U00011000-\U00011002"
        "\U00011038-\U00011046\U00011070\U00011073-\U00011074\U0001107f-\U00011082"
        "\U000110b0-\U000110ba\U000110c2\U00011100-\U00011102\U00011127-\U00011134"
        "\U00011145-\U00011146\U00011173\U00011180-\U00011182\U000111b3-\U000111c0"
        "\U000111c9-\U000111cc\U000111ce-\U000111cf\U0001122c-\U00011237\U0001123e\U00011241"
        "\U000112df-\U000112ea\U00011300-\U00011303\U0001133b-\U0001133c\U0001133e-\U00011344"
        "\U00011347-\U00011348\U0001134b-\U0001134d\U00011357\U00011362-\U00011363"
        "\U00011366-\U0001136c\U00011370-\U00011374\U00011435-\U00011446\U0001145e"
        "\U000114b0-\U000114c3\U000115af-\U000115b5\U000115b8-\U000115c0\U000115dc-\U000115dd"
        "\U00011630-\U00011640\U000116ab-\U000116b7\U0001171d-\U0001172b\U0001182c-\U0001183a"
        "\U00011930-\U00011935\U00011937-\U00011938\U0001193b-\U0001193e\U00011940"
        "\U00011942-\U00011943\U000119d1-\U000119d7\U000119da-\U000119e0\U000119e4"
        "\U00011a01-\U00011a0a\U00011a33-\U00011a39\U00011a3b-\U00011a3e\U00011a47"
        "\U00011a51-\U00011a5b\U00011a8a-\U00011a99\U00011c2f-\U00011c36\U00011c38-\U00011c3f"
        "\U00011c92-\U00011ca7\U00011ca9-\U00011cb6\U00011d31-\U00011d36\U00011d3a"
        "\U00011d3c-\U00011d3d\U00011d3f-\U00011d45\U00011d47\U00011d8a-\U00011d8e"
        "\U00011d90-\U00011d91\U00011d93-\U00011d97\U00011ef3-\U00011ef6\U00011f00-\U00011f01"
        "\U00011f03\U00011f34-\U00011f3a\U00011f3e-\U00011f42\U00013440\U00013447-\U00013455"
        "\U00016af0-\U00016af4\U00016b30-\U00016b36\U00016f4f\U00016f51-\U00016f87"
        "\U00016f8f-\U00016f92\U00016fe4\U00016ff0-\U00016ff1\U0001bc9d-\U0001bc9e"
        "\U0001cf00-\U0001cf2d\U0001cf30-\U0001cf46\U0001d165-\U0001d169\U0001d16d-\U0001d172"
        "\U0001d17b-\U0001d182\U0001d185-\U0001d18b\U0001d1aa-\U0001d1ad\U0001d242-\U0001d244"
        "\U0001da00-\U0001da36\U0001da3b-\U0001da6c\U0001da75\U0001da84\U0001da9b-\U0001da9f"
        "\U0001daa1-\U0001daaf\U0001e000-\U0001e006\U0001e008-\U0001e018\U0001e01b-\U0001e021"
        "\U0001e023-\U0001e024\U0001e026-\U0001e02a\U0001e08f\U0001e130-\U0001e136\U0001e2ae"
        "\U0001e2ec-\U0001e2ef\U0001e4ec-\U0001e4ef\U0001e8d0-\U0001e8d6\U0001e944-\U0001e94a"
        "\U000e0100-\U000e01ef"
    ),
}


def _build_combining_mark_ranges() -> str:
    cached = _PRECOMPUTED_COMBINING_MARK_RANGES.get(unicodedata.unidata_version)
    if cached is not None:
        return cached
    marks = [
        code
        for code in range(sys.maxunicode + 1)
        if unicodedata.category(chr(code)).startswith("M")
    ]
    if not marks:
        return ""
    parts = []
    start = end = marks[0]
    for code in marks[1:]:
        if code == end + 1:
            end = code
        else:
            parts.append(chr(start) if start == end else f"{chr(start)}-{chr(end)}")
            start = end = code
    parts.append(chr(start) if start == end else f"{chr(start)}-{chr(end)}")
    return "".join(parts)


class _LazyPattern:
    """Compile a regex pattern on first attribute access rather than at import."""

    __slots__ = ("_factory", "_compiled")

    def __init__(self, factory: Callable[[], Pattern[str]]):
        self._factory = factory
        self._compiled: Pattern[str] | None = None

    def __get__(self, obj: Any, objtype: Any = None) -> Pattern[str]:
        compiled = self._compiled
        if compiled is None:
            compiled = self._factory()
            self._compiled = compiled
        return compiled


# Characters matching ``[a-z0-9._%+-]`` under Python's ``re.IGNORECASE`` (which
# also folds U+0130, U+0131, U+017F, and U+212A into ``[a-z]``).
_EMAIL_LOCAL_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-"
    "\u0130\u0131\u017f\u212a"
)


def _find_email_candidates(
    text: str, domain_pattern: Pattern[str]
) -> list[tuple[int, int, int]]:
    """Return sorted ``(local_start, at_pos, end_pos)`` for every valid email in ``text``.

    Runs in O(len(text)): because ``@`` belongs to neither the local-part nor
    domain character classes, the left and right scans around distinct ``@``
    characters are strictly disjoint.
    """
    candidates: list[tuple[int, int, int]] = []
    local_chars = _EMAIL_LOCAL_CHARS
    pos = 0
    while True:
        at = text.find("@", pos)
        if at < 0:
            break
        pos = at + 1
        if at == 0 or text[at - 1] not in local_chars:
            continue
        dom_match = domain_pattern.match(text, pos)
        if dom_match is None:
            continue
        local_start = at - 1
        while local_start > 0 and text[local_start - 1] in local_chars:
            local_start -= 1
        candidates.append((local_start, at, dom_match.end()))
    return candidates


def _compile_whitespace_pattern() -> Pattern[str]:
    combining_marks = _build_combining_mark_ranges()
    word = rf"[\w{combining_marks}\u200c\u200d]"
    return re.compile(
        rf"""(?:https?://[^\s]+|www\.[^\s]+)
        |@[a-z0-9_]+
        |{word}+(?:[-_]{word}+)*
        |\S""",
        re.VERBOSE | re.IGNORECASE,
    )


class WhitespaceTokenSplitter:
    """Fast regex-based tokenizer for whitespace-delimited text."""

    __slots__ = ()

    _PATTERN = _LazyPattern(_compile_whitespace_pattern)
    _EMAIL_DOMAIN_PATTERN = _LazyPattern(
        lambda: re.compile(r"[a-z0-9.-]+\.[a-z]{2,}", re.IGNORECASE)
    )

    def split_lists(
        self, text: str, lower: bool = True
    ) -> tuple[list[str], list[int], list[int]]:
        """Return ``(tokens, starts, ends)`` lists directly without tuple boxing."""
        if FAST_WHITESPACE_AVAILABLE:
            return FAST_CORE.split_whitespace(text, lower)
        tokens: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        if "@" not in text:
            pattern = self._PATTERN
            if lower:
                for m in pattern.finditer(text):
                    tokens.append(m.group().lower())
                    starts.append(m.start())
                    ends.append(m.end())
            else:
                for m in pattern.finditer(text):
                    tokens.append(m.group())
                    starts.append(m.start())
                    ends.append(m.end())
            return tokens, starts, ends
        for tok, start, end in self._iter_python(text, lower=lower):
            tokens.append(tok)
            starts.append(start)
            ends.append(end)
        return tokens, starts, ends

    def __call__(self, text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]:
        # Match against the original text (the pattern is already case-insensitive)
        # so offsets index the caller's string, then lower-case only the token
        # value. Lower-casing the text first is unsafe because Unicode case
        # folding can change length (e.g. "İ".lower() -> "i\u0307"), which would
        # corrupt the recorded start/end offsets.
        if FAST_WHITESPACE_AVAILABLE:
            tokens, starts, ends = FAST_CORE.split_whitespace(text, lower)
            return zip(tokens, starts, ends, strict=True)
        return self._iter_python(text, lower)

    def _iter_python(self, text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]:
        pattern = self._PATTERN
        candidates = (
            _find_email_candidates(text, self._EMAIL_DOMAIN_PATTERN) if "@" in text else None
        )
        if not candidates:
            if lower:
                for m in pattern.finditer(text):
                    yield m.group().lower(), m.start(), m.end()
            else:
                for m in pattern.finditer(text):
                    yield m.group(), m.start(), m.end()
            return

        n = len(text)
        pos = 0
        cand_idx = 0
        num_cands = len(candidates)
        while pos < n:
            restarted = False
            for m in pattern.finditer(text, pos):
                start = m.start()
                while cand_idx < num_cands and candidates[cand_idx][1] <= start:
                    cand_idx += 1
                if cand_idx < num_cands:
                    local_start, at_pos, email_end = candidates[cand_idx]
                    if local_start <= start < at_pos and m.end() <= at_pos:
                        tok = text[start:email_end]
                        yield (tok.lower() if lower else tok), start, email_end
                        pos = email_end
                        cand_idx += 1
                        restarted = True
                        break
                tok = m.group()
                yield (tok.lower() if lower else tok), start, m.end()
            if not restarted:
                break


class CharLevelSplitter:
    """Keep Latin words together and treat every other non-space as a token.

    Suitable for languages without whitespace-delimited words, such as Chinese.
    ASCII words, emails, and similar ``[A-Za-z0-9@._-+]`` runs stay intact.
    """

    __slots__ = ()

    _PATTERN = _LazyPattern(lambda: re.compile(r"[A-Za-z0-9@._\-+]+|\S"))

    def split_lists(
        self, text: str, lower: bool = True
    ) -> tuple[list[str], list[int], list[int]]:
        """Return ``(tokens, starts, ends)`` lists directly without tuple boxing."""
        if FAST_CORE is not None:
            return FAST_CORE.split_char(text, lower)
        tokens: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        if lower:
            for m in self._PATTERN.finditer(text):
                tokens.append(m.group().lower())
                starts.append(m.start())
                ends.append(m.end())
        else:
            for m in self._PATTERN.finditer(text):
                tokens.append(m.group())
                starts.append(m.start())
                ends.append(m.end())
        return tokens, starts, ends

    def __call__(self, text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]:
        if FAST_CORE is not None:
            tokens, starts, ends = FAST_CORE.split_char(text, lower)
            return zip(tokens, starts, ends, strict=True)
        return self._iter_python(text, lower)

    def _iter_python(self, text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]:
        pattern = self._PATTERN
        if lower:
            for m in pattern.finditer(text):
                yield m.group().lower(), m.start(), m.end()
        else:
            for m in pattern.finditer(text):
                yield m.group(), m.start(), m.end()


WORD_SPLITTERS = {
    "whitespace": WhitespaceTokenSplitter,
    "char": CharLevelSplitter,
}
DEFAULT_WORD_SPLITTER = "whitespace"


def resolve_word_splitter(
    word_splitter: WordSplitterSpec | None = None,
) -> WordSplitter:
    """Resolve a built-in name, class, or callable to a splitter instance."""
    if word_splitter is None:
        word_splitter = DEFAULT_WORD_SPLITTER
    if isinstance(word_splitter, str):
        try:
            word_splitter = WORD_SPLITTERS[word_splitter]
        except KeyError:
            supported = ", ".join(repr(name) for name in sorted(WORD_SPLITTERS))
            raise ValueError(
                f"Unknown word_splitter {word_splitter!r}. "
                f"Supported names: {supported}."
            ) from None
    if isinstance(word_splitter, type):
        try:
            word_splitter = word_splitter()
        except TypeError as exc:
            raise TypeError(
                "word_splitter class must be instantiable with no arguments"
            ) from exc
    if callable(word_splitter):
        return word_splitter
    raise TypeError(
        "word_splitter must be a built-in name "
        f"{sorted(WORD_SPLITTERS)} or a callable, "
        f"got {type(word_splitter).__name__}"
    )


def word_splitter_from(owner: Any) -> WordSplitter | None:
    """Return the active splitter on a model or facade, if one is attached."""
    processor = getattr(owner, "processor", None)
    if processor is None:
        model = getattr(owner, "model", None)
        processor = getattr(model, "processor", None)
    return getattr(processor, "word_splitter", None)
