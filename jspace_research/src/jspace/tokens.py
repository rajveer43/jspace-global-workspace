"""Tokenization helpers: concept -> token-id sets, answer tokens, normalisation.

A "concept" is never identified with a single vocabulary item. Each word is
mapped to the set of *single-token* surface variants (with / without leading
space, capitalised / lower-case). Words that only exist as multi-token
sequences are represented by their first token and flagged, since a first
sub-word (e.g. ``" Bras"`` for Brasília) can be shared by unrelated words.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ0-9]+")


def normalize_word(s: str) -> str:
    """Lower-case, strip whitespace/punctuation and BPE space markers."""
    s = s.replace("Ġ", " ").replace("▁", " ").strip().lower()
    m = _WORD_RE.findall(s)
    return m[0] if m else ""


def token_variants(word: str) -> list[str]:
    w = word.strip()
    out = [w, " " + w, w.lower(), " " + w.lower(), w.capitalize(), " " + w.capitalize()]
    return list(dict.fromkeys(out))


def single_token_ids(tok: Any, word: str) -> list[int]:
    """Ids of all single-token surface variants of ``word`` (may be empty)."""
    ids = []
    for v in token_variants(word):
        enc = tok.encode(v, add_special_tokens=False)
        if len(enc) == 1 and tok.unk_token_id != enc[0]:
            ids.append(enc[0])
    return sorted(set(ids))


def concept_ids(tok: Any, words: Iterable[str]) -> tuple[list[int], dict[str, Any]]:
    """Token-id set for a concept given surface words; falls back to first sub-token.

    Returns ``(ids, info)`` where ``info['multi_token']`` lists words that had no
    single-token variant.
    """
    ids: set[int] = set()
    multi = []
    for w in words:
        s = single_token_ids(tok, w)
        if s:
            ids.update(s)
        else:
            enc = tok.encode(" " + w, add_special_tokens=False)
            if enc:
                ids.add(enc[0])
            multi.append(w)
    return sorted(ids), {"multi_token": multi}


def answer_first_token(tok: Any, prompt: str, answer: str) -> int | None:
    """First token the model must emit after ``prompt`` to begin ``answer``.

    Computed as the token following ``tok(prompt)`` inside
    ``tok(prompt + sep + answer)``; ``sep`` is a space unless the prompt already
    ends in whitespace (digit-answer prompts end in a space because Qwen splits
    digits and spaces into separate tokens). Returns ``None`` if the prompt's
    tokenization is not a prefix of the joint tokenization.
    """
    sep = "" if prompt.endswith((" ", "\n")) else " "
    a = tok.encode(prompt, add_special_tokens=False)
    b = tok.encode(prompt + sep + answer, add_special_tokens=False)
    if b[: len(a)] != a or len(b) <= len(a):
        return None  # tokenization of the prompt is not prefix-stable here
    return b[len(a)]


def answer_ids(tok: Any, prompt: str, answers: Iterable[str]) -> list[int]:
    """Union of first-token ids over acceptable answer strings (and case variants)."""
    out = set()
    for a in answers:
        for v in {a, a.lower(), a.capitalize()}:
            t = answer_first_token(tok, prompt, v)
            if t is not None and t != getattr(tok, "unk_token_id", None):
                out.add(t)
    return sorted(out)


def prompt_needs_space_token(tok: Any, prompt: str) -> bool:
    """True if the model would emit a bare-space token before a digit answer."""
    enc = tok.encode(prompt + " 7", add_special_tokens=False)
    base = tok.encode(prompt, add_special_tokens=False)
    return len(enc) - len(base) == 2


def decode_ids(tok: Any, ids: Iterable[int]) -> list[str]:
    return [tok.decode([int(i)]) for i in ids]


def words_from_text(text: str, stop: set[str] | None = None, max_words: int = 10) -> list[str]:
    """Extract normalised content words in order of appearance (dedup)."""
    stop = stop or STOPWORDS
    out = []
    for w in _WORD_RE.findall(text):
        n = w.lower()
        if n in stop or len(n) < 2 or n in out:
            continue
        out.append(n)
        if len(out) >= max_words:
            break
    return out


def match_word(a: str, b: str) -> bool:
    """Lenient match between two normalised words (equal or >=4-char prefix)."""
    if not a or not b:
        return False
    if a == b:
        return True
    short, long_ = sorted((a, b), key=len)
    return len(short) >= 4 and long_.startswith(short)


STOPWORDS = set("""
a an the and or but if of to in on at by for with from as is are was were be been being it its this that
these those i you he she we they them his her our your their my me not no yes so do does did done can could
would should will shall may might must have has had having what which who whom whose when where why how
all any some each more most other such only own same than too very just also into about over under again
there here then once up down out off answer think thinking thought concept concepts word words one list
used use using get got about based question key entity entities
""".split())
