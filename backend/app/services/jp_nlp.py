from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from sudachipy import SplitMode, dictionary

_KANJI_RE = re.compile(r"[\u4e00-\u9fff々〆ヵヶ]")
_KATAKANA_RE = re.compile(r"[\u30a1-\u30f6]")
_DIGIT_RE = re.compile(r"^\d+(?:\.\d+)?$")
_KANSUJI_SIMPLE_MAP = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_KANSUJI_UNIT_MAP = {"十": 10, "百": 100, "千": 1000}
_KANSUJI_BIG_UNIT_MAP = {"万": 10_000, "億": 100_000_000, "兆": 1_000_000_000_000}
_KANSUJI_PATTERN = re.compile(r"[〇零一二三四五六七八九十百千万億兆]+")

# Extra spoken fillers that occasionally get tagged as interjection/adverb instead of filler
_EXTRA_FILLERS = {
    "えー",
    "えーと",
    "えっと",
    "あの",
    "あのー",
    "その",
    "そのー",
    "まあ",
    "まー",
    "うーん",
    "んー",
    "なんか",
}


@lru_cache(maxsize=1)
def _get_tokenizer():
    return dictionary.Dictionary().tokenizer()


def kansuji_to_int(text: str) -> int | None:
    """Convert standard Japanese Kanji numerals (e.g. '十三', '二千二十五', '十') to int."""
    if not text:
        return None
    # Guard against non-numeral idioms or single large unit without meaning
    if len(text) == 1 and text in _KANSUJI_BIG_UNIT_MAP:
        return None

    # Positional digit string like '二〇二六'
    if all(ch in _KANSUJI_SIMPLE_MAP for ch in text):
        val = 0
        for ch in text:
            val = val * 10 + _KANSUJI_SIMPLE_MAP[ch]
        return val

    total = 0
    section = 0
    current = 0
    for ch in text:
        if ch in _KANSUJI_SIMPLE_MAP:
            current = _KANSUJI_SIMPLE_MAP[ch]
        elif ch in _KANSUJI_UNIT_MAP:
            unit = _KANSUJI_UNIT_MAP[ch]
            section += (current if current != 0 else 1) * unit
            current = 0
        elif ch in _KANSUJI_BIG_UNIT_MAP:
            big = _KANSUJI_BIG_UNIT_MAP[ch]
            section += current
            if section == 0:
                section = 1
            total += section * big
            section = 0
            current = 0
        else:
            return None
    return total + section + current


def normalize_kansuji_in_text(text: str) -> str:
    """
    Convert standalone/prefix Kanji numerals (e.g. '十人' -> '10人', '十三' -> '13')
    for consistent comparison while preserving non-numeral text.
    """
    text = unicodedata.normalize("NFKC", text)

    def _repl(match: re.Match[str]) -> str:
        raw = match.group(0)
        # Skip common non-numeric words if surrounded by kanji that form idioms,
        # e.g., 一緒, 一部, 一方, 統一, 一般, 一定, 万一, 二重 -> handled conservatively
        start, end = match.span()
        next_ch = text[end] if end < len(text) else ""
        prev_ch = text[start - 1] if start > 0 else ""
        # Common idioms with 一/二/万/千 that shouldn't turn into digits
        if raw == "一" and next_ch in "緒部方般定度致応生瞬変切歩番体見気斉層挙":
            return raw
        if raw == "一" and prev_ch in "統万唯第単画随":
            return raw
        if raw == "万" and next_ch in "一全能":
            return raw
        converted = kansuji_to_int(raw)
        return str(converted) if converted is not None else raw

    return _KANSUJI_PATTERN.sub(_repl, text)


def hira_to_kata(text: str) -> str:
    chars = []
    for ch in text:
        code = ord(ch)
        if 0x3041 <= code <= 0x3096:
            chars.append(chr(code + 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


@dataclass(frozen=True)
class TokenInfo:
    surface: str
    reading: str
    normalized: str
    dictionary_form: str
    pos0: str
    pos1: str
    pos4: str
    pos5: str
    begin: int
    end: int
    is_punct: bool
    is_filler: bool
    has_kanji: bool
    is_number: bool
    canonical_key: str


def tokenize_jp(text: str, *, normalize_numbers: bool = True) -> list[TokenInfo]:
    """Tokenize Japanese text using SudachiPy SplitMode.A with reading/POS metadata."""
    if not text:
        return []

    work_text = normalize_kansuji_in_text(text) if normalize_numbers else unicodedata.normalize("NFKC", text)
    tok = _get_tokenizer()
    morphemes = list(tok.tokenize(work_text, SplitMode.A))

    tokens: list[TokenInfo] = []
    for idx, m in enumerate(morphemes):
        surface = m.surface()
        pos = m.part_of_speech()
        pos0 = pos[0] if len(pos) > 0 else "*"
        pos1 = pos[1] if len(pos) > 1 else "*"
        pos4 = pos[4] if len(pos) > 4 else "*"
        pos5 = pos[5] if len(pos) > 5 else "*"

        next_surface = morphemes[idx + 1].surface() if idx + 1 < len(morphemes) else ""
        next_pos = morphemes[idx + 1].part_of_speech() if idx + 1 < len(morphemes) else ("*", "*")
        followed_by_pause = next_surface in ("、", ",", " ", "　") or (
            next_pos[0] == "感動詞" and len(next_pos) > 1 and next_pos[1] == "フィラー"
        )

        is_punct = pos0 in ("補助記号", "記号", "空白") or surface.strip() == ""
        is_filler = (
            (pos0 == "感動詞" and pos1 == "フィラー")
            or (pos0 == "感動詞" and surface in _EXTRA_FILLERS)
            or (surface in {"あの", "その", "まあ", "まー", "なんか"} and followed_by_pause)
        )
        has_kanji = bool(_KANJI_RE.search(surface))
        is_number = (pos0 == "名詞" and pos1 == "数詞") or bool(_DIGIT_RE.match(surface))

        raw_reading = m.reading_form()
        if not raw_reading or raw_reading == "*":
            reading = hira_to_kata(surface).upper()
        else:
            reading = hira_to_kata(raw_reading).upper()

        norm = m.normalized_form()
        # Use numeric string directly as canonical key for numbers so 13 != 30 is crystal clear
        if is_number and _DIGIT_RE.match(surface):
            canonical_key = f"NUM:{surface}"
        else:
            canonical_key = reading

        tokens.append(
            TokenInfo(
                surface=surface,
                reading=reading,
                normalized=norm,
                dictionary_form=m.dictionary_form(),
                pos0=pos0,
                pos1=pos1,
                pos4=pos4,
                pos5=pos5,
                begin=m.begin(),
                end=m.end(),
                is_punct=is_punct,
                is_filler=is_filler,
                has_kanji=has_kanji,
                is_number=is_number,
                canonical_key=canonical_key,
            )
        )
    return tokens


def content_tokens(text: str) -> list[TokenInfo]:
    """Return non-punctuation, non-filler tokens for reading-based comparison."""
    return [t for t in tokenize_jp(text) if not t.is_punct and not t.is_filler]


def reading_string(text: str) -> str:
    """Return concatenated canonical reading string (digits preserved as numerals, fillers/punct stripped)."""
    return "".join(
        t.surface if t.is_number else t.reading
        for t in content_tokens(text)
    )


def are_tokens_whitelisted_equivalent(toks_a: list[TokenInfo], toks_b: list[TokenInfo]) -> tuple[bool, str]:
    """
    Whitelist equivalence check between two short token spans.
    Allowed (ignored) differences ONLY:
      1. Punctuation / whitespace / fillers (empty after filtering)
      2. Identical Sudachi normalized_form or identical numeric value (e.g. 無い/ない, 2/二, 10/十)
      3. Identical katakana reading where at least one side has NO kanji (hiragana/katakana/kanji-hiraki variant
         such as こと/事, ため/為, リンゴ/りんご).
    Explicitly REJECTED (NOT whitelisted):
      - Kanji homophones with different normalized_form (e.g. 科学 vs 化学, 承認 vs 証人, 公開 vs 後悔, 私立 vs 市立)
      - Any reading or numeric mismatch.
    """
    ca = [t for t in toks_a if not t.is_punct and not t.is_filler]
    cb = [t for t in toks_b if not t.is_punct and not t.is_filler]

    if not ca and not cb:
        return True, "punct_or_filler_only"
    if not ca or not cb:
        return False, "insertion_or_deletion"

    # Compare numeric streams first so 13 != 30 never slips through
    nums_a = [t.surface for t in ca if t.is_number]
    nums_b = [t.surface for t in cb if t.is_number]
    if nums_a != nums_b:
        return False, "number_mismatch"

    # Compare katakana readings BEFORE normalized_form!
    # Otherwise inflectional / modal pairs with the same lemma (e.g. 買えます vs 買います,
    # 行ける vs 行く) would falsely match via Sudachi's dictionary/normalized lemma.
    read_a = "".join(t.surface if t.is_number else t.reading for t in ca)
    read_b = "".join(t.surface if t.is_number else t.reading for t in cb)
    if read_a != read_b:
        return False, "reading_mismatch"

    # Readings match; identical normalized_form covers kanji/kana spelling variants (無い/ない, 出来る/できる, 2/二)
    norm_a = "".join(t.normalized for t in ca)
    norm_b = "".join(t.normalized for t in cb)
    if norm_a == norm_b:
        return True, "normalized_form_variant"

    # Readings match, but normalized forms differ (Sudachi knows these are distinct lexemes).
    # Reject:
    #   - kanji-vs-kanji homophones (e.g. 科学 vs 化学, 承認 vs 証人, 私立 vs 市立)
    #   - katakana-vs-kanji or katakana-vs-hiragana homophones of distinct words
    #     (e.g. メモリ vs 目盛り, ソフト vs 祖父と, カワジャン vs 革ジャン, ナイト vs ないと)
    #     (Note: same-lexeme variants like リンゴ vs りんご/林檎 already matched via norm_a == norm_b above.)
    kanji_a = any(t.has_kanji for t in ca)
    kanji_b = any(t.has_kanji for t in cb)
    kata_a = any(bool(_KATAKANA_RE.search(t.surface)) for t in ca)
    kata_b = any(bool(_KATAKANA_RE.search(t.surface)) for t in cb)
    if (kanji_a and kanji_b) or kata_a or kata_b:
        return False, "homophone_kanji_diff"

    # One side is pure hiragana and the other has the exact same reading -> kanji-hiraki variant (e.g. こと/事)
    return True, "same_reading_kana_variant"
