from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import combinations
from typing import Any, Literal

from rapidfuzz.distance import Levenshtein

from app.services.jp_nlp import (
    TokenInfo,
    are_tokens_whitelisted_equivalent,
    content_tokens,
    reading_string,
)

# Negative prefixes that invert meaning when inserted/deleted (不可能/未確認/非公開/無関係)
_NEG_PREFIXES = {"不", "未", "非", "無", "反"}

# Polarity / negation / colloquial & dialectal negation tokens (dictionary_form or surface)
_POLARITY_TOKENS = {
    "ない",
    "無い",
    "ん",
    "ぬ",
    "ず",
    "まい",
    "へん",
    "ひん",
    "やん",
    "じゃん",
    "じゃ",
    "でない",
    "ではない",
    "否定",
    "肯定",
    "誤り",
    "嘘",
    "うそ",
    "撤回",
    "中止",
    "延期",
    "廃止",
    "禁止",
    "反対",
    "賛成",
    "違う",
    "ちがう",
    "誤認",
    "事実無根",
}

# Short response / confirmation words where 1-char flip changes meaning completely
_RESPONSE_WORDS = {
    "はい",
    "いいえ",
    "いえ",
    "ええ",
    "うん",
    "ううん",
    "そう",
    "違う",
    "ちがう",
    "いや",
}

# Question / modality sentence-final particles
_MODAL_FINAL_PARTICLES = {"か", "かね", "かな", "かしら", "の"}

# High-risk phonetically close or fact-inverting antonym / homophone pairs (normalized or dictionary forms)
_CRITICAL_ANTONYM_PAIRS: set[frozenset[str]] = {
    frozenset({"上がる", "下がる"}),
    frozenset({"上げる", "下げる"}),
    frozenset({"上昇", "下落"}),
    frozenset({"増える", "減る"}),
    frozenset({"増やす", "減らす"}),
    frozenset({"増加", "減少"}),
    frozenset({"賛成", "反対"}),
    frozenset({"黒字", "赤字"}),
    frozenset({"輸出", "輸入"}),
    frozenset({"以上", "以下"}),
    frozenset({"未満", "超"}),
    frozenset({"前", "後"}),
    frozenset({"以前", "以降"}),
    frozenset({"有罪", "無罪"}),
    frozenset({"合法", "違法"}),
    frozenset({"安全", "危険"}),
    frozenset({"可能", "不可能"}),
    frozenset({"私立", "市立"}),
    frozenset({"科学", "化学"}),
    frozenset({"承認", "証人"}),
    frozenset({"公開", "後悔"}),
    frozenset({"移行", "意向"}),
    frozenset({"厚生", "公正"}),
    frozenset({"買収", "賠償"}),
    frozenset({"攻撃", "抗議"}),
    frozenset({"開始", "廃止"}),
    frozenset({"延長", "終了"}),
    frozenset({"縮小", "拡大"}),
}


@dataclass
class NonWhitelistDiff:
    pair: str
    reason: str
    severity: Literal["RED", "YELLOW"]
    model_a_text: str
    model_b_text: str
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair": self.pair,
            "reason": self.reason,
            "severity": self.severity,
            "model_a_text": self.model_a_text,
            "model_b_text": self.model_b_text,
            "flags": self.flags,
        }


@dataclass
class RiskAnalysisResult:
    min_kana_sim: float
    max_kana_sim: float
    pre_merge_risk: Literal["GREEN", "YELLOW", "RED"]
    post_merge_risk: Literal["GREEN", "YELLOW", "RED"]
    non_whitelist_diffs: list[dict[str, Any]]
    diff_slots: list[dict[str, Any]]
    grounded_text: str
    source_attribution: list[dict[str, Any]]


def _find_sentence_final_predicate_start(tokens: list[TokenInfo]) -> int:
    """
    Identify the start index of the sentence-final predicate / modality tail.
    Walk backwards across sentence-final particles, auxiliaries, non-independent verbs/adjectives,
    and stop after including the final content predicate (verb / adjective / adjectival noun / response).
    Any non-whitelisted diff overlapping [pred_start, len(tokens)) is unconditionally RED.
    """
    n = len(tokens)
    if n == 0:
        return 0

    idx = n - 1
    # Walk through trailing auxiliaries, sentence-final particles, connecting particles, and predicate head
    seen_predicate_head = False
    while idx >= 0:
        t = tokens[idx]
        if t.pos0 == "助動詞" or (t.pos0 == "助詞" and t.pos1 in ("終助詞", "接続助詞", "副助詞", "係助詞")):
            idx -= 1
            continue
        if t.pos0 in ("動詞", "形容詞", "形状詞"):
            seen_predicate_head = True
            idx -= 1
            # Include auxiliary-like verbs (e.g. て-い-ませ-ん, なっ-て-い-ます)
            if t.pos1 == "非自立可能":
                continue
            break
        if t.pos0 == "感動詞" and not t.is_filler:
            seen_predicate_head = True
            idx -= 1
            break
        # Noun + copula (e.g. "不可能 です", "本当 です か", "30人 だ") -> include final noun/prefix
        if not seen_predicate_head and t.pos0 in ("名詞", "接尾辞", "接頭辞"):
            idx -= 1
            if t.pos0 == "接尾辞":
                continue
            # Also capture preceding negative prefix like 不/未/非/無
            if idx >= 0 and tokens[idx].pos0 == "接頭辞":
                idx -= 1
            break
        break

    return max(0, idx + 1)


def _check_critical_flags(
    toks_a: list[TokenInfo],
    toks_b: list[TokenInfo],
    eq_reason: str,
    overlaps_final_predicate: bool,
) -> list[str]:
    flags: list[str] = []

    if overlaps_final_predicate:
        flags.append("sentence_final_predicate_diff")

    if eq_reason == "number_mismatch" or any(t.is_number for t in toks_a) or any(t.is_number for t in toks_b):
        flags.append("number_diff")

    if eq_reason == "homophone_kanji_diff":
        flags.append("homophone_kanji_diff")

    # Check both sides for polarity / negation prefix / response / modal final particle
    all_toks = toks_a + toks_b
    for t in all_toks:
        if t.pos0 == "接頭辞" and t.surface in _NEG_PREFIXES:
            if "negation_prefix_diff" not in flags:
                flags.append("negation_prefix_diff")
        if (
            t.surface in _POLARITY_TOKENS
            or t.dictionary_form in _POLARITY_TOKENS
            or t.normalized in _POLARITY_TOKENS
        ):
            if "polarity_negation_diff" not in flags:
                flags.append("polarity_negation_diff")
        if (
            t.surface in _RESPONSE_WORDS
            or t.dictionary_form in _RESPONSE_WORDS
            or (t.pos0 == "感動詞" and not t.is_filler)
        ):
            if "response_word_diff" not in flags:
                flags.append("response_word_diff")
        if t.pos0 == "助詞" and t.pos1 == "終助詞" and t.surface in _MODAL_FINAL_PARTICLES:
            if "modal_question_particle_diff" not in flags:
                flags.append("modal_question_particle_diff")

    # Check antonym / high-risk homophone pairs across toks_a and toks_b
    forms_a = {t.dictionary_form for t in toks_a} | {t.normalized for t in toks_a} | {t.surface for t in toks_a}
    forms_b = {t.dictionary_form for t in toks_b} | {t.normalized for t in toks_b} | {t.surface for t in toks_b}
    surf_a = "".join(t.surface for t in toks_a)
    surf_b = "".join(t.surface for t in toks_b)
    forms_a.add(surf_a)
    forms_b.add(surf_b)

    for fa in forms_a:
        for fb in forms_b:
            if fa != fb and frozenset({fa, fb}) in _CRITICAL_ANTONYM_PAIRS:
                if "critical_antonym_or_homophone_pair" not in flags:
                    flags.append("critical_antonym_or_homophone_pair")

    return flags


def _compare_pair(
    name_a: str,
    text_a: str,
    name_b: str,
    text_b: str,
) -> tuple[float, list[NonWhitelistDiff]]:
    """Compare two model transcripts on reading kana & strict whitelist rules."""
    toks_a = content_tokens(text_a)
    toks_b = content_tokens(text_b)

    read_a = "".join(t.surface if t.is_number else t.reading for t in toks_a)
    read_b = "".join(t.surface if t.is_number else t.reading for t in toks_b)
    if not read_a and not read_b:
        return 1.0, []
    if not read_a or not read_b:
        return 0.0, [
            NonWhitelistDiff(
                pair=f"{name_a}:{name_b}",
                reason="one_side_empty",
                severity="RED",
                model_a_text=text_a,
                model_b_text=text_b,
                flags=["one_side_empty"],
            )
        ]

    kana_sim = float(Levenshtein.normalized_similarity(read_a, read_b))

    keys_a = [t.canonical_key for t in toks_a]
    keys_b = [t.canonical_key for t in toks_b]
    pred_start_a = _find_sentence_final_predicate_start(toks_a)
    pred_start_b = _find_sentence_final_predicate_start(toks_b)

    matcher = SequenceMatcher(None, keys_a, keys_b, autojunk=False)
    diffs: list[NonWhitelistDiff] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        span_a = toks_a[i1:i2]
        span_b = toks_b[j1:j2]

        # Even when canonical_key (reading) is 'equal', inspect kanji homophones (e.g. 科学 vs 化学)!
        if tag == "equal":
            for ta, tb in zip(span_a, span_b):
                ok, reason = are_tokens_whitelisted_equivalent([ta], [tb])
                if not ok:
                    overlaps_pred = False
                    flags = _check_critical_flags([ta], [tb], reason, overlaps_pred)
                    sev: Literal["RED", "YELLOW"] = (
                        "RED"
                        if any(
                            f in flags
                            for f in (
                                "critical_antonym_or_homophone_pair",
                                "number_diff",
                                "polarity_negation_diff",
                            )
                        )
                        else "YELLOW"
                    )
                    diffs.append(
                        NonWhitelistDiff(
                            pair=f"{name_a}:{name_b}",
                            reason=reason,
                            severity=sev,
                            model_a_text=ta.surface,
                            model_b_text=tb.surface,
                            flags=flags,
                        )
                    )
            continue

        ok, reason = are_tokens_whitelisted_equivalent(span_a, span_b)
        if ok:
            continue

        # Check overlap with sentence-final predicate on either side
        # For pure insertion at the very end (i1 == i2 == len(toks_a)), it touches final predicate!
        overlaps_pred = (
            (i2 > pred_start_a)
            or (i1 >= pred_start_a and i1 == len(toks_a))
            or (j2 > pred_start_b)
            or (j1 >= pred_start_b and j1 == len(toks_b))
        )
        flags = _check_critical_flags(span_a, span_b, reason, overlaps_pred)
        red_triggers = {
            "sentence_final_predicate_diff",
            "number_diff",
            "negation_prefix_diff",
            "polarity_negation_diff",
            "response_word_diff",
            "modal_question_particle_diff",
            "critical_antonym_or_homophone_pair",
        }
        severity: Literal["RED", "YELLOW"] = "RED" if any(f in red_triggers for f in flags) else "YELLOW"

        diffs.append(
            NonWhitelistDiff(
                pair=f"{name_a}:{name_b}",
                reason=reason,
                severity=severity,
                model_a_text="".join(t.surface for t in span_a),
                model_b_text="".join(t.surface for t in span_b),
                flags=flags,
            )
        )

    return round(kana_sim, 4), diffs


def build_diff_slots(texts_by_model: dict[str, str]) -> list[dict[str, Any]]:
    """
    Build structured diff slots for code-assembled grounded_text (preventing LLM hallucination).
    Each item is either:
      - {"type": "fixed", "text": "...", "supported_by": [...]}
      - {"type": "slot", "slot_id": "slot_0", "options": {"haas": "...", "whisper": "...", ...},
         "default_model": "..."}
    """
    non_empty_models = [m for m, t in texts_by_model.items() if t.strip()]
    if not non_empty_models:
        return []
    if len(non_empty_models) == 1:
        m = non_empty_models[0]
        return [{"type": "fixed", "text": texts_by_model[m].strip(), "supported_by": [m]}]

    # Anchor on whisper (WhisperX) first, then sarashina, then haas (matching current anchor priority)
    anchor_model = next(
        (m for m in ("whisper", "sarashina", "haas") if texts_by_model.get(m, "").strip()),
        non_empty_models[0],
    )
    anchor_toks = content_tokens(texts_by_model[anchor_model])
    anchor_keys = [t.canonical_key for t in anchor_toks]

    other_models = [m for m in non_empty_models if m != anchor_model]
    other_toks_map = {m: content_tokens(texts_by_model[m]) for m in other_models}

    # Align each other model against anchor tokens to locate differing anchor ranges
    # Build per-anchor-index projection for every other model
    n_a = len(anchor_toks)
    # Track per-anchor-token mapped span from each other model, plus boundary insertions
    mapped: dict[str, list[list[TokenInfo]]] = {m: [[] for _ in range(n_a)] for m in other_models}
    pre_insertions: dict[str, list[list[TokenInfo]]] = {m: [[] for _ in range(n_a + 1)] for m in other_models}

    for m in other_models:
        otoks = other_toks_map[m]
        okeys = [t.canonical_key for t in otoks]
        sm = SequenceMatcher(None, anchor_keys, okeys, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    mapped[m][i1 + k].append(otoks[j1 + k])
            elif tag == "replace":
                # Attach replacement tokens to the first anchor index in range, mark rest empty
                if i1 < n_a:
                    mapped[m][i1].extend(otoks[j1:j2])
            elif tag == "insert":
                pre_insertions[m][i1].extend(otoks[j1:j2])
            # delete -> mapped[m][i1..i2] stays empty

    # Group contiguous anchor indices where all models agree vs where any differs
    slots: list[dict[str, Any]] = []
    slot_counter = 0

    def _pick_majority_model(options: dict[str, str]) -> str:
        # 1. Count exact whitelist-equivalent votes; tie-break by average kana similarity
        #    so minor 1-particle differences (e.g. W vs S) still outvote a truncated anchor.
        models = list(options.keys())
        toks_cache = {m: content_tokens(options[m]) for m in models}
        kana_cache = {
            m: "".join(t.surface if t.is_number else t.reading for t in toks_cache[m])
            for m in models
        }

        best_model = anchor_model if anchor_model in options else models[0]
        best_score: tuple[int, float, int] = (-1, -1.0, -1)
        for m1 in models:
            votes = 0
            sim_sum = 0.0
            for m2 in models:
                ok, _ = are_tokens_whitelisted_equivalent(toks_cache[m1], toks_cache[m2])
                if ok:
                    votes += 1
                if m1 != m2:
                    r1, r2 = kana_cache[m1], kana_cache[m2]
                    if not r1 and not r2:
                        sim_sum += 1.0
                    elif r1 and r2:
                        sim_sum += float(Levenshtein.normalized_similarity(r1, r2))
            avg_sim = sim_sum / max(1, len(models) - 1)
            # Small tie-break preference for non-empty & anchor model when completely tied
            anchor_bonus = 1 if m1 == anchor_model else 0
            score = (votes, round(avg_sim, 4), anchor_bonus)
            if score > best_score:
                best_score = score
                best_model = m1
        return best_model

    # Emit leading insertion slot if any
    if any(pre_insertions[m][0] for m in other_models):
        opts = {anchor_model: ""}
        for m in other_models:
            opts[m] = "".join(t.surface for t in pre_insertions[m][0])
        slots.append(
            {
                "type": "slot",
                "slot_id": f"slot_{slot_counter}",
                "options": opts,
                "default_model": _pick_majority_model(opts),
            }
        )
        slot_counter += 1

    i = 0
    while i < n_a:
        # Check if all models agree at position i (and no pre-insertion right after)
        anchor_t = anchor_toks[i]
        all_agree = True
        for m in other_models:
            ok, _ = are_tokens_whitelisted_equivalent([anchor_t], mapped[m][i])
            if not ok:
                all_agree = False
                break

        if all_agree and not any(pre_insertions[m][i + 1] for m in other_models):
            # Pick majority surface spelling across agreeing models (tie-break: whisper > sarashina > haas)
            surf_by_model: dict[str, str] = {anchor_model: anchor_t.surface}
            for m in other_models:
                surf_by_model[m] = "".join(t.surface for t in mapped[m][i])
            surf_counts: dict[str, int] = {}
            for s_val in surf_by_model.values():
                if s_val:
                    surf_counts[s_val] = surf_counts.get(s_val, 0) + 1
            prio_order = {"whisper": 3, "sarashina": 2, "haas": 1}
            chosen_surface = max(
                (m for m, sv in surf_by_model.items() if sv),
                key=lambda m: (surf_counts.get(surf_by_model[m], 0), prio_order.get(m, 0)),
                default=anchor_model,
            )
            chosen_text = surf_by_model.get(chosen_surface, anchor_t.surface)

            # Merge into previous fixed chunk if adjacent
            if slots and slots[-1]["type"] == "fixed":
                slots[-1]["text"] += chosen_text
            else:
                slots.append(
                    {
                        "type": "fixed",
                        "text": chosen_text,
                        "supported_by": non_empty_models,
                    }
                )
            i += 1
        else:
            # Consume contiguous differing span
            start_i = i
            while i < n_a:
                cur_agree = True
                for m in other_models:
                    ok, _ = are_tokens_whitelisted_equivalent([anchor_toks[i]], mapped[m][i])
                    if not ok:
                        cur_agree = False
                        break
                has_ins_after = any(pre_insertions[m][i + 1] for m in other_models)
                if cur_agree and not has_ins_after and i > start_i:
                    break
                i += 1
                if has_ins_after:
                    break

            opts: dict[str, str] = {
                anchor_model: "".join(t.surface for t in anchor_toks[start_i:i])
            }
            for m in other_models:
                pieces: list[str] = []
                for k in range(start_i, i):
                    pieces.extend(t.surface for t in mapped[m][k])
                    if k + 1 < i or any(pre_insertions[om][k + 1] for om in other_models):
                        pieces.extend(t.surface for t in pre_insertions[m][k + 1])
                opts[m] = "".join(pieces)

            slots.append(
                {
                    "type": "slot",
                    "slot_id": f"slot_{slot_counter}",
                    "options": opts,
                    "default_model": _pick_majority_model(opts),
                }
            )
            slot_counter += 1

    return slots


def assemble_grounded_text(
    diff_slots: list[dict[str, Any]],
    slot_selections: dict[str, str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Deterministically assemble grounded_text from diff_slots and model selections.
    Because only verbatim ASR option strings can be selected, LLM hallucination cannot
    enter grounded_text.
    """
    selections = slot_selections or {}
    parts: list[str] = []
    attribution: list[dict[str, Any]] = []

    for item in diff_slots:
        if item["type"] == "fixed":
            txt = item["text"]
            if txt:
                parts.append(txt)
                attribution.append({"span": txt, "supported_by": item["supported_by"]})
        else:
            sid = item["slot_id"]
            opts: dict[str, str] = item["options"]
            chosen_model = selections.get(sid, item["default_model"])
            if chosen_model not in opts:
                chosen_model = item["default_model"]
            txt = opts.get(chosen_model, "")
            if txt:
                # Find all models that match the chosen option under whitelist equivalence
                chosen_toks = content_tokens(txt)
                supporters = [
                    m
                    for m, cand in opts.items()
                    if are_tokens_whitelisted_equivalent(chosen_toks, content_tokens(cand))[0]
                ]
                parts.append(txt)
                attribution.append(
                    {
                        "span": txt,
                        "slot_id": sid,
                        "selected_model": chosen_model,
                        "supported_by": supporters or [chosen_model],
                    }
                )

    return "".join(parts), attribution


def analyze_segment_risk(
    texts_by_model: dict[str, str],
    *,
    anomaly_type: str = "none",
    asr_mode: str = "3-way",
) -> RiskAnalysisResult:
    """
    Stage 1 (pre-merge) strict risk analysis using SudachiPy reading kana,
    whitelist-only diff ignoring, and unconditional RED on sentence-final predicate / polarity / number diffs.
    """
    active_models = [m for m in ("haas", "whisper", "sarashina") if m in texts_by_model]
    if asr_mode == "2-way" and len(active_models) > 2:
        active_models = [m for m in active_models if m != "sarashina"]
    elif asr_mode == "1-way":
        active_models = active_models[:1]

    filtered_texts = {m: texts_by_model.get(m, "") for m in active_models}
    diff_slots = build_diff_slots(filtered_texts)
    grounded_text, source_attribution = assemble_grounded_text(diff_slots)

    # 1-way mode cannot cross-check -> always YELLOW (or RED on anomaly)
    if len(active_models) < 2:
        risk: Literal["GREEN", "YELLOW", "RED"] = "RED" if anomaly_type != "none" else "YELLOW"
        return RiskAnalysisResult(
            min_kana_sim=1.0,
            max_kana_sim=1.0,
            pre_merge_risk=risk,
            post_merge_risk=risk,
            non_whitelist_diffs=[],
            diff_slots=diff_slots,
            grounded_text=grounded_text,
            source_attribution=source_attribution,
        )

    pair_sims: list[float] = []
    all_diffs: list[NonWhitelistDiff] = []

    for m_a, m_b in combinations(active_models, 2):
        sim, diffs = _compare_pair(m_a, filtered_texts[m_a], m_b, filtered_texts[m_b])
        pair_sims.append(sim)
        all_diffs.extend(diffs)

    min_sim = min(pair_sims) if pair_sims else 1.0
    max_sim = max(pair_sims) if pair_sims else 1.0

    # Mutually exclusive Stage 1 risk classification
    has_red_diff = any(d.severity == "RED" for d in all_diffs)
    has_anomaly = anomaly_type in ("anchor_omission_suspect", "phantom_suspect")
    three_way_all_disagree = len(active_models) >= 3 and max_sim < 0.85
    two_way_low_sim = len(active_models) == 2 and min_sim < 0.90

    if has_anomaly or has_red_diff or three_way_all_disagree or two_way_low_sim:
        pre_risk: Literal["GREEN", "YELLOW", "RED"] = "RED"
    elif len(all_diffs) > 0:
        pre_risk = "YELLOW"
    else:
        pre_risk = "GREEN"

    return RiskAnalysisResult(
        min_kana_sim=min_sim,
        max_kana_sim=max_sim,
        pre_merge_risk=pre_risk,
        post_merge_risk=pre_risk,
        non_whitelist_diffs=[d.to_dict() for d in all_diffs],
        diff_slots=diff_slots,
        grounded_text=grounded_text,
        source_attribution=source_attribution,
    )
