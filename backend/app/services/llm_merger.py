from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import Callable
from typing import Any

from app.adapters.llm_adapters import OpenAICompatibleLLMAdapter, create_llm_adapter
from app.config import Settings
from app.db.repository import Repository
from app.policy import evaluate_policy
from app.services.risk_analyzer import analyze_segment_risk, assemble_grounded_text

_REAL_SLOTS = ("haas", "whisper", "sarashina")
_BLIND_ALIASES = ("asr_a", "asr_b", "asr_c")

_MERGE_BATCH_SYSTEM_PROMPT = """あなたは日本語音声認識（複数ASR）の厳格な校閲・統合アシスタントです。
入力には以下が含まれます：
- `global_transcript`: 音声全体の**未検証の暫定下書き**（全体の話題・専門領域・登場人物・前後の流れを把握するための参考文脈。機械認識のため誤変換を含み得るものであり、正解テキスト／原文ではありません。今回の校閲対象セグメントは先入観を防ぐため伏せられています）
- `targets`: 校閲対象となる複数セグメントの配列（各セグメントに独立した3系統の匿名ASR出力 `asr_a` / `asr_b` / `asr_c` と差分スロット `diff_slots` が入っています）

※ `asr_a` / `asr_b` / `asr_c` はブランド偏見を防ぐために毎回シャッフルされた仮名です。特定のラベル名を贔屓せず、必ず文脈・専門知識・日本語としてのもっともらしさで判断してください。

各対象セグメントについて、以下の2タスクを厳密に分離してJSONで出力してください。

【タスク1: スロット選択（slot_selections）―― 多数決ではなく「もっともらしさ」最優先】
各 `diff_slot` の `options`（`asr_a` / `asr_b` / `asr_c`）の中から、**全体文脈・専門知識・日本語の文法および標準表記として最ももっともらしいキー名**（`"asr_a"` / `"asr_b"` / `"asr_c"`）を1つだけ選んでください。
1. **少数派（1系統のみ）の正解を積極的に採用すること**:
   複数ASRは同じ箇所で2系統同時に「同音異義語への誤変換」「カタカナ逃げ」「当て字」「誤区切り」を起こし、**1系統だけ（少数派）が正しい表記を出している**ケースが頻繁に発生します。
   - 例: 政策の話題で `経済対策` vs `ケイザイ対策` vs `掲載対策` → 1系統のみでも最も自然な日本語表記である `経済対策` を選ぶ。
   - 例: 技術・製造の話題で `半導体` vs `反導体` → 票数にかかわらず文脈上正しい `半導体` を選ぶ。
   - 例: `ないと困る` vs `ナイト困る` → 日本語として意味が通る `ないと`（1系統のみでも）を選ぶ。
   2対1の票数（多数決）に引きずられず、文脈・意味・表記として明らかに正しい少数派があれば迷わずそちらを選んでください。
2. **スロットごとの独立評価（ハイブリッド採用）**:
   同一セグメント内でも、前半スロット (`slot_0`) は `asr_a` が正しく、後半スロット (`slot_1`) は `asr_c` が正しい（`asr_a` は後半が崩れている）といったケースは一般的です。他のスロットの誤認識に引きずられず、各スロットを独立して最ももっともらしい候補を選んでください。
3. **多数一致を使ってよいのはタイブレークのみ**:
   複数の選択肢が文脈・意味・表記の自然さの上で**同程度にもっともらしい場合**（例: 文末の「〜ですね」と「〜ですけど」のような口語ニュアンスの差や、文脈からは特定できない人名・固有名詞の差など）に限って、複数系統の一致を補助的なタイブレークとして使ってください。
4. **捏造禁止**:
   ここでは絶対に新しい単語を創作せず、必ずその `slot` の `options` に存在するキー名のみを指定してください。

【タスク2: 警告付き文脈補完（llm_inferences）】
全体文脈と音韻（発音）を照らした上で、以下のいずれかに該当する場合**のみ** `has_llm_inference: true` とし、本来発言している可能性が高い**複数候補（可能な限り2候補以上）**と Pass 2 再検証用の**同音おとり語（phonetic_distractor）**を別枠で提示してください：
  (a) 全ASR系統の出力がいずれも別字・当て字・誤変換であり、正しい漢字表記や専門用語・略語・固有名詞が**どの系統にも1つも含まれていない**場合
      （例: 「中古の計 / 中古の経緯」→ どの系統にも「中古の軽」が無い、「ディープ飼育 / D飼育」→ どの系統にも「DeepSeek」が無い）
  (b) 全系統とも発音に近い別の語に誤変換しており、全体文脈と音韻を照らすと本来の専門用語・略語・固有名詞を取りこぼしている疑いが強い場合
      ※特に「英字略語の1文字スペル誤り（L/R・B/V等の混同）」「本来の漢字1字がアルファベット1文字に化けているケース」「全系統が別々の当て字・不自然なカタカナ音訳に割れている専門用語・ツール名」は、一見それらしく見えても全系統ミスである可能性が高いため厳しく検証してください。
  (c) `slot_selections` の理由に「本来は『〇〇』の誤変換」と書きたくなり、その正しい表記がどのASR選択肢にも存在しない場合

※ `candidates[].text` には修正対象の短い語句（Pass 2 のキーワード検証用）、`candidates[].phrase` にはそのまま編集欄へ反映できる**当該セグメント全体の修正後テキスト**を必ず入れてください。
※ 少数派（1系統のみ）であっても、ASR選択肢のいずれかに正しい表記そのものが既に存在する場合（例: 正しい専門用語・固有名詞・漢字表記・型番がいずれかの系統に入っている場合）は、タスク1の `slot_selections` でその系統を選べば十分であり、余計な推測を行わず必ず `has_llm_inference: false` としてください。
※ 発音（音韻）と無関係な創作や、話者が述べていない主張の追加は厳禁です。思考は要点のみ極めて簡潔に行い、理由説明や余計な文字は省いて全 `targets` の `segment_id` を漏れなく含む最小限のJSONのみを出力してください（`has_llm_inference: false` のセグメントでは `llm_inferences` キーを省略してください）。

必ず以下のコンパクトなJSON形式のみを出力してください（説明文やマークダウン不要）:
{
  "results": [
    {
      "segment_id": "seg_normal",
      "slot_selections": {"slot_0": "asr_b", "slot_1": "asr_a"},
      "has_llm_inference": false
    },
    {
      "segment_id": "seg_inferred",
      "slot_selections": {"slot_0": "asr_b"},
      "has_llm_inference": true,
      "llm_inferences": [
        {
          "slot_id": "slot_0",
          "asr_variants": ["中古の計", "中古の経緯"],
          "candidates": [
            {
              "text": "中古の軽",
              "phrase": "中古の軽買えますよ",
              "confidence_rank": 1,
              "phonetic_note": "音韻『チュウコノケイ』一致",
              "context_reason": "価格感・車の話題から軽自動車と推定"
            },
            {
              "text": "中古の軽自動車",
              "phrase": "中古の軽自動車買えますよ",
              "confidence_rank": 2,
              "phonetic_note": "同文脈の展開候補",
              "context_reason": "車の価格比較"
            }
          ],
          "phonetic_distractor": "中古の計",
          "warning": "複数ASRとも認識が不安定なため、全体文脈と音韻からAIが複数候補を推定しました。必ず音声を聴いて確認してください。"
        }
      ]
    }
  ]
}
"""


def _build_blind_alias_map(project_id: str, batch_index: int) -> tuple[dict[str, str], dict[str, str]]:
    """
    Create a deterministic per-batch shuffled mapping between real ASR slots and blind aliases
    (asr_a / asr_b / asr_c) to prevent LLM self-preference or brand bias.
    """
    rng = random.Random(f"{project_id}:{batch_index}")
    slots = list(_REAL_SLOTS)
    rng.shuffle(slots)
    real_to_alias = {real: alias for real, alias in zip(slots, _BLIND_ALIASES)}
    alias_to_real = {alias: real for real, alias in real_to_alias.items()}
    return real_to_alias, alias_to_real


def _anonymize_pair_label(pair: str, real_to_alias: dict[str, str]) -> str:
    out = str(pair)
    for real, alias in real_to_alias.items():
        out = out.replace(real, alias)
    return out


def _fmt_mmss(sec: float) -> str:
    total = max(0, int(sec))
    return f"{total // 60}:{total % 60:02d}"


def _build_global_transcript_context(
    segments: list[dict[str, Any]],
    ctx_texts: list[str],
    batch_indices: list[int],
    *,
    max_chars: int = 14000,
) -> str:
    """
    Build the full-project rough transcript outline for global context.
    CRITICAL: Target segments in the current batch (`batch_indices`) are MASKED out of
    `global_transcript` so their pre-merge Pass 1 draft (majority/default ASR text) cannot
    leak into the LLM prompt as a faux "ground truth" answer key.
    For recordings <= max_chars (typically <= ~30 min), includes the entire recording;
    for longer recordings, includes intro + wide window around the batch + outro.
    """
    target_set = set(batch_indices)
    indexed_lines: list[tuple[int, str]] = []
    for idx, (seg, txt) in enumerate(zip(segments, ctx_texts)):
        if idx in target_set:
            indexed_lines.append(
                (
                    idx,
                    f"[#{seg['seq_index']:03d} {_fmt_mmss(seg['start_sec'])}] "
                    f"（← 今回の校閲対象: {seg['id']} / targets を参照）",
                )
            )
        elif txt:
            indexed_lines.append(
                (idx, f"[#{seg['seq_index']:03d} {_fmt_mmss(seg['start_sec'])}] {txt}")
            )

    lines = [ln for _, ln in indexed_lines]
    full = "\n".join(lines)
    if len(full) <= max_chars:
        return full

    # Long recording fallback: intro (~2500 chars) + centered batch window (~9000 chars) + outro (~1500 chars)
    intro_lines: list[str] = []
    intro_len = 0
    for ln in lines:
        if intro_len + len(ln) > 2500:
            break
        intro_lines.append(ln)
        intro_len += len(ln) + 1

    center_seg = (batch_indices[0] + batch_indices[-1]) // 2 if batch_indices else 0
    center = next((pos for pos, (orig_i, _) in enumerate(indexed_lines) if orig_i >= center_seg), len(lines) // 2)
    win_start = max(len(intro_lines), center - 45)
    win_end = min(len(lines), center + 46)
    win_lines: list[str] = []
    win_len = 0
    for ln in lines[win_start:win_end]:
        if win_len + len(ln) > 9000:
            break
        win_lines.append(ln)
        win_len += len(ln) + 1

    outro_lines: list[str] = []
    outro_len = 0
    for ln in reversed(lines[win_end:]):
        if outro_len + len(ln) > 1500:
            break
        outro_lines.append(ln)
        outro_len += len(ln) + 1
    outro_lines.reverse()

    parts = ["\n".join(intro_lines)]
    if win_lines:
        parts.append("... (中略) ...\n" + "\n".join(win_lines))
    if outro_lines:
        parts.append("... (中略) ...\n" + "\n".join(outro_lines))
    return "\n".join(parts)


def _build_blind_segment_payload(
    seg: dict[str, Any],
    real_to_alias: dict[str, str],
) -> dict[str, Any]:
    """Serialize a single target segment with all real ASR model names replaced by blind aliases."""
    raw_by_real = {
        "haas": seg.get("haas_text", ""),
        "whisper": seg.get("whisper_text", ""),
        "sarashina": seg.get("sarashina_text", ""),
    }
    blind_outputs: dict[str, str] = {}
    for alias in _BLIND_ALIASES:
        real = next(r for r, a in real_to_alias.items() if a == alias)
        blind_outputs[alias] = raw_by_real.get(real, "")

    blind_slots: list[dict[str, Any]] = []
    for s in seg.get("diff_slots", []):
        if s.get("type") != "slot":
            continue
        raw_opts = s.get("options") or {}
        blind_opts: dict[str, str] = {}
        for alias in _BLIND_ALIASES:
            real = next(r for r, a in real_to_alias.items() if a == alias)
            if real in raw_opts:
                blind_opts[alias] = raw_opts[real]
        blind_slots.append({"slot_id": s["slot_id"], "options": blind_opts})

    blind_diffs: list[dict[str, Any]] = []
    for d in seg.get("non_whitelist_diffs", []):
        if not isinstance(d, dict):
            continue
        item = dict(d)
        if "pair" in item:
            item["pair"] = _anonymize_pair_label(str(item["pair"]), real_to_alias)
        blind_diffs.append(item)

    return {
        "segment_id": seg["id"],
        "seq_index": seg["seq_index"],
        "time_range_sec": [round(seg["start_sec"], 2), round(seg["end_sec"], 2)],
        "speaker_hint": seg.get("speaker_name"),
        "anomaly_type": seg.get("anomaly_type", "none"),
        "gap_rms_dbfs": seg.get("gap_rms_dbfs"),
        "pre_merge_risk": seg.get("pre_merge_risk"),
        "asr_outputs": blind_outputs,
        "diff_slots": blind_slots,
        "non_whitelist_diffs": blind_diffs,
    }


def _build_batch_merge_user_prompt(
    global_transcript: str,
    batch_segs: list[dict[str, Any]],
    real_to_alias: dict[str, str],
) -> str:
    payload = {
        "global_transcript": global_transcript,
        "targets": [_build_blind_segment_payload(seg, real_to_alias) for seg in batch_segs],
    }
    return (
        "以下の全体コンテキスト（global_transcript）を踏まえ、`targets` の全セグメントについて "
        "`slot_selections` および必要時のみ `llm_inferences` をコンパクトなJSONの `results` 配列で出力してください。\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )


def _sanitize_inferences(raw_inferences: Any, seg: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate and normalize LLM inference entries, guaranteeing warnings and distractors."""
    if not isinstance(raw_inferences, list):
        return []
    cleaned: list[dict[str, Any]] = []
    for item in raw_inferences:
        if not isinstance(item, dict):
            continue
        raw_cands = item.get("candidates")
        if not isinstance(raw_cands, list) or not raw_cands:
            continue
        cands: list[dict[str, Any]] = []
        for rank_i, c in enumerate(raw_cands, start=1):
            if isinstance(c, str) and c.strip():
                cands.append(
                    {
                        "text": c.strip(),
                        "phrase": c.strip(),
                        "confidence_rank": rank_i,
                        "phonetic_note": "",
                        "context_reason": "",
                    }
                )
            elif isinstance(c, dict) and str(c.get("text") or "").strip():
                txt = str(c["text"]).strip()
                cands.append(
                    {
                        "text": txt,
                        "phrase": str(c.get("phrase") or txt).strip(),
                        "confidence_rank": int(c.get("confidence_rank") or rank_i),
                        "phonetic_note": str(c.get("phonetic_note") or "").strip(),
                        "context_reason": str(c.get("context_reason") or "").strip(),
                    }
                )
        if not cands:
            continue

        variants = item.get("asr_variants")
        if not isinstance(variants, list):
            variants = [
                t
                for t in (seg.get("haas_text"), seg.get("whisper_text"), seg.get("sarashina_text"))
                if t
            ]
        distractor = str(item.get("phonetic_distractor") or "").strip()
        warning = str(
            item.get("warning")
            or "複数ASRとも認識が不安定なため、全体文脈と音韻からAIが複数候補を推定しました。必ず音声を聴いて確認してください。"
        ).strip()

        cleaned.append(
            {
                "slot_id": str(item.get("slot_id") or "segment"),
                "asr_variants": [str(v) for v in variants],
                "candidates": cands,
                "phonetic_distractor": distractor or None,
                "warning": warning,
            }
        )
    return cleaned


def _extract_batch_result_map(
    parsed: Any,
    batch_segs: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """
    Extract segment_id -> result dict from batch JSON response.
    Also handles single-segment legacy responses gracefully for backwards compatibility.
    """
    if not isinstance(parsed, dict):
        return {}

    result_map: dict[str, dict[str, Any]] = {}
    raw_results = parsed.get("results")
    if isinstance(raw_results, list):
        for entry in raw_results:
            if isinstance(entry, dict) and entry.get("segment_id"):
                result_map[str(entry["segment_id"])] = entry
        if result_map:
            return result_map
    elif isinstance(raw_results, dict):
        for sid, entry in raw_results.items():
            if isinstance(entry, dict):
                result_map[str(sid)] = entry
        if result_map:
            return result_map

    # Single-segment fallback (e.g. if LLM omitted wrapper or legacy mock responded directly)
    if len(batch_segs) == 1 and (
        "slot_selections" in parsed or "has_llm_inference" in parsed or "llm_inferences" in parsed
    ):
        result_map[batch_segs[0]["id"]] = parsed
    return result_map


class LLMMergerService:
    """
    Executes Stage 2 LLM slot-selection merging (zero hallucination in grounded_text)
    and multi-candidate warning-flagged contextual inference using:
      1. Global transcript context (full-recording visibility)
      2. Batched requests (reduces API call count & rate-limit pressure)
      3. Per-batch shuffled blind ASR aliases (asr_a / asr_b / asr_c) to eliminate model-name bias
    """

    def __init__(
        self,
        settings: Settings,
        repo: Repository,
        llm_adapter_override: OpenAICompatibleLLMAdapter | None = None,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.llm_adapter_override = llm_adapter_override

    def _resolve_merge_adapter(
        self, profile: str, provider_id_override: str | None = None
    ) -> OpenAICompatibleLLMAdapter:
        if self.llm_adapter_override is not None:
            return self.llm_adapter_override

        policy = evaluate_policy(self.settings, profile)
        if not policy.allowed_merge_llm_ids:
            raise RuntimeError(
                f"プロファイル {profile} で文字起こし統合に許可されたLLMがありません。"
            )

        chosen_id = provider_id_override or policy.allowed_merge_llm_ids[0]
        if chosen_id not in policy.allowed_merge_llm_ids:
            reason = policy.blocked_merge_llm_reasons.get(chosen_id, "ポリシー違反")
            raise RuntimeError(f"LLM '{chosen_id}' はプロファイル {profile} で禁止されています: {reason}")

        return create_llm_adapter(chosen_id, self.settings.llm_providers[chosen_id])

    async def _apply_parsed_entry(
        self,
        seg: dict[str, Any],
        entry: dict[str, Any],
        alias_to_real: dict[str, str],
    ) -> dict[str, Any]:
        # 1. Map blind alias (asr_a / asr_b / asr_c) back to real internal slot name
        slot_selections: dict[str, str] = {}
        raw_sels = entry.get("slot_selections")
        if isinstance(raw_sels, list):
            for s_item in raw_sels:
                if isinstance(s_item, dict) and s_item.get("slot_id") and s_item.get("selected_model"):
                    raw_sel = str(s_item["selected_model"]).strip()
                    slot_selections[str(s_item["slot_id"])] = alias_to_real.get(raw_sel, raw_sel)
        elif isinstance(raw_sels, dict):
            for k, v in raw_sels.items():
                raw_sel = str(v).strip()
                slot_selections[str(k)] = alias_to_real.get(raw_sel, raw_sel)

        grounded_text, source_attribution = assemble_grounded_text(
            seg.get("diff_slots", []), slot_selections
        )

        # 2. Extract multi-candidate warning-flagged contextual inferences (kept separate from grounded_text)
        inferences = _sanitize_inferences(entry.get("llm_inferences"), seg)
        has_inference = bool(entry.get("has_llm_inference")) and len(inferences) > 0

        # 3. Stage 2 Risk Promotion: any LLM contextual inference promotes segment to RED (must listen!)
        pre_risk = seg.get("pre_merge_risk", "GREEN")
        post_risk = "RED" if has_inference else pre_risk

        return await self.repo.update_segment_merge(
            segment_id=seg["id"],
            grounded_text=grounded_text,
            source_attribution=source_attribution,
            has_llm_inference=has_inference,
            llm_inferences=inferences,
            post_merge_risk=post_risk,
        )

    async def _merge_batch(
        self,
        *,
        project_id: str,
        batch_index: int,
        adapter: OpenAICompatibleLLMAdapter,
        all_segments: list[dict[str, Any]],
        ctx_texts: list[str],
        batch_indices: list[int],
        allow_retry_missing: bool = True,
    ) -> list[dict[str, Any]]:
        batch_segs = [all_segments[i] for i in batch_indices]
        real_to_alias, alias_to_real = _build_blind_alias_map(project_id, batch_index)
        global_transcript = _build_global_transcript_context(all_segments, ctx_texts, batch_indices)
        user_prompt = _build_batch_merge_user_prompt(global_transcript, batch_segs, real_to_alias)

        # Scale output token budget with batch size so thinking + multi-segment JSON never truncates
        base_tok = 4096 if len(batch_segs) <= 3 else 8192
        max_tok = max(base_tok, 6144) if adapter.config.capabilities.supports_thinking_trace else base_tok

        resp = await adapter.chat_json(
            system_prompt=_MERGE_BATCH_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.15,
            max_tokens=max_tok,
        )

        await self.repo.log_raw_api_run(
            project_id=project_id,
            stage="llm_merge",
            provider_id=resp.provider_id,
            model_name=resp.model_name,
            request_meta={
                **resp.request_meta,
                "batch_index": batch_index,
                "batch_size": len(batch_segs),
                "segment_ids": [s["id"] for s in batch_segs],
                "seq_indices": [s["seq_index"] for s in batch_segs],
                "asr_alias_map": alias_to_real,
            },
            raw_response={
                "thinking_trace": resp.thinking_trace,
                "content": resp.content,
                "parsed_json": resp.parsed_json,
            },
            latency_ms=resp.latency_ms,
        )

        result_map = _extract_batch_result_map(resp.parsed_json, batch_segs)
        updated: list[dict[str, Any]] = []
        missing_indices: list[int] = []

        for seg_idx, seg in zip(batch_indices, batch_segs):
            entry = result_map.get(seg["id"])
            if entry is None:
                missing_indices.append(seg_idx)
            else:
                updated.append(await self._apply_parsed_entry(seg, entry, alias_to_real))

        # Retry any omitted segments in smaller chunks (size 3), then fallback safely to code defaults
        if missing_indices and allow_retry_missing and len(batch_segs) > 1:
            sub_size = min(3, max(1, len(missing_indices)))
            for sub_pos in range(0, len(missing_indices), sub_size):
                sub_idxs = missing_indices[sub_pos : sub_pos + sub_size]
                sub_updated = await self._merge_batch(
                    project_id=project_id,
                    batch_index=batch_index * 100 + sub_pos + 1,
                    adapter=adapter,
                    all_segments=all_segments,
                    ctx_texts=ctx_texts,
                    batch_indices=sub_idxs,
                    allow_retry_missing=False,
                )
                updated.extend(sub_updated)
        elif missing_indices:
            for seg_idx in missing_indices:
                seg = all_segments[seg_idx]
                updated.append(await self._apply_parsed_entry(seg, {}, alias_to_real))

        return updated

    async def _refresh_stage1_risk(
        self,
        project: dict[str, Any],
        segments: list[dict[str, Any]],
        target_id_set: set[str] | None,
    ) -> list[dict[str, Any]]:
        """
        Re-run deterministic Stage 1 risk analysis & diff_slots extraction from stored raw ASR texts
        so projects transcribed before NLP/risk-analyzer improvements immediately receive updated
        diff_slots (e.g., katakana-vs-kanji/hiragana homophones) without re-running Pass 1 ASR APIs.
        Never modifies human verification columns (human_status, final_verified_text, verified_turns).
        """
        asr_mode = project.get("asr_mode", "3-way")
        has_haas = any(s.get("haas_text", "").strip() for s in segments)
        has_whisper = any(s.get("whisper_text", "").strip() for s in segments)
        has_sarashina = any(s.get("sarashina_text", "").strip() for s in segments)

        active_slots: list[str] = []
        if asr_mode == "3-way":
            active_slots = ["haas", "whisper", "sarashina"]
        elif asr_mode == "2-way":
            for slot, present in (("haas", has_haas), ("whisper", has_whisper), ("sarashina", has_sarashina)):
                if present and len(active_slots) < 2:
                    active_slots.append(slot)
            if not active_slots:
                active_slots = ["haas", "whisper"]
        else:
            for slot, present in (("whisper", has_whisper), ("haas", has_haas), ("sarashina", has_sarashina)):
                if present:
                    active_slots = [slot]
                    break
            if not active_slots:
                active_slots = ["whisper"]

        changed = False
        for seg in segments:
            if target_id_set is not None and seg["id"] not in target_id_set:
                continue
            texts_by_model = {slot: seg.get(f"{slot}_text", "") for slot in active_slots}
            if not any(v.strip() for v in texts_by_model.values()):
                continue
            risk = analyze_segment_risk(
                texts_by_model,
                anomaly_type=seg.get("anomaly_type", "none"),
                asr_mode=asr_mode,
            )
            if (
                seg.get("diff_slots") != risk.diff_slots
                or seg.get("non_whitelist_diffs") != risk.non_whitelist_diffs
                or seg.get("pre_merge_risk") != risk.pre_merge_risk
            ):
                await self.repo.update_segment_stage1_analysis(
                    segment_id=seg["id"],
                    min_kana_sim=risk.min_kana_sim,
                    max_kana_sim=risk.max_kana_sim,
                    pre_merge_risk=risk.pre_merge_risk,
                    post_merge_risk="RED" if seg.get("has_llm_inference") else risk.pre_merge_risk,
                    non_whitelist_diffs=risk.non_whitelist_diffs,
                    diff_slots=risk.diff_slots,
                    grounded_text=risk.grounded_text,
                    source_attribution=risk.source_attribution,
                )
                changed = True

        return await self.repo.list_segments(project["id"]) if changed else segments

    async def run_project_merge(
        self,
        project_id: str,
        *,
        provider_id: str | None = None,
        segment_ids: list[str] | None = None,
        include_green: bool = False,
        batch_size: int = 12,
        max_concurrency: int | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        project = await self.repo.get_project(project_id)
        if not project:
            raise ValueError(f"Project not found: {project_id}")

        adapter = self._resolve_merge_adapter(project["sensitivity_profile"], provider_id)
        if max_concurrency is not None:
            effective_concurrency = max_concurrency
        elif adapter.config.data_policy.execution_axis == "local":
            effective_concurrency = 1
        elif adapter.provider_id == "sarashina_llm":
            effective_concurrency = 10
        else:
            effective_concurrency = 4
        effective_batch_size = max(1, batch_size)
        t_start = time.monotonic()

        def _emit(
            phase: str,
            *,
            completed_batches: int = 0,
            total_batches: int = 0,
            in_flight_batches: int = 0,
            completed_segments: int = 0,
            total_segments: int = 0,
            inferred_count: int = 0,
            message: str = "",
        ) -> None:
            if progress_callback is None:
                return
            pct = (
                100
                if phase == "done"
                else (
                    int(round((completed_segments / total_segments) * 100))
                    if total_segments > 0
                    else 0
                )
            )
            progress_callback(
                {
                    "project_id": project_id,
                    "phase": phase,
                    "provider_id": adapter.provider_id,
                    "provider_name": adapter.config.display_name,
                    "model_name": adapter.config.model,
                    "completed_batches": completed_batches,
                    "total_batches": total_batches,
                    "in_flight_batches": in_flight_batches,
                    "completed_segments": completed_segments,
                    "total_segments": total_segments,
                    "inferred_count": inferred_count,
                    "concurrency": effective_concurrency,
                    "percent": pct,
                    "elapsed_sec": round(time.monotonic() - t_start, 1),
                    "message": message,
                }
            )

        _emit("preparing", message="差分スロットを確認しています...")

        segments = await self.repo.list_segments(project_id)
        if not segments:
            _emit("done", message="対象区間がありません")
            return {
                "project_id": project_id,
                "llm_provider": adapter.provider_id,
                "model_name": adapter.config.model,
                "batch_count": 0,
                "merged_count": 0,
                "inferred_count": 0,
                "segments": [],
            }

        target_id_set = set(segment_ids) if segment_ids else None
        segments = await self._refresh_stage1_risk(project, segments, target_id_set)

        # Build full-project rough transcript lines for global context (targets are masked per batch)
        ctx_texts = [
            s.get("final_verified_text")
            or s.get("grounded_text")
            or s.get("whisper_text")
            or s.get("sarashina_text")
            or s.get("haas_text")
            or ""
            for s in segments
        ]

        target_indices: list[int] = []
        for idx, s in enumerate(segments):
            if target_id_set is not None:
                if s["id"] in target_id_set:
                    target_indices.append(idx)
                continue
            has_slots = any(slot.get("type") == "slot" for slot in s.get("diff_slots", []))
            needs_merge = include_green or has_slots
            if needs_merge:
                target_indices.append(idx)

        batches: list[list[int]] = [
            target_indices[i : i + effective_batch_size]
            for i in range(0, len(target_indices), effective_batch_size)
        ]

        total_batches = len(batches)
        total_segments = len(target_indices)
        completed_batches = 0
        completed_segments = 0
        in_flight_batches = 0
        inferred_so_far = 0

        _emit(
            "running",
            total_batches=total_batches,
            total_segments=total_segments,
            message=f"{total_segments}件（{total_batches}バッチ・最大{effective_concurrency}並列）の照合を開始しました",
        )

        sem = asyncio.Semaphore(max(1, effective_concurrency))

        async def _run_batch(b_idx: int, b_indices: list[int]) -> list[dict[str, Any]]:
            nonlocal completed_batches, completed_segments, in_flight_batches, inferred_so_far
            async with sem:
                in_flight_batches += 1
                _emit(
                    "running",
                    completed_batches=completed_batches,
                    total_batches=total_batches,
                    in_flight_batches=in_flight_batches,
                    completed_segments=completed_segments,
                    total_segments=total_segments,
                    inferred_count=inferred_so_far,
                    message=f"{in_flight_batches}バッチ同時処理中...",
                )
                try:
                    batch_out = await self._merge_batch(
                        project_id=project_id,
                        batch_index=b_idx,
                        adapter=adapter,
                        all_segments=segments,
                        ctx_texts=ctx_texts,
                        batch_indices=b_indices,
                    )
                finally:
                    in_flight_batches = max(0, in_flight_batches - 1)

                completed_batches += 1
                completed_segments += len(batch_out)
                inferred_so_far += sum(1 for s in batch_out if s.get("has_llm_inference"))
                _emit(
                    "running",
                    completed_batches=completed_batches,
                    total_batches=total_batches,
                    in_flight_batches=in_flight_batches,
                    completed_segments=completed_segments,
                    total_segments=total_segments,
                    inferred_count=inferred_so_far,
                    message=f"{completed_batches} / {total_batches} バッチ完了（{completed_segments} / {total_segments}件）",
                )
                return batch_out

        batch_results = await asyncio.gather(
            *[_run_batch(b_idx, b_indices) for b_idx, b_indices in enumerate(batches)]
        )
        merged_segs = [s for group in batch_results for s in group]
        inferred_count = sum(1 for s in merged_segs if s.get("has_llm_inference"))

        all_segs = await self.repo.list_segments(project_id)
        counts = {"GREEN": 0, "YELLOW": 0, "RED": 0}
        for s in all_segs:
            r = s.get("post_merge_risk", "GREEN")
            if r in counts:
                counts[r] += 1

        _emit(
            "done",
            completed_batches=total_batches,
            total_batches=total_batches,
            in_flight_batches=0,
            completed_segments=total_segments,
            total_segments=total_segments,
            inferred_count=inferred_count,
            message="AI照合・補完が完了しました",
        )

        return {
            "project_id": project_id,
            "llm_provider": adapter.provider_id,
            "model_name": adapter.config.model,
            "batch_count": len(batches),
            "batch_size": effective_batch_size,
            "merged_count": len(merged_segs),
            "inferred_count": inferred_count,
            "post_merge_risk_counts": counts,
            "segments": all_segs,
        }
