from __future__ import annotations

import json
from typing import Any, Literal

from rapidfuzz import fuzz

from app.adapters.llm_adapters import OpenAICompatibleLLMAdapter, create_llm_adapter
from app.config import Settings
from app.db.repository import Repository
from app.policy import evaluate_policy
from app.services.jp_nlp import reading_string

_QUOTE_VERIFY_SYSTEM_PROMPT = """あなたは「発言実在チェッカー（Quote Verification）」の厳格な監査アシスタントです。
ユーザーが確認したい引用・発言メモ（`query_quote`）が、文字起こし候補区間（`candidate_segments`：3系統ASRの生テキストと統合/確定テキスト）の中に
**実際に発言されているかどうか**を厳密に判定してください。

判定区分（`verdict`）は次の4つのいずれかを必ず選んでください:
- "verified_match": 発言が文字起こし内にほぼそのまま実在する（軽微な語尾や表記揺れの範囲内）
- "partial_or_paraphrase": 関連する発言はあるが、言い換え・誇張・前提の欠落・一部数値/語句のズレがある
- "contradicted_or_inverted": 文字起こし内では**逆のこと・否定**を述べている（例: 「〜していない」を「〜した」と逆転している等）
- "not_found_hallucination_suspect": 該当する発言が文字起こし候補に見当たらない（AIによる捏造・ハルシネーションの疑い）

重要ルール:
1. 根拠となった `matched_segment_ids` は必ず入力に存在するセグメントIDのみを指定すること（該当なしなら空配列 `[]`）。
2. 「実在する」と断定せず、必ず「文字起こし上のどの表現と一致/相違しているか」を簡潔に説明し、人間が音声を聴いて最終確認すべきポイント（`listen_focus`）を添えること。
3. 思考は簡潔に行い、必ず以下のJSON形式のみを出力してください:
{
  "verdict": "verified_match | partial_or_paraphrase | contradicted_or_inverted | not_found_hallucination_suspect",
  "matched_segment_ids": ["seg_xxxx"],
  "closest_transcript_excerpt": "最も近い文字起こし箇所の抜粋（該当なしなら空文字）",
  "explanation": "一致点・相違点・逆転の有無の簡潔な説明",
  "listen_focus": "音声再生時に人間が特に耳を澄ませて確認すべき語句やポイント"
}
"""


def _score_segment_against_quote(query: str, query_kana: str, seg: dict[str, Any]) -> float:
    """Compute surface + katakana fuzzy partial match score [0.0, 100.0] across all ASR lanes."""
    candidates = [
        seg.get("final_verified_text") or "",
        seg.get("grounded_text") or "",
        seg.get("haas_text") or "",
        seg.get("whisper_text") or "",
        seg.get("sarashina_text") or "",
    ]
    best = 0.0
    for txt in candidates:
        t = txt.strip()
        if not t:
            continue
        surf_score = float(fuzz.partial_ratio(query, t))
        if query_kana:
            t_kana = reading_string(t)
            kana_score = float(fuzz.partial_ratio(query_kana, t_kana)) if t_kana else 0.0
        else:
            kana_score = 0.0
        best = max(best, surf_score, kana_score)
    return round(best, 2)


def find_candidate_segments(
    segments: list[dict[str, Any]],
    query_quote: str,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Rank segments by surface + katakana partial similarity across all 3 ASR transcripts."""
    q = query_quote.strip()
    if not q or not segments:
        return []
    q_kana = reading_string(q)

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, seg in enumerate(segments):
        sc = _score_segment_against_quote(q, q_kana, seg)
        scored.append((sc, idx, seg))

    scored.sort(key=lambda x: (-x[0], x[1]))
    top_entries = scored[:top_k]

    # Also include immediately adjacent +/-1 segments of the #1 match for multi-sentence quotes
    selected_indices: set[int] = {idx for sc, idx, _ in top_entries if sc >= 25.0}
    if top_entries and top_entries[0][0] >= 35.0:
        best_idx = top_entries[0][1]
        for neighbor in (best_idx - 1, best_idx + 1):
            if 0 <= neighbor < len(segments):
                selected_indices.add(neighbor)

    if not selected_indices:
        # Still provide top 3 weakly matching segments so LLM can inspect and confirm absence
        selected_indices = {idx for _, idx, _ in top_entries[:3]}

    score_map = {idx: sc for sc, idx, _ in scored}
    ordered = sorted(selected_indices)
    results = []
    for idx in ordered:
        seg = segments[idx]
        results.append(
            {
                "segment_id": seg["id"],
                "seq_index": seg["seq_index"],
                "start_sec": seg["start_sec"],
                "end_sec": seg["end_sec"],
                "match_score": score_map.get(idx, 0.0),
                "human_status": seg.get("human_status", "unverified"),
                "speaker_name": seg.get("speaker_name"),
                "post_merge_risk": seg.get("post_merge_risk", "GREEN"),
                "final_verified_text": seg.get("final_verified_text"),
                "grounded_text": seg.get("grounded_text", ""),
                "haas_text": seg.get("haas_text", ""),
                "whisper_text": seg.get("whisper_text", ""),
                "sarashina_text": seg.get("sarashina_text", ""),
            }
        )
    return results


class QuoteVerifierService:
    """
    Checks whether a quoted/claimed utterance actually exists in the project's multi-ASR transcripts,
    returning timestamped candidate segments for one-click audio playback verification.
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

    def _resolve_adapter(
        self, profile: str, provider_id_override: str | None = None
    ) -> OpenAICompatibleLLMAdapter | None:
        if self.llm_adapter_override is not None:
            return self.llm_adapter_override
        policy = evaluate_policy(self.settings, profile)
        if not policy.allowed_merge_llm_ids:
            return None
        chosen = provider_id_override or policy.allowed_merge_llm_ids[0]
        if chosen not in policy.allowed_merge_llm_ids:
            return None
        return create_llm_adapter(chosen, self.settings.llm_providers[chosen])

    async def verify_quote(
        self,
        project_id: str,
        query_quote: str,
        *,
        use_llm: bool = True,
        provider_id: str | None = None,
    ) -> dict[str, Any]:
        project = await self.repo.get_project(project_id)
        if not project:
            raise ValueError(f"Project not found: {project_id}")

        q = query_quote.strip()
        if not q:
            raise ValueError("確認したい発言テキストを入力してください。")

        segments = await self.repo.list_segments(project_id)
        candidates = find_candidate_segments(segments, q, top_k=8)
        seg_by_id = {s["id"]: s for s in segments}

        best_score = max((c["match_score"] for c in candidates), default=0.0)
        # Heuristic fallback verdict when LLM is disabled or unreachable
        verdict: Literal[
            "verified_match",
            "partial_or_paraphrase",
            "contradicted_or_inverted",
            "not_found_hallucination_suspect",
        ]
        if best_score >= 82.0:
            verdict = "verified_match"
        elif best_score >= 55.0:
            verdict = "partial_or_paraphrase"
        else:
            verdict = "not_found_hallucination_suspect"

        matched_ids = [c["segment_id"] for c in candidates if c["match_score"] >= max(50.0, best_score - 15.0)][:3]
        closest_excerpt = (
            candidates[0]["final_verified_text"] or candidates[0]["grounded_text"]
            if candidates and best_score >= 45.0
            else ""
        )
        explanation = (
            f"読みカナ・表層照合の最高類似度は {best_score:.1f}% です。該当区間の音声を再生して実在を確認してください。"
        )
        listen_focus = "否定語・数値・主語が引用文と一致しているか音声で確認してください。"
        llm_used = False
        llm_model: str | None = None

        if use_llm and candidates:
            adapter = self._resolve_adapter(project["sensitivity_profile"], provider_id)
            if adapter is not None:
                try:
                    user_prompt = json.dumps(
                        {
                            "query_quote": q,
                            "candidate_segments": candidates,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    max_tok = 4096 if adapter.config.capabilities.supports_thinking_trace else 1536
                    resp = await adapter.chat_json(
                        system_prompt=_QUOTE_VERIFY_SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        temperature=0.1,
                        max_tokens=max_tok,
                    )
                    await self.repo.log_raw_api_run(
                        project_id=project_id,
                        stage="quote_verify",
                        provider_id=resp.provider_id,
                        model_name=resp.model_name,
                        request_meta={**resp.request_meta, "query_quote": q},
                        raw_response={
                            "thinking_trace": resp.thinking_trace,
                            "content": resp.content,
                            "parsed_json": resp.parsed_json,
                        },
                        latency_ms=resp.latency_ms,
                    )
                    parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
                    valid_verdicts = {
                        "verified_match",
                        "partial_or_paraphrase",
                        "contradicted_or_inverted",
                        "not_found_hallucination_suspect",
                    }
                    if parsed.get("verdict") in valid_verdicts:
                        verdict = parsed["verdict"]
                        llm_used = True
                        llm_model = resp.model_name
                    raw_ids = parsed.get("matched_segment_ids")
                    if isinstance(raw_ids, list):
                        matched_ids = [str(sid) for sid in raw_ids if str(sid) in seg_by_id]
                    if parsed.get("closest_transcript_excerpt") is not None:
                        closest_excerpt = str(parsed["closest_transcript_excerpt"]).strip()
                    if parsed.get("explanation"):
                        explanation = str(parsed["explanation"]).strip()
                    if parsed.get("listen_focus"):
                        listen_focus = str(parsed["listen_focus"]).strip()
                except Exception as exc:
                    explanation += f"（LLM照合エラーのため文字列・読み照合結果を表示: {exc}）"

        matched_segments = []
        for sid in matched_ids:
            s = seg_by_id[sid]
            matched_segments.append(
                {
                    "id": s["id"],
                    "seq_index": s["seq_index"],
                    "start_sec": s["start_sec"],
                    "end_sec": s["end_sec"],
                    "human_status": s["human_status"],
                    "speaker_name": s.get("speaker_name"),
                    "post_merge_risk": s.get("post_merge_risk"),
                    "text": s.get("final_verified_text") or s.get("grounded_text") or s.get("haas_text") or "",
                }
            )

        all_matched_verified = bool(matched_segments) and all(
            m["human_status"] == "verified" for m in matched_segments
        )

        return {
            "query_quote": q,
            "verdict": verdict,
            "best_lexical_score": best_score,
            "llm_used": llm_used,
            "llm_model": llm_model,
            "closest_transcript_excerpt": closest_excerpt,
            "explanation": explanation,
            "listen_focus": listen_focus,
            "all_matched_segments_verified": all_matched_verified,
            "matched_segments": matched_segments,
            "top_candidates": candidates[:5],
        }
