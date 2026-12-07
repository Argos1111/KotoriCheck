from __future__ import annotations

import json
from typing import Any

from app.adapters.llm_adapters import OpenAICompatibleLLMAdapter, create_llm_adapter
from app.config import Settings
from app.db.repository import Repository
from app.policy import evaluate_policy

_DRAFT_CLAIM_SYSTEM_PROMPT = """あなたはファクトチェック支援の主張（Claim）抽出アシスタントです。
渡されたタイムスタンプ付き文字起こしセグメント一覧から、**客観的な真偽検証が可能な事実命題（fact）** と、
検証対象外の主観・感想・予測（opinion）を見分け、検証候補となる主張を抽出してください。

ルール:
1. 具体的な数値・価格・スペック・出来事・統計・制度・因果関係など、一次情報と照合できる主張を `claim_type: "fact"` として抽出する。
2. 単なる挨拶・相づち・進行トークは抽出しない。
3. 各主張には必ず根拠となった `segment_ids`（入力に存在するセグメントIDの配列）を紐づけること。
4. 話者の実名や個人特定情報を外した検索用客観命題（`anonymized_query_text`）も併せて作成すること。
5. 思考プロセスは簡潔にとどめ、必ず最後まで完全なJSONを出力すること。

必ず以下のJSON形式のみを出力してください:
{
  "claims": [
    {
      "segment_ids": ["seg_xxxx", "seg_yyyy"],
      "claim_text": "RTX 5090単体の価格が100万円を超えた製品が出ている",
      "anonymized_query_text": "NVIDIA GeForce RTX 5090 単体価格 100万円超 製品",
      "claim_type": "fact"
    }
  ]
}
"""

_ANONYMIZE_CLAIM_SYSTEM_PROMPT = """あなたはファクトチェック用のクエリ匿名化アシスタントです。
人間が音声聴取して確定した発言（verified_text）と前後文脈から、以下をJSONで出力してください:
1. `claim_text`: 確定発言を正確に反映した検証対象の事実命題（1文）
2. `anonymized_query_text`: 話者の実名や個人特定情報を完全に除いた、Web一次情報検索用の客観命題

必ず以下のJSON形式のみを出力してください:
{
  "claim_text": "...",
  "anonymized_query_text": "..."
}
"""


class ClaimExtractorService:
    """2-Stage Claim extraction: Stage A (draft triage on unverified text) -> Stage B (finalized on Verified text)."""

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
    ) -> OpenAICompatibleLLMAdapter:
        if self.llm_adapter_override is not None:
            return self.llm_adapter_override
        policy = evaluate_policy(self.settings, profile)
        if not policy.allowed_merge_llm_ids:
            raise RuntimeError(f"プロファイル {profile} でClaim抽出に許可されたLLMがありません。")
        chosen_id = provider_id_override or policy.allowed_merge_llm_ids[0]
        if chosen_id not in policy.allowed_merge_llm_ids:
            raise RuntimeError(f"LLM '{chosen_id}' はプロファイル {profile} で禁止されています。")
        return create_llm_adapter(chosen_id, self.settings.llm_providers[chosen_id])

    async def extract_draft_claims(
        self,
        project_id: str,
        *,
        provider_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Stage A: Extract draft claims from Pass 1 / merged text to mark even GREEN segments as must-listen."""
        project = await self.repo.get_project(project_id)
        if not project:
            raise ValueError(f"Project not found: {project_id}")

        segments = await self.repo.list_segments(project_id)
        if not segments:
            return []

        adapter = self._resolve_adapter(project["sensitivity_profile"], provider_id)
        seg_by_id = {s["id"]: s for s in segments}

        lines = []
        for s in segments:
            txt = (
                s.get("final_verified_text")
                or s.get("grounded_text")
                or s.get("sarashina_text")
                or s.get("whisper_text")
                or s.get("haas_text")
                or ""
            ).strip()
            if not txt:
                continue
            lines.append(
                f"[{s['id']} | {s['start_sec']:.2f}s-{s['end_sec']:.2f}s] {txt}"
            )

        user_prompt = "以下の文字起こしから検証候補となる事実命題（draft claims）を抽出してください:\n\n" + "\n".join(
            lines
        )
        max_tok = 8192 if adapter.config.capabilities.supports_thinking_trace else 2048
        resp = await adapter.chat_json(
            system_prompt=_DRAFT_CLAIM_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
            max_tokens=max_tok,
        )

        await self.repo.log_raw_api_run(
            project_id=project_id,
            stage="draft_claim_extract",
            provider_id=resp.provider_id,
            model_name=resp.model_name,
            request_meta=resp.request_meta,
            raw_response={
                "thinking_trace": resp.thinking_trace,
                "content": resp.content,
                "parsed_json": resp.parsed_json,
            },
            latency_ms=resp.latency_ms,
        )

        parsed = resp.parsed_json if isinstance(resp.parsed_json, dict) else {}
        raw_claims = parsed.get("claims") if isinstance(parsed.get("claims"), list) else []

        drafts: list[dict[str, Any]] = []
        for item in raw_claims:
            if not isinstance(item, dict):
                continue
            claim_text = str(item.get("claim_text") or "").strip()
            if not claim_text:
                continue
            raw_sids = item.get("segment_ids")
            if not isinstance(raw_sids, list):
                continue
            valid_sids = [str(sid) for sid in raw_sids if str(sid) in seg_by_id]
            if not valid_sids:
                continue

            linked_segs = [seg_by_id[sid] for sid in valid_sids]
            start_sec = min(float(s["start_sec"]) for s in linked_segs)
            end_sec = max(float(s["end_sec"]) for s in linked_segs)
            all_verified = all(
                s["human_status"] == "verified" and s["speaker_verified"] for s in linked_segs
            )

            # Build +/-30s surrounding context
            surrounding = self._collect_surrounding_context(segments, start_sec, end_sec, window_sec=30.0)

            drafts.append(
                {
                    "segment_ids": valid_sids,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "uttered_date": project.get("uttered_date"),
                    "claim_text": claim_text,
                    "anonymized_query_text": str(item.get("anonymized_query_text") or claim_text).strip(),
                    "surrounding_context": surrounding,
                    "claim_type": str(item.get("claim_type") or "fact"),
                    "all_segments_verified": all_verified,
                }
            )

        return await self.repo.replace_draft_claims(project_id, drafts)

    def _collect_surrounding_context(
        self,
        all_segments: list[dict[str, Any]],
        start_sec: float,
        end_sec: float,
        window_sec: float = 30.0,
    ) -> str:
        lo = start_sec - window_sec
        hi = end_sec + window_sec
        lines = []
        for s in all_segments:
            if float(s["end_sec"]) >= lo and float(s["start_sec"]) <= hi:
                txt = (
                    s.get("final_verified_text")
                    or s.get("grounded_text")
                    or s.get("haas_text")
                    or ""
                ).strip()
                if txt:
                    spk = s.get("speaker_name") or s.get("speaker_role") or "話者未確定"
                    lines.append(f"[{s['start_sec']:.1f}s-{s['end_sec']:.1f}s {spk}] {txt}")
        return "\n".join(lines)

    async def finalize_claim(
        self,
        claim_id: str,
        *,
        provider_id: str | None = None,
    ) -> dict[str, Any]:
        """Stage B: Promote a draft claim to 'final' ONLY after all linked segments are Verified + speaker-verified."""
        claim = await self.repo.get_claim(claim_id)
        if not claim:
            raise ValueError(f"Claim not found: {claim_id}")

        project = await self.repo.get_project(claim["project_id"])
        assert project is not None
        all_segments = await self.repo.list_segments(claim["project_id"])
        seg_by_id = {s["id"]: s for s in all_segments}

        linked = [seg_by_id[sid] for sid in claim["segment_ids"] if sid in seg_by_id]
        unverified = [
            s["id"]
            for s in linked
            if s["human_status"] != "verified" or not s["speaker_verified"]
        ]
        if unverified or not linked:
            raise ValueError(
                "正式Claimとして確定するには、紐づく全セグメント（GREEN含む）の音声聴取・話者確定（Verified）が必須です。"
            )

        verified_texts = [s["final_verified_text"] or "" for s in linked]
        speakers = sorted({s["speaker_name"] for s in linked if s.get("speaker_name")})
        speaker_str = " / ".join(speakers) if speakers else "不明"
        surrounding = self._collect_surrounding_context(
            all_segments, float(claim["start_sec"]), float(claim["end_sec"]), window_sec=30.0
        )

        # Refine claim_text & anonymized_query_text using verified human text via local LLM
        final_claim_text = claim["claim_text"]
        anonymized_query = claim.get("anonymized_query_text") or claim["claim_text"]

        try:
            adapter = self._resolve_adapter(project["sensitivity_profile"], provider_id)
            prompt = json.dumps(
                {
                    "original_draft_claim": claim["claim_text"],
                    "verified_utterances": verified_texts,
                    "speaker_name": speaker_str,
                    "uttered_date": project.get("uttered_date"),
                    "surrounding_context_30s": surrounding,
                },
                ensure_ascii=False,
                indent=2,
            )
            resp = await adapter.chat_json(
                system_prompt=_ANONYMIZE_CLAIM_SYSTEM_PROMPT,
                user_prompt=prompt,
                temperature=0.1,
                max_tokens=1024,
            )
            await self.repo.log_raw_api_run(
                project_id=claim["project_id"],
                stage="finalize_claim",
                provider_id=resp.provider_id,
                model_name=resp.model_name,
                request_meta={**resp.request_meta, "claim_id": claim_id},
                raw_response={
                    "thinking_trace": resp.thinking_trace,
                    "content": resp.content,
                    "parsed_json": resp.parsed_json,
                },
                latency_ms=resp.latency_ms,
            )
            if isinstance(resp.parsed_json, dict):
                if resp.parsed_json.get("claim_text"):
                    final_claim_text = str(resp.parsed_json["claim_text"]).strip()
                if resp.parsed_json.get("anonymized_query_text"):
                    anonymized_query = str(resp.parsed_json["anonymized_query_text"]).strip()
        except Exception:
            # Keep existing draft text if refinement fails; DB gate still enforces verification
            pass

        return await self.repo.finalize_claim(
            claim_id=claim_id,
            claim_text=final_claim_text,
            anonymized_query_text=anonymized_query,
            surrounding_context=surrounding,
            speaker_name=speaker_str,
            uttered_date=project.get("uttered_date"),
        )
