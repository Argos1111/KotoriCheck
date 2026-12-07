from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from app.adapters.base import ASRResult, BaseASRAdapter, SegmentTimestamp, WordTimestamp
from app.adapters.llm_adapters import LLMResponse, OpenAICompatibleLLMAdapter
from app.config import load_settings
from app.db.repository import Repository
from app.main import create_app
from app.services.llm_merger import LLMMergerService
from app.services.risk_analyzer import analyze_segment_risk


class _BatchBlindMockLLM(OpenAICompatibleLLMAdapter):
    def __init__(self, config, *, omit_first_in_first_batch: bool = False):
        super().__init__("sarashina_llm", config)
        self.calls: list[dict[str, Any]] = []
        self._omit_first = omit_first_in_first_batch

    async def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        use_json_mode: bool = True,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        self.calls.append({"system": system_prompt, "user": user_prompt})
        # Extract JSON body from user_prompt
        json_start = user_prompt.find("{")
        payload = json.loads(user_prompt[json_start:])
        targets = payload["targets"]

        results = []
        for idx, t in enumerate(targets):
            if self._omit_first and len(self.calls) == 1 and idx == 0:
                continue
            sels = []
            for slot in t["diff_slots"]:
                # Pick whichever blind alias contains "山川" (proving reverse alias mapping works!)
                chosen = None
                for alias, opt_text in slot["options"].items():
                    if "山川" in opt_text:
                        chosen = alias
                        break
                if not chosen:
                    chosen = sorted(slot["options"].keys())[0]
                sels.append({"slot_id": slot["slot_id"], "selected_model": chosen, "reason": "global context"})
            results.append(
                {
                    "segment_id": t["segment_id"],
                    "all_asr_models_plausible": True,
                    "plausibility_audit": "ok",
                    "slot_selections": sels,
                    "has_llm_inference": False,
                    "llm_inferences": [],
                }
            )

        out = {"results": results}
        return LLMResponse(
            provider_id="sarashina_llm",
            model_name=self.config.model,
            content=json.dumps(out, ensure_ascii=False),
            thinking_trace="mock batch thinking",
            parsed_json=out,
            raw_response={"mock": True},
            latency_ms=20,
            request_meta={"mock": True, "reasoning_effort": "low"},
        )


def test_batched_merge_uses_global_context_blind_aliases_and_reduces_calls(tmp_path: Path):
    import asyncio

    async def _run() -> None:
        settings = load_settings()
        db_path = tmp_path / "batch_blind.db"
        repo = Repository(db_path)
        await repo.init()

        proj = await repo.create_project(
            project_id="proj_batch_test",
            title="バッチ＆仮名化テスト",
            sensitivity_profile="public_open",
            asr_mode="3-way",
            uttered_date="2026-12-05",
            source_media_path=str(tmp_path / "src.wav"),
            normalized_wav_path=str(tmp_path / "norm.wav"),
            compressed_audio_path=None,
            duration_sec=60.0,
            policy_decision={},
        )

        # Build 15 segments: Seg 0 is GREEN intro with speaker name; Seg 1..14 have RED diff (山川 vs 山中)
        seg_dicts = []
        r0 = analyze_segment_risk(
            {"whisper": "冒頭イントロ番組名はニュース井戸端です", "haas": "冒頭イントロ番組名はニュース井戸端です", "sarashina": "冒頭イントロ番組名はニュース井戸端です"}
        )
        seg_dicts.append(
            {
                "id": "seg_00",
                "seq_index": 0,
                "start_sec": 0.0,
                "end_sec": 3.0,
                "whisper_text": "冒頭イントロ番組名はニュース井戸端です",
                "haas_text": "冒頭イントロ番組名はニュース井戸端です",
                "sarashina_text": "冒頭イントロ番組名はニュース井戸端です",
                "anomaly_type": "none",
                "min_kana_sim": r0.min_kana_sim,
                "max_kana_sim": r0.max_kana_sim,
                "pre_merge_risk": r0.pre_merge_risk,
                "post_merge_risk": r0.pre_merge_risk,
                "non_whitelist_diffs": r0.non_whitelist_diffs,
                "diff_slots": r0.diff_slots,
                "grounded_text": r0.grounded_text,
                "source_attribution": r0.source_attribution,
            }
        )

        for i in range(1, 15):
            wx = f"発言{i}は山川が担当します"
            hs = f"発言{i}は山中が担当します"
            sr = f"発言{i}は山川が担当します"
            ri = analyze_segment_risk({"whisper": wx, "haas": hs, "sarashina": sr})
            seg_dicts.append(
                {
                    "id": f"seg_{i:02d}",
                    "seq_index": i,
                    "start_sec": float(i * 3),
                    "end_sec": float(i * 3 + 2.5),
                    "whisper_text": wx,
                    "haas_text": hs,
                    "sarashina_text": sr,
                    "anomaly_type": "none",
                    "min_kana_sim": ri.min_kana_sim,
                    "max_kana_sim": ri.max_kana_sim,
                    "pre_merge_risk": ri.pre_merge_risk,
                    "post_merge_risk": ri.pre_merge_risk,
                    "non_whitelist_diffs": ri.non_whitelist_diffs,
                    "diff_slots": ri.diff_slots,
                    "grounded_text": ri.grounded_text,
                    "source_attribution": ri.source_attribution,
                }
            )
        await repo.replace_segments(proj["id"], seg_dicts)

        mock_llm = _BatchBlindMockLLM(settings.llm_providers["sarashina_llm"])
        merger = LLMMergerService(settings, repo, llm_adapter_override=mock_llm)
        res = await merger.run_project_merge(proj["id"], batch_size=12, max_concurrency=1)

        # 14 RED segments with batch_size=12 -> only 2 API calls (12 + 2), NOT 14!
        assert res["batch_count"] == 2
        assert res["merged_count"] == 14
        assert len(mock_llm.calls) == 2

        # Verify ZERO real ASR model names or default_model leaked into any prompt,
        # and verify target segments in each batch are MASKED inside global_transcript (no self-leakage!)
        for batch_i, call in enumerate(mock_llm.calls):
            combined = (call["system"] + "\n" + call["user"]).lower()
            assert "whisper" not in combined
            assert "haas" not in combined
            assert "sarashina" not in combined
            assert "default_model" not in combined
            assert "asr_a" in combined and "asr_b" in combined and "asr_c" in combined

            payload = json.loads(call["user"][call["user"].find("{") :])
            gt = payload["global_transcript"]
            target_sids = {t["segment_id"] for t in payload["targets"]}
            # Non-target Seg 0 GREEN intro is always visible in global_transcript
            assert "冒頭イントロ番組名はニュース井戸端です" in gt
            # Every target segment in this batch must be masked in global_transcript
            for sid in target_sids:
                assert f"今回の校閲対象: {sid}" in gt
            if batch_i == 0:
                # Seg 14 is outside batch 1 -> visible in global_transcript; Seg 1 is inside batch 1 -> masked
                assert "発言14は山川が担当します" in gt
                assert "発言1は山川が担当します" not in gt
            else:
                # Seg 1 is outside batch 2 -> visible; Seg 14 is inside batch 2 -> masked
                assert "発言1は山川が担当します" in gt
                assert "発言14は山川が担当します" not in gt

        # Verify blind aliases were mapped back accurately so every segment got 山川!
        updated = await repo.list_segments(proj["id"])
        for seg in updated[1:]:
            assert "山川" in seg["grounded_text"]
            assert "山中" not in seg["grounded_text"]

        # Verify missing-segment retry recovers omitted segments cleanly
        mock_retry = _BatchBlindMockLLM(settings.llm_providers["sarashina_llm"], omit_first_in_first_batch=True)
        merger2 = LLMMergerService(settings, repo, llm_adapter_override=mock_retry)
        res2 = await merger2.run_project_merge(proj["id"], batch_size=12, max_concurrency=1)
        assert res2["merged_count"] == 14
        assert len(mock_retry.calls) == 3  # batch 1 (omits 1) + retry 1 + batch 2

    asyncio.run(_run())


def test_plausibility_first_minority_hybrid_and_stage1_refresh(tmp_path: Path):
    import asyncio

    class _PlausibilityMockLLM(OpenAICompatibleLLMAdapter):
        def __init__(self, config):
            super().__init__("sarashina_llm", config)
            self.calls: list[dict[str, Any]] = []

        async def chat_json(
            self,
            *,
            system_prompt: str,
            user_prompt: str,
            temperature: float = 0.2,
            max_tokens: int = 2048,
            use_json_mode: bool = True,
            reasoning_effort: str | None = None,
        ) -> LLMResponse:
            self.calls.append({"system": system_prompt, "user": user_prompt})
            payload = json.loads(user_prompt[user_prompt.find("{") :])
            results = []
            for t in payload["targets"]:
                sels = []
                for slot in t["diff_slots"]:
                    opts = slot["options"]
                    # Pick most plausible option regardless of vote count (minority 革ジャン + 5090 + メモリ)
                    chosen = None
                    for preferred in ("革ジャン", "5090でございますね", "メモリ"):
                        for alias, txt in opts.items():
                            if txt == preferred:
                                chosen = alias
                                break
                        if chosen:
                            break
                    if not chosen:
                        chosen = sorted(opts.keys())[0]
                    sels.append({"slot_id": slot["slot_id"], "selected_model": chosen, "reason": "plausibility"})
                results.append(
                    {
                        "segment_id": t["segment_id"],
                        "all_asr_models_plausible": False,
                        "plausibility_audit": "ok",
                        "slot_selections": sels,
                        "has_llm_inference": False,
                        "llm_inferences": [],
                    }
                )
            out = {"results": results}
            return LLMResponse(
                provider_id="sarashina_llm",
                model_name=self.config.model,
                content=json.dumps(out, ensure_ascii=False),
                thinking_trace="",
                parsed_json=out,
                raw_response={"mock": True},
                latency_ms=10,
                request_meta={"mock": True},
            )

    async def _run() -> None:
        settings = load_settings()
        repo = Repository(tmp_path / "plausibility.db")
        await repo.init()
        proj = await repo.create_project(
            project_id="proj_plaus_test",
            title="もっともらしさ統合テスト",
            sensitivity_profile="public_open",
            asr_mode="3-way",
            uttered_date="2026-12-05",
            source_media_path=str(tmp_path / "src.wav"),
            normalized_wav_path=str(tmp_path / "norm.wav"),
            compressed_audio_path=None,
            duration_sec=30.0,
            policy_decision={},
        )

        r21 = analyze_segment_risk(
            {
                "whisper": "カワジャン先生の5090でございますね",
                "haas": "革ジャン先生の号セ",
                "sarashina": "川ジャン先生の5090でございますけど。",
            }
        )
        # Seed #35 with STALE pre-fix Stage 1 state (GREEN with fixed 目盛り) to verify auto-refresh!
        await repo.replace_segments(
            proj["id"],
            [
                {
                    "id": "seg_21",
                    "seq_index": 21,
                    "start_sec": 70.0,
                    "end_sec": 74.0,
                    "whisper_text": "カワジャン先生の5090でございますね",
                    "haas_text": "革ジャン先生の号セ",
                    "sarashina_text": "川ジャン先生の5090でございますけど。",
                    "anomaly_type": "none",
                    "min_kana_sim": r21.min_kana_sim,
                    "max_kana_sim": r21.max_kana_sim,
                    "pre_merge_risk": r21.pre_merge_risk,
                    "post_merge_risk": r21.pre_merge_risk,
                    "non_whitelist_diffs": r21.non_whitelist_diffs,
                    "diff_slots": r21.diff_slots,
                    "grounded_text": r21.grounded_text,
                    "source_attribution": r21.source_attribution,
                    "speaker_name": "SPEAKER_00",
                    "verified_turns": [
                        {
                            "speaker_role": "speaker",
                            "speaker_name": "SPEAKER_00",
                            "text": r21.grounded_text,
                        }
                    ],
                },
                {
                    "id": "seg_35",
                    "seq_index": 35,
                    "start_sec": 120.0,
                    "end_sec": 124.0,
                    "whisper_text": "64ぐらい用意したいから そうするとね今だってねメモリも高いし",
                    "haas_text": "64ぐらい用意したいからそうするとね今だってね目盛りも高いし。",
                    "sarashina_text": "64ぐらい用意したいからそうするとね今だってねメモリも高いし",
                    "anomaly_type": "none",
                    "min_kana_sim": 1.0,
                    "max_kana_sim": 1.0,
                    "pre_merge_risk": "GREEN",
                    "post_merge_risk": "GREEN",
                    "non_whitelist_diffs": [],
                    "diff_slots": [
                        {
                            "type": "fixed",
                            "text": "64ぐらい用意したいからそうするとね今だってね目盛りも高いし",
                            "supported_by": ["haas", "whisper", "sarashina"],
                        }
                    ],
                    "grounded_text": "64ぐらい用意したいからそうするとね今だってね目盛りも高いし",
                    "source_attribution": [],
                },
            ],
        )

        mock_llm = _PlausibilityMockLLM(settings.llm_providers["sarashina_llm"])
        merger = LLMMergerService(settings, repo, llm_adapter_override=mock_llm)
        res = await merger.run_project_merge(proj["id"], batch_size=12, max_concurrency=1)

        # Both seg_21 and stale-upgraded seg_35 must be merged in 1 batch!
        assert res["merged_count"] == 2
        assert len(mock_llm.calls) == 1

        # Verify system prompt removes majority-vote rule & global_transcript masks #21
        sys_p = mock_llm.calls[0]["system"]
        assert "原則としてその一致表記を尊重" not in sys_p
        assert "もっともらしさ" in sys_p
        payload = json.loads(mock_llm.calls[0]["user"][mock_llm.calls[0]["user"].find("{") :])
        assert "カワジャン先生の5090でございますね" not in payload["global_transcript"]
        assert "今回の校閲対象: seg_21" in payload["global_transcript"]

        by_id = {s["id"]: s for s in res["segments"]}
        assert by_id["seg_21"]["grounded_text"] == "革ジャン先生の5090でございますね"
        # Unverified single-turn Pass 1 draft must also sync to the merged grounded_text while keeping speaker_name!
        assert by_id["seg_21"]["verified_turns"] == [
            {
                "speaker_role": "speaker",
                "speaker_name": "SPEAKER_00",
                "text": "革ジャン先生の5090でございますね",
            }
        ]
        assert by_id["seg_35"]["pre_merge_risk"] == "YELLOW"
        assert by_id["seg_35"]["grounded_text"] == "64ぐらい用意したいからそうするとね今だってねメモリも高いし"

    asyncio.run(_run())


def test_compact_dict_slot_selections_skips_zero_slot_and_retries_429(tmp_path: Path, monkeypatch):
    import asyncio
    import httpx
    from app.adapters.llm_adapters import OpenAICompatibleLLMAdapter

    # 1. Verify OpenAICompatibleLLMAdapter retries on HTTP 429 and succeeds on next attempt
    call_count = 0

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, headers=None, json=None):
            nonlocal call_count
            call_count += 1
            req = httpx.Request("POST", url)
            if call_count == 1:
                return httpx.Response(429, headers={"Retry-After": "0.01"}, json={"error": "rate_limit"}, request=req)
            return httpx.Response(
                200,
                json={
                    "model": "sarashina3.2-mini-thinking",
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "ok",
                                "content": '{"results":[{"segment_id":"seg_1","slot_selections":{"slot_0":"asr_a"},"has_llm_inference":false}]}',
                            }
                        }
                    ],
                },
                request=req,
            )

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)

    async def _run_retry() -> None:
        settings = load_settings()
        adapter = OpenAICompatibleLLMAdapter("sarashina_llm", settings.llm_providers["sarashina_llm"])
        resp = await adapter.chat_json(system_prompt="sys", user_prompt="usr")
        assert call_count == 2
        assert resp.request_meta["retry_count"] == 1
        assert resp.request_meta["last_retry_status"] == 429
        assert resp.parsed_json["results"][0]["slot_selections"] == {"slot_0": "asr_a"}

    asyncio.run(_run_retry())

    # 2. Verify zero-slot RED segments (e.g. Haas empty, Whisper==Sarashina) are skipped by LLM merge
    class _CompactDictMockLLM(OpenAICompatibleLLMAdapter):
        def __init__(self, config):
            super().__init__("sarashina_llm", config)
            self.seen_ids: list[str] = []

        async def chat_json(self, *, system_prompt: str, user_prompt: str, **kwargs) -> LLMResponse:
            payload = json.loads(user_prompt[user_prompt.find("{") :])
            results = []
            for t in payload["targets"]:
                self.seen_ids.append(t["segment_id"])
                sel_dict = {slot["slot_id"]: sorted(slot["options"].keys())[0] for slot in t["diff_slots"]}
                results.append(
                    {
                        "segment_id": t["segment_id"],
                        "slot_selections": sel_dict,
                        "has_llm_inference": False,
                    }
                )
            out = {"results": results}
            return LLMResponse(
                provider_id="sarashina_llm",
                model_name=self.config.model,
                content=json.dumps(out, ensure_ascii=False),
                parsed_json=out,
                raw_response={"mock": True},
                latency_ms=5,
                request_meta={"mock": True},
            )

    async def _run_skip() -> None:
        settings = load_settings()
        repo = Repository(tmp_path / "skip_zero.db")
        await repo.init()
        proj = await repo.create_project(
            project_id="proj_skip_zero",
            title="0スロット除外テスト",
            sensitivity_profile="public_open",
            asr_mode="3-way",
            uttered_date="2026-12-06",
            source_media_path=str(tmp_path / "src.wav"),
            normalized_wav_path=str(tmp_path / "norm.wav"),
            compressed_audio_path=None,
            duration_sec=10.0,
            policy_decision={},
        )
        r_zero = analyze_segment_risk({"whisper": "GPU", "haas": "", "sarashina": "GPU。"})
        r_slot = analyze_segment_risk({"whisper": "メモリ", "haas": "目盛り", "sarashina": "メモリ"})
        await repo.replace_segments(
            proj["id"],
            [
                {
                    "id": "seg_zero_slot",
                    "seq_index": 0,
                    "start_sec": 0.0,
                    "end_sec": 1.0,
                    "whisper_text": "GPU",
                    "haas_text": "",
                    "sarashina_text": "GPU。",
                    "anomaly_type": "none",
                    "min_kana_sim": r_zero.min_kana_sim,
                    "max_kana_sim": r_zero.max_kana_sim,
                    "pre_merge_risk": r_zero.pre_merge_risk,
                    "post_merge_risk": r_zero.pre_merge_risk,
                    "non_whitelist_diffs": r_zero.non_whitelist_diffs,
                    "diff_slots": r_zero.diff_slots,
                    "grounded_text": r_zero.grounded_text,
                    "source_attribution": r_zero.source_attribution,
                },
                {
                    "id": "seg_has_slot",
                    "seq_index": 1,
                    "start_sec": 1.5,
                    "end_sec": 3.0,
                    "whisper_text": "メモリ",
                    "haas_text": "目盛り",
                    "sarashina_text": "メモリ",
                    "anomaly_type": "none",
                    "min_kana_sim": r_slot.min_kana_sim,
                    "max_kana_sim": r_slot.max_kana_sim,
                    "pre_merge_risk": r_slot.pre_merge_risk,
                    "post_merge_risk": r_slot.pre_merge_risk,
                    "non_whitelist_diffs": r_slot.non_whitelist_diffs,
                    "diff_slots": r_slot.diff_slots,
                    "grounded_text": r_slot.grounded_text,
                    "source_attribution": r_slot.source_attribution,
                },
            ],
        )
        mock = _CompactDictMockLLM(settings.llm_providers["sarashina_llm"])
        merger = LLMMergerService(settings, repo, llm_adapter_override=mock)
        events: list[dict[str, Any]] = []
        res = await merger.run_project_merge(proj["id"], progress_callback=events.append)
        assert res["merged_count"] == 1
        assert mock.seen_ids == ["seg_has_slot"]
        phases = [e["phase"] for e in events]
        assert phases[0] == "preparing"
        assert "running" in phases
        assert phases[-1] == "done"
        assert events[-1]["percent"] == 100
        assert events[-1]["completed_batches"] == 1
        assert events[-1]["total_batches"] == 1

    asyncio.run(_run_skip())
