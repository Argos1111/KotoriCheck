from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from app.adapters.base import ASRResult, BaseASRAdapter, SegmentTimestamp, WordTimestamp
from app.adapters.llm_adapters import (
    LLMResponse,
    OpenAICompatibleLLMAdapter,
    extract_json_object,
    extract_thinking_and_content,
)
from app.config import load_settings
from app.main import create_app
from app.services.pass2_runner import evaluate_pass2_three_conditions


class MockLLMAdapter(OpenAICompatibleLLMAdapter):
    def __init__(self, config, responder):
        super().__init__("local_llmjp", config)
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

    async def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        use_json_mode: bool = True,
    ) -> LLMResponse:
        self.calls.append({"system": system_prompt, "user": user_prompt})
        payload = self._responder(system_prompt, user_prompt)
        return LLMResponse(
            provider_id="local_llmjp",
            model_name=self.config.model,
            content=json.dumps(payload, ensure_ascii=False),
            thinking_trace="mock thinking trace",
            parsed_json=payload,
            raw_response={"mock": True},
            latency_ms=15,
            request_meta={"mock": True},
        )


class MockHintAwareASRAdapter(BaseASRAdapter):
    """Returns different texts depending on keywords/prompt to test Pass 2 3-condition evaluation."""

    def __init__(self, provider_id: str, config, base_result: ASRResult, *, fooled_by_distractor: bool = False):
        super().__init__(provider_id, config)
        self._base = base_result
        self._fooled = fooled_by_distractor
        self.calls: list[dict[str, Any]] = []

    async def transcribe(
        self,
        audio_path,
        *,
        language: str = "ja",
        prompt: str | None = None,
        keywords: list[str] | None = None,
        biasing_threshold: float | None = None,
    ) -> ASRResult:
        self.calls.append(
            {
                "keywords": keywords,
                "prompt": prompt,
                "biasing_threshold": biasing_threshold,
            }
        )
        # Pass 2 hinted vs distractor behavior
        if keywords or prompt:
            joined = " ".join(keywords or []) + " " + (prompt or "")
            if "計" in joined:
                txt = "なんなら中古の計とかより全然高い" if self._fooled else self._base.text
            elif "軽" in joined:
                txt = "なんなら中古の軽とかより全然高い"
            else:
                txt = self._base.text
            return self._base.model_copy(update={"text": txt})
        return self._base


def _make_wav(path: Path, duration_sec: float = 12.0) -> None:
    sr = 16000
    t = np.arange(int(sr * duration_sec), dtype=np.float64) / sr
    samples = (0.25 * 30000.0 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_thinking_and_json_extraction():
    think, clean = extract_thinking_and_content(
        {"content": '<think>文脈を確認します</think>\n```json\n{"ok": true}\n```'}
    )
    assert think == "文脈を確認します"
    assert extract_json_object(clean) == {"ok": True}

    think2, clean2 = extract_thinking_and_content(
        {"reasoning_content": "step by step", "content": '{"slot_selections": []}'}
    )
    assert think2 == "step by step"
    assert extract_json_object(clean2) == {"slot_selections": []}


def test_pass2_three_condition_evaluator_prevents_self_fulfillment():
    # 1. Unassisted match (baseline already found VRAM)
    assert (
        evaluate_pass2_three_conditions(
            target_candidates=["VRAM"],
            distractor_term="DRAM",
            baseline_results={"sarashina_asr": "VRAMの方が多いやんけ"},
            hinted_results={"sarashina_asr": "VRAMの方が多いやんけ"},
            distractor_results={"sarashina_asr": "VRAMの方が多いやんけ"},
        )
        == "unassisted_match"
    )

    # 2. Selective match (baseline missed, hinted matched, distractor did NOT fool it)
    assert (
        evaluate_pass2_three_conditions(
            target_candidates=["中古の軽", "軽"],
            distractor_term="計",
            baseline_results={"sarashina_asr": "中古の経緯とかより高い"},
            hinted_results={"sarashina_asr": "中古の軽とかより高い"},
            distractor_results={"sarashina_asr": "中古の経緯とかより高い"},
        )
        == "hint_selective_match"
    )

    # 3. Hint biased (distractor fooled ASR into outputting the distractor word!)
    assert (
        evaluate_pass2_three_conditions(
            target_candidates=["中古の軽", "軽"],
            distractor_term="計",
            baseline_results={"sarashina_asr": "中古の経緯とかより高い"},
            hinted_results={"sarashina_asr": "中古の軽とかより高い"},
            distractor_results={"sarashina_asr": "中古の計とかより高い"},
        )
        == "hint_biased"
    )

    # 4. No match
    assert (
        evaluate_pass2_three_conditions(
            target_candidates=["VRAM"],
            distractor_term="BRAM",
            baseline_results={"sarashina_asr": "DRAMの方が多い"},
            hinted_results={"sarashina_asr": "DRAMの方が多い"},
            distractor_results={"sarashina_asr": "DRAMの方が多い"},
        )
        == "no_match"
    )


def test_phase2_e2e_merge_pass2_and_two_stage_claims(tmp_path: Path):
    settings = load_settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.sqlite_path = str(tmp_path / "data" / "phase2.db")

    haas_res = ASRResult(
        provider_id="haas",
        model_name="Haas-ja-v1.0-dialogue",
        text="100万円を超えた製品が出たようですよ。なんなら中古の経とかより全然高い。",
        segments=[
            SegmentTimestamp(
                id=0,
                start=0.0,
                end=5.0,
                text="100万円を超えた製品が出たようですよ。",
                words=[WordTimestamp(word="100万円を超えた製品が出たようですよ", start=0.0, end=5.0)],
            ),
            SegmentTimestamp(
                id=1,
                start=5.5,
                end=10.5,
                text="なんなら中古の経とかより全然高い。",
                words=[WordTimestamp(word="なんなら中古の経とかより全然高い", start=5.5, end=10.5)],
            ),
        ],
        duration_sec=12.0,
        raw_response={"text": "haas"},
    )
    whisper_res = ASRResult(
        provider_id="whisperx",
        model_name="whisperx-large-v3-turbo",
        text="100万円を超えた製品が出たようですよ。なんなら中古のKとかより全然高い。",
        segments=[
            SegmentTimestamp(
                id=0,
                start=0.0,
                end=5.0,
                text="100万円を超えた製品が出たようですよ。",
                words=[WordTimestamp(word="100万円を超えた製品が出たようですよ", start=0.0, end=5.0)],
            ),
            SegmentTimestamp(
                id=1,
                start=5.5,
                end=10.5,
                text="なんなら中古のKとかより全然高い。",
                words=[WordTimestamp(word="なんなら中古のKとかより全然高い", start=5.5, end=10.5)],
            ),
        ],
        duration_sec=12.0,
        raw_response={"text": "whisper"},
    )
    sara_res = ASRResult(
        provider_id="sarashina_asr",
        model_name="sarashina3.2-asr",
        text="100万円を超えた製品が出たようですよ。なんなら中古の経緯とかより全然高い。",
        model_fingerprint="fp-test",
        raw_response={"text": "sarashina"},
    )

    def mock_llm_responder(system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if "slot_selections" in system_prompt:
            return {
                "slot_selections": [
                    {"slot_id": "slot_0", "selected_model": "sarashina"}
                ],
                "has_llm_inference": True,
                "llm_inferences": [
                    {
                        "slot_id": "slot_0",
                        "asr_variants": ["経", "K", "経緯"],
                        "candidates": [
                            {
                                "text": "軽",
                                "phrase": "中古の軽",
                                "confidence_rank": 1,
                                "phonetic_note": "音韻『ケイ』",
                                "context_reason": "車価格の文脈から軽自動車（中古の軽）と推定",
                            },
                            {
                                "text": "系",
                                "phrase": "中古の系",
                                "confidence_rank": 2,
                                "phonetic_note": "音韻『ケイ』",
                                "context_reason": "別候補",
                            },
                        ],
                        "phonetic_distractor": "計",
                        "warning": "複数ASRとも不安定なためAI推定候補を表示します（要音声確認）",
                    }
                ],
            }
        if "draft claims" in user_prompt or "claim_type" in system_prompt:
            # Extract first segment ID (the GREEN one!) to verify GREEN claim segments become must_listen!
            import re

            ids = re.findall(r"seg_[a-f0-9]+", user_prompt)
            return {
                "claims": [
                    {
                        "segment_ids": [ids[0]],
                        "claim_text": "100万円を超えたGPU製品が出ている",
                        "anonymized_query_text": "RTX 5090 単体価格 100万円超 製品",
                        "claim_type": "fact",
                    }
                ]
            }
        return {
            "claim_text": "100万円を超えた製品が出ている",
            "anonymized_query_text": "GPU単体 100万円超 製品",
        }

    haas_adapter = MockHintAwareASRAdapter("haas", settings.asr_providers["haas"], haas_res)
    whisper_adapter = MockHintAwareASRAdapter("whisperx", settings.asr_providers["whisperx"], whisper_res)
    sara_adapter = MockHintAwareASRAdapter("sarashina_asr", settings.asr_providers["sarashina_asr"], sara_res, fooled_by_distractor=False)
    llm_mock = MockLLMAdapter(settings.llm_providers["local_llmjp"], mock_llm_responder)

    app = create_app(
        settings=settings,
        adapters_override={
            "haas": haas_adapter,
            "whisperx": whisper_adapter,
            "sarashina_asr": sara_adapter,
        },
        llm_adapter_override=llm_mock,
    )

    wav = tmp_path / "sample.wav"
    _make_wav(wav, duration_sec=12.0)

    with TestClient(app) as client:
        with wav.open("rb") as f:
            proj = client.post(
                "/api/projects",
                files={"file": ("sample.wav", f, "audio/wav")},
                data={"title": "Phase2テスト", "sensitivity_profile": "public_open", "uttered_date": "2026-12-05"},
            ).json()
        pid = proj["id"]

        # 1. Pass 1
        r_p1 = client.post(f"/api/projects/{pid}/transcribe", json={"whisper_mode": "chunked_30s"})
        assert r_p1.status_code == 200
        segs_p1 = r_p1.json()["segments"]
        assert segs_p1[0]["pre_merge_risk"] == "GREEN"
        assert segs_p1[1]["pre_merge_risk"] == "YELLOW"

        # 2. Stage 2 Merge + Draft Claims
        r_idle = client.get(f"/api/projects/{pid}/merge/progress")
        assert r_idle.status_code == 200
        assert r_idle.json()["phase"] == "idle"

        r_merge = client.post(f"/api/projects/{pid}/merge", json={"extract_draft_claims": True})
        assert r_merge.status_code == 200, r_merge.text
        m_data = r_merge.json()
        assert m_data["inferred_count"] == 1
        assert len(m_data["draft_claims"]) == 1

        r_done = client.get(f"/api/projects/{pid}/merge/progress")
        assert r_done.status_code == 200
        assert r_done.json()["phase"] == "done"
        assert r_done.json()["percent"] == 100

        # Reload enriched segments
        segs_enriched = client.get(f"/api/projects/{pid}/segments").json()["segments"]
        seg0, seg1 = segs_enriched[0], segs_enriched[1]

        # seg1 was YELLOW in Stage 1, but promoted to RED because has_llm_inference=True!
        assert seg1["has_llm_inference"] is True
        assert seg1["post_merge_risk"] == "RED"
        # grounded_text MUST NOT contain the inferred word '軽' (zero hallucination in Lane 1!)
        assert "軽" not in seg1["grounded_text"]
        assert "経緯" in seg1["grounded_text"]

        # seg0 is GREEN, yet linked to a draft claim -> MUST BE must_listen=True!
        assert seg0["post_merge_risk"] == "GREEN"
        assert seg0["must_listen"] is True
        assert len(seg0["linked_claim_ids"]) == 1

        # 3. Pass 2 3-condition recheck on seg1 (selective match!)
        r_p2 = client.post(f"/api/segments/{seg1['id']}/recheck", json={"padding_sec": 2.0})
        assert r_p2.status_code == 200, r_p2.text
        p2_run = r_p2.json()
        assert p2_run["eval_status"] == "hint_selective_match"
        assert p2_run["distractor_term"] == "計"

        # 4. Finalizing draft claim BEFORE verifying GREEN seg0 MUST fail (400)
        claim_id = seg0["linked_claim_ids"][0]
        r_fin_fail = client.post(f"/api/claims/{claim_id}/finalize")
        assert r_fin_fail.status_code == 400

        # 5. Verifying GREEN seg0 WITHOUT playback evidence MUST fail (400) because it backs a claim!
        r_ver_fail = client.patch(
            f"/api/segments/{seg0['id']}/verify",
            json={
                "human_status": "verified",
                "final_verified_text": seg0["grounded_text"],
                "speaker_role": "subject",
                "speaker_name": "山川",
                "speaker_verified": True,
            },
        )
        assert r_ver_fail.status_code == 400

        # 6. Record playback >=95% -> verify succeeds -> finalize claim succeeds!
        r_pb = client.post(
            f"/api/segments/{seg0['id']}/playback",
            json={"played_start_sec": 0.0, "played_end_sec": 5.0},
        )
        assert r_pb.status_code == 200
        assert r_pb.json()["first_play_completed"] is True

        r_ver_ok = client.patch(
            f"/api/segments/{seg0['id']}/verify",
            json={
                "human_status": "verified",
                "final_verified_text": "100万円を超えた製品が出たようですよ。",
                "speaker_role": "subject",
                "speaker_name": "山川",
                "speaker_verified": True,
            },
        )
        assert r_ver_ok.status_code == 200

        r_fin_ok = client.post(f"/api/claims/{claim_id}/finalize")
        assert r_fin_ok.status_code == 200, r_fin_ok.text
        final_claim = r_fin_ok.json()
        assert final_claim["stage"] == "final"
        assert final_claim["all_segments_verified"] is True
        assert final_claim["speaker_name"] == "山川"
        assert final_claim["anonymized_query_text"] == "GPU単体 100万円超 製品"
