from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.adapters.base import ASRResult, BaseASRAdapter, SegmentTimestamp, WordTimestamp
from app.config import load_settings
from app.main import create_app


class MockASRAdapter(BaseASRAdapter):
    def __init__(self, provider_id: str, config, result: ASRResult):
        super().__init__(provider_id, config)
        self._result = result
        self.calls: list[dict] = []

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
                "audio_path": str(audio_path),
                "prompt": prompt,
                "keywords": keywords,
                "biasing_threshold": biasing_threshold,
            }
        )
        return self._result


def _create_dummy_wav(path: Path, duration_sec: float = 10.0) -> None:
    sr = 16000
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / sr
    samples = (0.2 * 30000.0 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_e2e_pass1_and_strict_verification_guards(tmp_path: Path):
    settings = load_settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.sqlite_path = str(tmp_path / "data" / "test.db")

    haas_res = ASRResult(
        provider_id="haas",
        model_name="haas-ja-v1.0",
        text="予算案について説明します。予算は前年比で2倍にはなっていません。",
        segments=[
            SegmentTimestamp(
                id=0,
                start=0.0,
                end=4.5,
                text="予算案について説明します。",
                words=[WordTimestamp(word="予算案について説明します", start=0.0, end=4.5)],
            ),
            SegmentTimestamp(
                id=1,
                start=4.8,
                end=9.5,
                text="予算は前年比で2倍にはなっていません。",
                words=[WordTimestamp(word="予算は前年比で2倍にはなっていません", start=4.8, end=9.5)],
            ),
        ],
        words=[
            WordTimestamp(word="予算案について説明します", start=0.0, end=4.5),
            WordTimestamp(word="予算は前年比で2倍にはなっていません", start=4.8, end=9.5),
        ],
        duration_sec=10.0,
        raw_response={"text": "mock_haas"},
        latency_ms=42,
    )
    whisper_res = ASRResult(
        provider_id="whisperx",
        model_name="whisperx-large-v3-turbo",
        text="えー、予算案について説明します。予算は前年比で2倍になっています。",
        segments=[
            SegmentTimestamp(
                id=0,
                start=0.0,
                end=4.5,
                text="えー、予算案について説明します。",
                words=[WordTimestamp(word="予算案について説明します", start=0.0, end=4.5)],
            ),
            SegmentTimestamp(
                id=1,
                start=4.8,
                end=9.5,
                text="予算は前年比で2倍になっています。",
                words=[WordTimestamp(word="予算は前年比で2倍になっています", start=4.8, end=9.5)],
            ),
        ],
        duration_sec=10.0,
        raw_response={"text": "mock_whisper"},
        latency_ms=120,
    )
    sarashina_res = ASRResult(
        provider_id="sarashina_asr",
        model_name="sarashina3.2-asr",
        text="予算案について説明します。予算は前年比で2倍にはなっていません。",
        model_fingerprint="sarashina3.2-20261101-fp",
        raw_response={"text": "mock_sarashina"},
        latency_ms=95,
    )

    haas_mock = MockASRAdapter("haas", settings.asr_providers["haas"], haas_res)
    whisper_mock = MockASRAdapter("whisperx", settings.asr_providers["whisperx"], whisper_res)
    sarashina_mock = MockASRAdapter("sarashina_asr", settings.asr_providers["sarashina_asr"], sarashina_res)

    app = create_app(
        settings=settings,
        adapters_override={
            "haas": haas_mock,
            "whisperx": whisper_mock,
            "sarashina_asr": sarashina_mock,
        },
    )

    wav_file = tmp_path / "sample.wav"
    _create_dummy_wav(wav_file, duration_sec=10.0)

    with TestClient(app) as client:
        # 1. Upload media & create project
        with wav_file.open("rb") as f:
            r_create = client.post(
                "/api/projects",
                files={"file": ("sample.wav", f, "audio/wav")},
                data={
                    "title": "テスト記者会見",
                    "sensitivity_profile": "public_open",
                    "uttered_date": "2026-12-01",
                },
            )
        assert r_create.status_code == 200, r_create.text
        proj_id = r_create.json()["id"]

        # 2. Run Pass 1
        r_p1 = client.post(f"/api/projects/{proj_id}/transcribe", json={"whisper_mode": "chunked_30s"})
        assert r_p1.status_code == 200, r_p1.text
        p1_data = r_p1.json()

        # Verify Pass 1 independence: zero keywords or prompts injected!
        assert all(c["keywords"] is None and c["prompt"] is None for c in haas_mock.calls)
        assert all(c["keywords"] is None and c["prompt"] is None for c in whisper_mock.calls)
        assert all(c["keywords"] is None and c["prompt"] is None for c in sarashina_mock.calls)

        # Verify raw_api_runs stored X-ASR-Model-Fingerprint
        raw_runs = client.get(f"/api/projects/{proj_id}/raw-runs").json()
        sara_runs = [r for r in raw_runs if r["provider_id"] == "sarashina_asr"]
        assert len(sara_runs) == 1
        assert sara_runs[0]["model_fingerprint"] == "sarashina3.2-20261101-fp"

        # Seg 0 has only filler diff -> GREEN; Seg 1 has polarity flip -> RED
        segs = p1_data["segments"]
        assert len(segs) == 2
        assert segs[0]["pre_merge_risk"] == "GREEN"
        assert segs[1]["pre_merge_risk"] == "RED"
        red_seg = segs[1]

        # 3. Attempt verify on RED segment WITHOUT speaker -> 400
        r_fail_spk = client.patch(
            f"/api/segments/{red_seg['id']}/verify",
            json={
                "human_status": "verified",
                "final_verified_text": "予算は前年比で2倍にはなっていません。",
                "speaker_verified": False,
            },
        )
        assert r_fail_spk.status_code == 400

        # 4. Attempt verify on RED segment WITH speaker but WITHOUT playback evidence -> 400
        r_fail_pb = client.patch(
            f"/api/segments/{red_seg['id']}/verify",
            json={
                "human_status": "verified",
                "final_verified_text": "予算は前年比で2倍にはなっていません。",
                "speaker_role": "subject",
                "speaker_name": "テスト発表者",
                "speaker_verified": True,
            },
        )
        assert r_fail_pb.status_code == 400
        assert "再生証跡" in r_fail_pb.json()["detail"]

        # 5. Record partial playback (only 50% covered) -> still 400
        r_pb1 = client.post(
            f"/api/segments/{red_seg['id']}/playback",
            json={"played_start_sec": 4.8, "played_end_sec": 7.0},
        )
        assert r_pb1.status_code == 200
        assert r_pb1.json()["coverage"] < 0.95

        r_fail_partial = client.patch(
            f"/api/segments/{red_seg['id']}/verify",
            json={
                "human_status": "verified",
                "final_verified_text": "予算は前年比で2倍にはなっていません。",
                "speaker_role": "subject",
                "speaker_name": "テスト発表者",
                "speaker_verified": True,
            },
        )
        assert r_fail_partial.status_code == 400

        # 6. Complete playback coverage >= 95% -> verify succeeds!
        r_pb2 = client.post(
            f"/api/segments/{red_seg['id']}/playback",
            json={"played_start_sec": 6.9, "played_end_sec": 9.5},
        )
        assert r_pb2.status_code == 200
        assert r_pb2.json()["coverage"] >= 0.99

        r_ok = client.patch(
            f"/api/segments/{red_seg['id']}/verify",
            json={
                "human_status": "verified",
                "final_verified_text": "予算は前年比で2倍にはなっていません。",
                "speaker_role": "subject",
                "speaker_name": "テスト発表者",
                "speaker_verified": True,
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["human_status"] == "verified"
        assert r_ok.json()["speaker_verified"] is True

        # 7. Insert a linked claim and verify that editing the verified text marks the claim stale!
        import sqlite3
        import json as _json

        conn = sqlite3.connect(settings.app.sqlite_path)
        conn.execute(
            """
            INSERT INTO claims (
                id, project_id, stage, segment_ids_json, start_sec, end_sec,
                speaker_name, uttered_date, claim_text, claim_type,
                all_segments_verified, is_stale, created_at
            ) VALUES (?, ?, 'final', ?, 4.8, 9.5, 'テスト発表者', '2026-12-01',
                      '予算は前年比で2倍になっていない', 'fact', 1, 0, '2026-12-01T00:00:00Z')
            """,
            ("claim_test_1", proj_id, _json.dumps([red_seg["id"]])),
        )
        conn.commit()
        conn.close()

        r_edit = client.patch(
            f"/api/segments/{red_seg['id']}/verify",
            json={
                "human_status": "verified",
                "final_verified_text": "予算は前年比で2倍にはなっていません（訂正）。",
                "speaker_role": "subject",
                "speaker_name": "テスト発表者",
                "speaker_verified": True,
            },
        )
        assert r_edit.status_code == 200

        conn = sqlite3.connect(settings.app.sqlite_path)
        row = conn.execute(
            "SELECT is_stale, all_segments_verified FROM claims WHERE id = 'claim_test_1'"
        ).fetchone()
        conn.close()
        assert row == (1, 0), f"Expected claim to be marked stale, got {row}"

        # 8. Multi-speaker verified_turns on Seg 0 (e.g. two speakers within one ASR segment)
        seg0 = segs[0]
        # Missing speaker_name on turn #2 must be rejected with 400
        r_multi_fail = client.patch(
            f"/api/segments/{seg0['id']}/verify",
            json={
                "human_status": "verified",
                "speaker_verified": True,
                "verified_turns": [
                    {"speaker_role": "speaker", "speaker_name": "山川", "text": "5090が100万円超えたわ。"},
                    {"speaker_role": "speaker", "speaker_name": "", "text": "結構やばいっすね。何も救いがない。"},
                ],
            },
        )
        assert r_multi_fail.status_code == 400

        r_multi_ok = client.patch(
            f"/api/segments/{seg0['id']}/verify",
            json={
                "human_status": "verified",
                "speaker_verified": True,
                "verified_turns": [
                    {"speaker_role": "speaker", "speaker_name": "山川", "text": "5090が100万円超えたわ。"},
                    {"speaker_role": "speaker", "speaker_name": "吉川", "text": "結構やばいっすね。何も救いがない。"},
                ],
            },
        )
        assert r_multi_ok.status_code == 200, r_multi_ok.text
        m_seg = r_multi_ok.json()
        assert m_seg["speaker_role"] == "multi_speaker"
        assert m_seg["speaker_name"] == "山川 / 吉川"
        assert len(m_seg["verified_turns"]) == 2

        # Export transcript separates each speaker turn clearly in Markdown
        exp = client.get(f"/api/projects/{proj_id}/export-transcript?verified_only=true").json()
        assert "**山川**: 「5090が100万円超えたわ。」" in exp["markdown"]
        assert "**吉川**: 「結構やばいっすね。何も救いがない。」" in exp["markdown"]


def test_compare_haas_ref_metrics():
    from eval.compare_haas_ref import compare_haas_outputs

    ref = {
        "text": "予算は前年比で2倍にはなっていません",
        "segments": [{"id": 0, "start": 0.0, "end": 3.2, "text": "予算は前年比で2倍にはなっていません"}],
        "words": [
            {"word": "予算は", "start": 0.0, "end": 0.8},
            {"word": "前年比で", "start": 0.8, "end": 1.6},
            {"word": "2倍には", "start": 1.6, "end": 2.3},
            {"word": "なっていません", "start": 2.3, "end": 3.2},
        ],
    }
    bc250 = {
        "text": "予算は前年比で2倍にはなっていません",
        "segments": [{"id": 0, "start": 0.02, "end": 3.23, "text": "予算は前年比で2倍にはなっていません"}],
        "words": [
            {"word": "予算は", "start": 0.02, "end": 0.81},
            {"word": "前年比で", "start": 0.81, "end": 1.62},
            {"word": "2倍には", "start": 1.62, "end": 2.32},
            {"word": "なっていません", "start": 2.32, "end": 3.23},
        ],
    }
    rep = compare_haas_outputs(ref, bc250)
    assert rep["text_cer"] == 0.0
    assert rep["kana_cer"] == 0.0
    assert rep["matched_word_start_drift"]["max_ms"] <= 25.0

