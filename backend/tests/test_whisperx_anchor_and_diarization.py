from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.adapters.base import ASRResult, BaseASRAdapter, SegmentTimestamp, WordTimestamp
from app.config import load_settings
from app.main import create_app


class _StaticAdapter(BaseASRAdapter):
    def __init__(self, provider_id: str, config, result: ASRResult | None = None, fail: bool = False):
        super().__init__(provider_id, config)
        self._result = result
        self._fail = fail

    async def transcribe(self, audio_path, *, language="ja", prompt=None, keywords=None, biasing_threshold=None):
        if self._fail or self._result is None:
            raise ConnectionError(f"{self.provider_id} offline")
        return self._result


def _make_wav(path: Path, dur: float = 8.0) -> None:
    sr = 16000
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    samples = (0.25 * 30000.0 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())


def test_whisperx_anchor_diarization_auto_turns_and_batch_rename(tmp_path: Path):
    settings = load_settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.sqlite_path = str(tmp_path / "data" / "wx.db")

    # Seg 0 has mid-segment speaker switch (SPEAKER_00 -> SPEAKER_01); Seg 1 is pure SPEAKER_00
    wx_res = ASRResult(
        provider_id="whisperx",
        model_name="whisperx-large-v3-turbo",
        text="5090が100万円超えたわ結構やばいっすね。ニュースの山川です。",
        segments=[
            SegmentTimestamp(
                id=0,
                start=0.0,
                end=3.9,
                text="5090が100万円超えたわ結構やばいっすね。",
                speaker="SPEAKER_00",
                words=[
                    WordTimestamp(word="5090が", start=0.0, end=0.8, speaker="SPEAKER_00"),
                    WordTimestamp(word="100万円超えたわ", start=0.8, end=2.0, speaker="SPEAKER_00"),
                    WordTimestamp(word="結構やばいっすね。", start=2.1, end=3.9, speaker="SPEAKER_01"),
                ],
            ),
            SegmentTimestamp(
                id=1,
                start=4.1,
                end=7.5,
                text="ニュースの山川です。",
                speaker="SPEAKER_00",
                words=[
                    WordTimestamp(word="ニュースの山川です。", start=4.1, end=7.5, speaker="SPEAKER_00"),
                ],
            ),
        ],
        duration_sec=8.0,
        raw_response={"diarization_enabled": True},
    )
    haas_res = ASRResult(
        provider_id="haas",
        model_name="Haas-ja-v1.0-dialogue",
        text="5090が100万円超えたわ。ニュースの山中です。",
        segments=[
            SegmentTimestamp(id=0, start=0.0, end=2.0, text="5090が100万円超えたわ。"),
            SegmentTimestamp(id=1, start=4.1, end=7.5, text="ニュースの山中です。"),
        ],
        raw_response={"text": "haas"},
    )
    sara_res = ASRResult(
        provider_id="sarashina_asr",
        model_name="sarashina3.2-asr",
        text="5090が100万円超えたわ。結構やばいっすね。ニュースの山川です。",
        raw_response={"text": "sarashina"},
    )

    app = create_app(
        settings=settings,
        adapters_override={
            "whisperx": _StaticAdapter("whisperx", settings.asr_providers["whisperx"], wx_res),
            "haas": _StaticAdapter("haas", settings.asr_providers["haas"], haas_res),
            "sarashina_asr": _StaticAdapter("sarashina_asr", settings.asr_providers["sarashina_asr"], sara_res),
        },
    )
    wav = tmp_path / "sample.wav"
    _make_wav(wav)

    with TestClient(app) as client:
        with wav.open("rb") as f:
            proj = client.post(
                "/api/projects",
                files={"file": ("sample.wav", f, "audio/wav")},
                data={"title": "WhisperXテスト", "sensitivity_profile": "public_open"},
            ).json()
        pid = proj["id"]

        r = client.post(f"/api/projects/{pid}/transcribe")
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["anchor_provider"] == "whisperx"
        assert data["anchor_slot"] == "whisper"
        assert data["asr_mode"] == "3-way"

        segs = data["segments"]
        assert len(segs) == 2

        # Seg 0 automatically expanded into 2 unverified speaker turns (SPEAKER_00 + SPEAKER_01)
        assert segs[0]["speaker_role"] == "multi_speaker"
        assert segs[0]["speaker_name"] == "SPEAKER_00 / SPEAKER_01"
        assert segs[0]["speaker_verified"] is False
        assert len(segs[0]["verified_turns"]) == 2
        assert segs[0]["verified_turns"][0]["speaker_name"] == "SPEAKER_00"
        assert segs[0]["verified_turns"][1]["speaker_name"] == "SPEAKER_01"

        # Seg 1: WhisperX & Sarashina both got 山川 while Haas got 山中 -> RED caught & majority is 山川
        assert segs[1]["speaker_name"] == "SPEAKER_00"
        assert segs[1]["pre_merge_risk"] == "RED"
        assert "山川" in segs[1]["grounded_text"]

        # Batch rename SPEAKER_00 -> 山川 and SPEAKER_01 -> 吉川 across all segments!
        r_ren0 = client.post(
            f"/api/projects/{pid}/speakers/rename",
            json={"old_name": "SPEAKER_00", "new_name": "山川"},
        )
        assert r_ren0.status_code == 200
        assert r_ren0.json()["updated_segment_count"] == 2

        r_ren1 = client.post(
            f"/api/projects/{pid}/speakers/rename",
            json={"old_name": "SPEAKER_01", "new_name": "吉川"},
        )
        assert r_ren1.status_code == 200
        assert r_ren1.json()["updated_segment_count"] == 1

        segs_after = client.get(f"/api/projects/{pid}/segments").json()["segments"]
        assert segs_after[0]["speaker_name"] == "山川 / 吉川"
        assert [t["speaker_name"] for t in segs_after[0]["verified_turns"]] == ["山川", "吉川"]
        assert segs_after[1]["speaker_name"] == "山川"


def test_whisperx_offline_automatically_falls_back_to_haas_anchor(tmp_path: Path):
    settings = load_settings()
    settings.app.data_dir = str(tmp_path / "data")
    settings.app.sqlite_path = str(tmp_path / "data" / "fb.db")

    haas_res = ASRResult(
        provider_id="haas",
        model_name="Haas-ja-v1.0-dialogue",
        text="テスト発話です。",
        segments=[SegmentTimestamp(id=0, start=0.0, end=3.0, text="テスト発話です。")],
        raw_response={"text": "haas"},
    )
    sara_res = ASRResult(
        provider_id="sarashina_asr",
        model_name="sarashina3.2-asr",
        text="テスト発話です。",
        raw_response={"text": "sarashina"},
    )

    app = create_app(
        settings=settings,
        adapters_override={
            "whisperx": _StaticAdapter("whisperx", settings.asr_providers["whisperx"], fail=True),
            "haas": _StaticAdapter("haas", settings.asr_providers["haas"], haas_res),
            "sarashina_asr": _StaticAdapter("sarashina_asr", settings.asr_providers["sarashina_asr"], sara_res),
        },
    )
    wav = tmp_path / "sample.wav"
    _make_wav(wav, dur=4.0)

    with TestClient(app) as client:
        with wav.open("rb") as f:
            proj = client.post(
                "/api/projects",
                files={"file": ("sample.wav", f, "audio/wav")},
                data={"title": "フォールバックテスト", "sensitivity_profile": "public_open"},
            ).json()
        r = client.post(f"/api/projects/{proj['id']}/transcribe")
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["anchor_provider"] == "haas"
        assert data["asr_mode"] == "2-way"
        assert len(data["fallback_notes"]) == 1


def test_haas_auto_chunks_over_limit_and_surfaces_provider_error_as_502(tmp_path: Path):
    import httpx

    class _RecordingHaasAdapter(BaseASRAdapter):
        def __init__(self, config, *, fail_with_read_error: bool = False):
            super().__init__("haas", config)
            self.calls: list[str] = []
            self.fail_with_read_error = fail_with_read_error

        async def transcribe(self, audio_path, *, language: str = "ja", **kwargs) -> ASRResult:
            self.calls.append(Path(audio_path).name)
            if self.fail_with_read_error:
                raise httpx.ReadError("")
            return ASRResult(
                provider_id="haas",
                model_name="Haas-ja-v1.0-dialogue",
                text="テスト発話です。",
                segments=[SegmentTimestamp(id=0, start=0.0, end=2.0, text="テスト発話です。")],
                raw_response={"text": "haas"},
            )

    # 1. Verify long audio exceeding haas.max_duration_sec triggers chunking for Haas
    settings = load_settings()
    settings.app.data_dir = str(tmp_path / "data1")
    settings.app.sqlite_path = str(tmp_path / "data1" / "chunk.db")
    # Shrink haas max_duration_sec so a 10s test WAV triggers multi-chunk path quickly
    settings.asr_providers["haas"].capabilities.max_duration_sec = 6

    wx_res = ASRResult(
        provider_id="whisperx",
        model_name="whisperx-large-v3-turbo",
        text="テスト発話です。テスト発話です。",
        segments=[
            SegmentTimestamp(id=0, start=0.0, end=4.5, text="テスト発話です。", speaker="SPEAKER_00"),
            SegmentTimestamp(id=1, start=5.0, end=9.5, text="テスト発話です。", speaker="SPEAKER_00"),
        ],
        raw_response={"text": "wx"},
    )
    sara_res = ASRResult(
        provider_id="sarashina_asr",
        model_name="sarashina3.2-asr",
        text="テスト発話です。テスト発話です。",
        raw_response={"text": "sarashina"},
    )
    rec_haas = _RecordingHaasAdapter(settings.asr_providers["haas"])
    app = create_app(
        settings=settings,
        adapters_override={
            "whisperx": _StaticAdapter("whisperx", settings.asr_providers["whisperx"], wx_res),
            "haas": rec_haas,
            "sarashina_asr": _StaticAdapter("sarashina_asr", settings.asr_providers["sarashina_asr"], sara_res),
        },
    )
    wav = tmp_path / "long10s.wav"
    _make_wav(wav, dur=10.0)
    with TestClient(app) as client:
        with wav.open("rb") as f:
            proj = client.post(
                "/api/projects",
                files={"file": ("long10s.wav", f, "audio/wav")},
                data={"title": "長尺チャンクテスト", "sensitivity_profile": "public_open"},
            ).json()
        r = client.post(f"/api/projects/{proj['id']}/transcribe")
        assert r.status_code == 200, r.text
        # Haas must have received chunked WAVs, not a single whole normalized_16k_mono.wav
        assert len(rec_haas.calls) >= 2
        assert all("haas_chunk_" in name for name in rec_haas.calls)

    # 2. Verify httpx.ReadError from Haas surfaces as HTTP 502 with provider name & cause (NOT bare HTTP 500)
    settings2 = load_settings()
    settings2.app.data_dir = str(tmp_path / "data2")
    settings2.app.sqlite_path = str(tmp_path / "data2" / "err.db")
    fail_haas = _RecordingHaasAdapter(settings2.asr_providers["haas"], fail_with_read_error=True)
    app2 = create_app(
        settings=settings2,
        adapters_override={
            "whisperx": _StaticAdapter("whisperx", settings2.asr_providers["whisperx"], wx_res),
            "haas": fail_haas,
            "sarashina_asr": _StaticAdapter("sarashina_asr", settings2.asr_providers["sarashina_asr"], sara_res),
        },
    )
    with TestClient(app2) as client2:
        with wav.open("rb") as f:
            proj2 = client2.post(
                "/api/projects",
                files={"file": ("long10s.wav", f, "audio/wav")},
                data={"title": "エラー通知テスト", "sensitivity_profile": "public_open"},
            ).json()
        r_err = client2.post(f"/api/projects/{proj2['id']}/transcribe")
        assert r_err.status_code == 502
        detail = r_err.json()["detail"]
        assert "ローカル Haas-ja" in detail
        assert "ReadError" in detail
