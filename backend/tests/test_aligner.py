from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from app.adapters.base import SegmentTimestamp, WordTimestamp
from app.services.aligner import ChunkTranscript, align_three_way, stitch_overlapped_chunks


def _make_wav_with_speech_gap(path: Path) -> None:
    """Create 12s WAV: [0-3s] tone, [3-6s] loud tone (simulating Haas omission), [6-9s] tone, [9-12s] silence."""
    sr = 16000
    parts = []
    for dur, amp in [(3.0, 0.3), (3.0, 0.4), (3.0, 0.3), (3.0, 0.0)]:
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        parts.append((amp * 28000.0 * np.sin(2.0 * math.pi * 300.0 * t)).astype(np.int16))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.concatenate(parts).tobytes())


def test_stitch_overlapped_chunks_deduplicates_seam():
    chunks = [
        ChunkTranscript(0, 0.0, 50.0, 0.0, 53.0, "本日の委員会では予算案について審議します。なお詳細は後ほど説明します。"),
        ChunkTranscript(1, 50.0, 100.0, 47.0, 100.0, "なお詳細は後ほど説明します。続いて質疑応答に移ります。"),
    ]
    stitched = stitch_overlapped_chunks(chunks)
    assert stitched.count("なお詳細は後ほど説明します。") == 1
    assert "本日の委員会では" in stitched
    assert "続いて質疑応答に移ります。" in stitched


def test_aligner_separates_anchor_omission_from_single_phantom(tmp_path: Path):
    wav_path = tmp_path / "gap_test.wav"
    _make_wav_with_speech_gap(wav_path)

    # Haas missed the utterance between 3.0s and 6.0s completely!
    haas_segs = [
        SegmentTimestamp(
            id=0,
            start=0.0,
            end=3.0,
            text="本日の記者会見を始めます",
            words=[WordTimestamp(word="本日の記者会見を始めます", start=0.0, end=3.0)],
        ),
        SegmentTimestamp(
            id=1,
            start=6.0,
            end=9.0,
            text="以上が報告となります",
            words=[WordTimestamp(word="以上が報告となります", start=6.0, end=9.0)],
        ),
    ]

    # Both Whisper and Sarashina transcribed the missing middle utterance,
    # AND Whisper alone hallucinated "ご視聴ありがとうございました" during trailing silence (9-12s).
    whisper_chunks = [
        ChunkTranscript(
            0,
            0.0,
            12.0,
            0.0,
            12.0,
            "本日の記者会見を始めます。予算は前年比で2倍にはなっていません。以上が報告となります。ご視聴ありがとうございました。",
        )
    ]
    sarashina_chunks = [
        ChunkTranscript(
            0,
            0.0,
            12.0,
            0.0,
            12.0,
            "本日の記者会見を始めます。予算は前年比で2倍にはなっていません。以上が報告となります。",
        )
    ]

    aligned = align_three_way(
        haas_segments=haas_segs,
        whisper_chunks=whisper_chunks,
        sarashina_chunks=sarashina_chunks,
        master_wav_path=wav_path,
        duration_sec=12.0,
    )

    omissions = [s for s in aligned if s.anomaly_type == "anchor_omission_suspect"]
    phantoms = [s for s in aligned if s.anomaly_type == "phantom_suspect"]

    assert len(omissions) == 1
    assert "2倍にはなっていません" in omissions[0].whisper_text
    assert "2倍にはなっていません" in omissions[0].sarashina_text
    assert omissions[0].gap_sec is not None and omissions[0].gap_sec >= 2.9
    assert omissions[0].gap_rms_dbfs is not None and omissions[0].gap_rms_dbfs > -20.0

    assert len(phantoms) == 1
    assert "ご視聴ありがとうございました" in phantoms[0].whisper_text
    assert phantoms[0].sarashina_text == ""
    assert phantoms[0].gap_rms_dbfs is not None and phantoms[0].gap_rms_dbfs <= -90.0
