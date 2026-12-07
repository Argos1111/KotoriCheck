from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from app.services.media import (
    compute_rms_dbfs,
    get_wav_duration_sec,
    normalize_media,
    plan_boundary_chunks,
    slice_wav,
)


def _write_test_wav(path: Path, segments_spec: list[tuple[float, float]]) -> None:
    """Write a 16kHz mono 16-bit PCM WAV from (duration_sec, amplitude_0_to_1) tuples."""
    sr = 16000
    chunks = []
    for dur, amp in segments_spec:
        n = int(round(dur * sr))
        t = np.arange(n, dtype=np.float64) / sr
        sig = (amp * 30000.0 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.int16)
        chunks.append(sig)
    all_samples = np.concatenate(chunks)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(all_samples.tobytes())


def test_normalize_slice_and_rms_energy(tmp_path: Path):
    src_wav = tmp_path / "input.wav"
    # 2s silence, 2s loud tone, 2s silence
    _write_test_wav(src_wav, [(2.0, 0.0), (2.0, 0.5), (2.0, 0.0)])

    norm = normalize_media(src_wav, tmp_path / "out")
    assert norm.normalized_wav_path.exists()
    assert norm.compressed_audio_path.exists()
    assert abs(norm.duration_sec - 6.0) < 0.05

    silence_db = compute_rms_dbfs(norm.normalized_wav_path, 0.2, 1.8)
    tone_db = compute_rms_dbfs(norm.normalized_wav_path, 2.2, 3.8)
    assert silence_db <= -90.0
    assert tone_db > -15.0

    clipped = slice_wav(norm.normalized_wav_path, 1.5, 4.5, tmp_path / "clipped.wav")
    assert abs(get_wav_duration_sec(clipped) - 3.0) < 0.02


def test_plan_boundary_chunks_strict_sarashina_59s_limit():
    # Natural boundaries every 12 seconds across a 180-second recording
    boundaries = [float(t) for t in range(12, 180, 12)]
    plans = plan_boundary_chunks(
        boundary_times_sec=boundaries,
        duration_sec=180.0,
        max_core_sec=52.0,
        overlap_sec=3.0,
        hard_limit_sec=59.0,
    )
    assert len(plans) >= 4
    assert plans[0].core_start_sec == 0.0
    assert plans[-1].core_end_sec == 180.0
    for p in plans:
        assert p.padded_duration_sec <= 59.0 + 1e-6
    # Contiguous core coverage without gaps
    for prev, cur in zip(plans, plans[1:]):
        assert prev.core_end_sec == cur.core_start_sec
        assert cur.padded_start_sec <= cur.core_start_sec


def test_plan_boundary_chunks_strict_whisper_30s_limit():
    # Even with NO natural boundaries (e.g. a 75s uninterrupted segment), hard_limit must hold
    plans = plan_boundary_chunks(
        boundary_times_sec=[],
        duration_sec=75.0,
        max_core_sec=25.0,
        overlap_sec=2.0,
        hard_limit_sec=29.5,
    )
    assert len(plans) >= 3
    for p in plans:
        assert p.padded_duration_sec <= 29.5 + 1e-6
