from __future__ import annotations

import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class NormalizedMedia:
    normalized_wav_path: Path
    compressed_audio_path: Path
    duration_sec: float


@dataclass(frozen=True)
class AudioChunkPlan:
    chunk_index: int
    core_start_sec: float
    core_end_sec: float
    padded_start_sec: float
    padded_end_sec: float

    @property
    def padded_duration_sec(self) -> float:
        return max(0.0, self.padded_end_sec - self.padded_start_sec)


def get_wav_duration_sec(wav_path: str | Path) -> float:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate > 0 else 0.0


def normalize_media(
    input_path: str | Path,
    out_dir: str | Path,
    ffmpeg_bin: str = "ffmpeg",
    mp3_bitrate: str = "64k",
) -> NormalizedMedia:
    """Convert any audio/video to 16kHz/mono/16bit PCM WAV and compressed MP3."""
    src = Path(input_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Input media not found: {src}")

    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    wav_path = out_path / "normalized_16k_mono.wav"
    mp3_path = out_path / "compressed_mono.mp3"

    # 1. Master 16kHz / Mono / 16bit signed PCM WAV (Sarashina & Haas compliant)
    cmd_wav = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    res_wav = subprocess.run(cmd_wav, capture_output=True, text=True, check=False)
    if res_wav.returncode != 0:
        raise RuntimeError(f"ffmpeg WAV conversion failed: {res_wav.stderr.strip()}")

    # 2. Compressed MP3 for lightweight browser playback & waveform streaming
    cmd_mp3 = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(wav_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        mp3_bitrate,
        str(mp3_path),
    ]
    res_mp3 = subprocess.run(cmd_mp3, capture_output=True, text=True, check=False)
    if res_mp3.returncode != 0:
        raise RuntimeError(f"ffmpeg MP3 conversion failed: {res_mp3.stderr.strip()}")

    duration_sec = get_wav_duration_sec(wav_path)
    return NormalizedMedia(
        normalized_wav_path=wav_path,
        compressed_audio_path=mp3_path,
        duration_sec=duration_sec,
    )


def slice_wav(
    wav_path: str | Path,
    start_sec: float,
    end_sec: float,
    out_path: str | Path,
) -> Path:
    """Slice a PCM WAV file accurately by sample index without spawning ffmpeg."""
    src = Path(wav_path)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(src), "rb") as wf:
        params = wf.getparams()
        rate = wf.getframerate()
        total_frames = wf.getnframes()

        start_frame = max(0, min(total_frames, int(round(start_sec * rate))))
        end_frame = max(start_frame, min(total_frames, int(round(end_sec * rate))))
        wf.setpos(start_frame)
        raw_bytes = wf.readframes(end_frame - start_frame)

    with wave.open(str(dst), "wb") as out_wf:
        out_wf.setparams(params)
        out_wf.writeframes(raw_bytes)

    return dst


def compute_rms_dbfs(wav_path: str | Path, start_sec: float, end_sec: float) -> float:
    """Compute RMS energy in dBFS for [start_sec, end_sec] of a 16-bit mono PCM WAV."""
    if end_sec <= start_sec:
        return -96.0

    with wave.open(str(wav_path), "rb") as wf:
        rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        total_frames = wf.getnframes()
        if sampwidth != 2:
            raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sampwidth}")

        start_frame = max(0, min(total_frames, int(round(start_sec * rate))))
        end_frame = max(start_frame, min(total_frames, int(round(end_sec * rate))))
        if end_frame <= start_frame:
            return -96.0

        wf.setpos(start_frame)
        raw = wf.readframes(end_frame - start_frame)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return -96.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms <= 1e-9:
        return -96.0
    dbfs = 20.0 * math.log10(rms / 32768.0)
    return round(max(-96.0, dbfs), 2)


def plan_boundary_chunks(
    boundary_times_sec: list[float],
    duration_sec: float,
    max_core_sec: float = 52.0,
    overlap_sec: float = 3.0,
    hard_limit_sec: float = 59.0,
) -> list[AudioChunkPlan]:
    """
    Build audio chunk plans aligned to natural sentence boundaries (from Haas segments)
    while strictly guaranteeing padded_duration <= hard_limit_sec.

    Examples:
      - Sarashina3.2 ASR: max_core_sec=52.0, overlap_sec=3.0, hard_limit_sec=59.0
      - Short chunked ASR: max_core_sec=25.0, overlap_sec=2.0, hard_limit_sec=29.5
    """
    if duration_sec <= 0.0:
        return []

    effective_max_core = min(max_core_sec, max(1.0, hard_limit_sec - 2.0 * overlap_sec))

    # Entire audio fits comfortably in a single chunk
    if duration_sec <= hard_limit_sec:
        return [
            AudioChunkPlan(
                chunk_index=0,
                core_start_sec=0.0,
                core_end_sec=duration_sec,
                padded_start_sec=0.0,
                padded_end_sec=duration_sec,
            )
        ]

    # Sanitize sorted boundary candidates strictly inside (0, duration_sec)
    boundaries = sorted({b for b in boundary_times_sec if 0.0 < b < duration_sec})
    boundaries.append(duration_sec)

    plans: list[AudioChunkPlan] = []
    cursor = 0.0
    idx = 0

    while cursor < duration_sec - 1e-3:
        target_max = min(duration_sec, cursor + effective_max_core)
        # Prefer the latest natural boundary <= target_max
        candidates = [b for b in boundaries if cursor + 0.5 < b <= target_max]
        if candidates:
            core_end = candidates[-1]
        else:
            # No natural boundary within window; split cleanly at effective_max_core
            core_end = target_max

        pad_start = max(0.0, cursor - overlap_sec)
        pad_end = min(duration_sec, core_end + overlap_sec)

        # Final safety clamp against hard_limit_sec
        if pad_end - pad_start > hard_limit_sec:
            excess = (pad_end - pad_start) - hard_limit_sec
            pad_end = max(core_end, pad_end - excess)
            if pad_end - pad_start > hard_limit_sec:
                pad_start = pad_end - hard_limit_sec

        plans.append(
            AudioChunkPlan(
                chunk_index=idx,
                core_start_sec=round(cursor, 3),
                core_end_sec=round(core_end, 3),
                padded_start_sec=round(pad_start, 3),
                padded_end_sec=round(pad_end, 3),
            )
        )
        cursor = core_end
        idx += 1

    return plans
