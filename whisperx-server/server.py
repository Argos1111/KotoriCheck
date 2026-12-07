from __future__ import annotations

import asyncio
import gc
import os
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

# Allow pyannote/lightning checkpoints to load cleanly on PyTorch 2.6+
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _configure_windows_runtime_paths() -> None:
    """Ensure venv Scripts (ffmpeg.exe) and NVIDIA CUDA/cuDNN DLLs are discoverable on Windows."""
    extra_dirs: list[Path] = [Path(sys.executable).resolve().parent]
    site_packages = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages"
    for rel in (
        "torch/lib",
        "nvidia/cudnn/bin",
        "nvidia/cublas/bin",
        "nvidia/cuda_runtime/bin",
        "ctranslate2",
    ):
        cand = site_packages / rel
        if cand.is_dir():
            extra_dirs.append(cand)
    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    for d in extra_dirs:
        s = str(d)
        if s not in path_parts:
            path_parts.insert(0, s)
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(s)
            except OSError:
                pass
    os.environ["PATH"] = os.pathsep.join(path_parts)


_configure_windows_runtime_paths()

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from faster_whisper import WhisperModel
import torch
import whisperx

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

WHISPERX_MODEL = os.environ.get("WHISPERX_MODEL", "large-v3-turbo")
WHISPERX_DEVICE = os.environ.get("WHISPERX_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
WHISPERX_COMPUTE_TYPE = os.environ.get(
    "WHISPERX_COMPUTE_TYPE", "float16" if WHISPERX_DEVICE == "cuda" else "int8"
)
WHISPERX_BEAM_SIZE = int(os.environ.get("WHISPERX_BEAM_SIZE", "5"))
WHISPERX_DEFAULT_LANG = os.environ.get("WHISPERX_LANGUAGE", "ja")
WHISPERX_API_KEY = os.environ.get("WHISPERX_API_KEY", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
DIARIZE_MODEL = os.environ.get("WHISPERX_DIARIZE_MODEL", "pyannote/speaker-diarization-community-1")
MERGE_MODE = os.environ.get("WHISPERX_MERGE_MODE", "mid_sentence").strip().lower()  # mid_sentence | turn | none
MERGE_MAX_SEC = float(os.environ.get("WHISPERX_MERGE_MAX_SEC", "30.0"))
MERGE_MAX_GAP_SEC = float(os.environ.get("WHISPERX_MERGE_MAX_GAP_SEC", "1.0"))
MERGE_MAX_CHARS = int(os.environ.get("WHISPERX_MERGE_MAX_CHARS", "260"))


def _load_diarization_pipeline(hf_token: str, device: str, model_name: str):
    """Support both WhisperX 3.3+ (whisperx.diarize.DiarizationPipeline) and earlier imports."""
    try:
        from whisperx.diarize import DiarizationPipeline
    except ImportError:
        from whisperx import DiarizationPipeline  # type: ignore

    try:
        return DiarizationPipeline(model_name=model_name, token=hf_token, device=device)
    except TypeError:
        return DiarizationPipeline(model_name=model_name, use_auth_token=hf_token, device=device)


def _consolidate_segment_speakers(
    seg_start: float,
    seg_end: float,
    seg_speaker: str | None,
    seg_words: list[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """
    Pick duration-weighted dominant speaker for a natural Whisper utterance segment.
    Suppresses spurious multi-speaker flags caused by pyannote 1.0s sliding-window edge jitter
    on short single-speaker utterances (<6.0s or secondary speaker <1.5s).
    """
    dur_by_spk: dict[str, float] = {}
    for w in seg_words:
        sp = w.get("speaker")
        if not sp:
            continue
        w_dur = max(0.02, float(w["end"]) - float(w["start"]))
        dur_by_spk[sp] = dur_by_spk.get(sp, 0.0) + w_dur

    if not dur_by_spk:
        for w in seg_words:
            w["speaker"] = seg_speaker
        return seg_speaker, seg_words

    ranked = sorted(dur_by_spk.items(), key=lambda kv: kv[1], reverse=True)
    dominant = ranked[0][0]
    seg_dur = max(0.0, seg_end - seg_start)
    second_dur = ranked[1][1] if len(ranked) > 1 else 0.0

    # Keep single dominant speaker unless this is genuinely a long segment with two substantial turns
    if seg_dur < 6.0 or second_dur < 1.5:
        for w in seg_words:
            w["speaker"] = dominant
        return dominant, seg_words

    # Long segment with genuine multi-speaker content: fill missing word labels from neighbors
    last = dominant
    for w in seg_words:
        if w.get("speaker"):
            last = w["speaker"]
        else:
            w["speaker"] = last
    return dominant, seg_words


_SENTENCE_END_PUNCT = frozenset("。？！?!")
_SENTENCE_FINAL_EXCLUSIONS = (
    "本当に",
    "確かに",
    "別に",
    "もの",
    "なの",
    "かの",
    "かも",
    "なんで",
    "です",
    "ます",
    "でした",
    "ました",
    "ない",
    "ですね",
    "ますね",
    "ですよ",
    "ますよ",
    "っすね",
    "よね",
    "かな",
)
_MID_SENTENCE_MULTI_SUFFIXES = (
    "ということで",
    "というわけで",
    "っていう",
    "という",
    "といえば",
    "けれども",
    "けれど",
    "んだけど",
    "んですけど",
    "だけど",
    "けど",
    "なので",
    "ので",
    "だから",
    "から",
    "ながら",
    "なくて",
    "じゃなくて",
    "じゃなく",
    "たら",
    "なら",
    "れば",
    "えば",
    "って",
    "とか",
    "たり",
    "んで",
    "して",
    "いて",
    "えて",
    "くて",
)
_MID_SENTENCE_SINGLE_CHARS = frozenset("をがはへともばにのでて、，,")


def _is_mid_sentence_ending(text: str) -> bool:
    """Return True if Japanese utterance text clearly stops mid-sentence (particle/conjunction)."""
    t = text.strip()
    if not t:
        return False
    if t[-1] in _SENTENCE_END_PUNCT:
        return False
    if t[-1] in ("、", "，", ","):
        return True
    if any(t.endswith(ex) for ex in _SENTENCE_FINAL_EXCLUSIONS):
        return False
    if any(t.endswith(suf) for suf in _MID_SENTENCE_MULTI_SUFFIXES):
        return True
    if t[-1] in _MID_SENTENCE_SINGLE_CHARS:
        return True
    return False


def _merge_segments(
    segments: list[dict[str, Any]],
    *,
    mode: str = MERGE_MODE,
    max_sec: float = MERGE_MAX_SEC,
    max_gap_sec: float = MERGE_MAX_GAP_SEC,
    max_chars: int = MERGE_MAX_CHARS,
) -> list[dict[str, Any]]:
    """
    Merge consecutive same-speaker utterance segments according to policy:
      - 'none': keep faster-whisper native segments as-is
      - 'mid_sentence' (Option B): merge only when previous segment ends mid-sentence
      - 'turn' (Option C): merge all consecutive same-speaker segments up to max_sec/max_gap_sec
    """
    if mode == "none" or len(segments) <= 1:
        return segments

    merged: list[dict[str, Any]] = []
    for seg in segments:
        if not merged:
            merged.append(
                {
                    **seg,
                    "words": list(seg.get("words") or []),
                }
            )
            continue

        prev = merged[-1]
        same_speaker = prev.get("speaker") == seg.get("speaker")
        gap = float(seg["start"]) - float(prev["end"])
        cand_dur = float(seg["end"]) - float(prev["start"])
        cand_chars = len(prev["text"]) + len(seg["text"])

        should_merge = False
        if same_speaker and gap <= max_gap_sec and cand_dur <= max_sec and cand_chars <= max_chars:
            if mode == "turn":
                should_merge = True
            elif mode == "mid_sentence":
                should_merge = _is_mid_sentence_ending(prev["text"])

        if should_merge:
            sep = "" if prev["text"][-1] in ("、", "，", ",", " ") else " "
            prev["text"] = f"{prev['text']}{sep}{seg['text']}".strip()
            prev["end"] = seg["end"]
            prev["words"].extend(seg.get("words") or [])
        else:
            merged.append(
                {
                    **seg,
                    "words": list(seg.get("words") or []),
                }
            )

    for idx, seg in enumerate(merged):
        seg["id"] = idx
    return merged


class WhisperXRuntime:
    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.asr_model: WhisperModel | None = None
        self.diarize_pipeline: Any = None
        self.diarize_error: str | None = None

    def ensure_loaded(self) -> None:
        if self.asr_model is None:
            print(
                f"[whisperx-server] Loading faster-whisper model={WHISPERX_MODEL} "
                f"device={WHISPERX_DEVICE} compute_type={WHISPERX_COMPUTE_TYPE}..."
            )
            self.asr_model = WhisperModel(
                WHISPERX_MODEL,
                device=WHISPERX_DEVICE,
                compute_type=WHISPERX_COMPUTE_TYPE,
            )
        if HF_TOKEN and self.diarize_pipeline is None and self.diarize_error is None:
            try:
                print(f"[whisperx-server] Loading diarization pipeline={DIARIZE_MODEL}...")
                self.diarize_pipeline = _load_diarization_pipeline(
                    HF_TOKEN, WHISPERX_DEVICE, DIARIZE_MODEL
                )
            except Exception as exc:
                self.diarize_error = str(exc)
                print(f"[whisperx-server] WARNING: Diarization pipeline failed to load: {exc}")

    def transcribe_sync(
        self,
        audio_path: str,
        *,
        language: str,
        diarize: bool,
        min_speakers: int | None,
        max_speakers: int | None,
    ) -> dict[str, Any]:
        self.ensure_loaded()
        assert self.asr_model is not None
        t0 = time.perf_counter()

        # 1. Native faster-whisper with Silero VAD + word timestamps for natural Japanese utterance boundaries
        #    (Avoids WhisperX's 30s VAD-blob merging and wav2vec2 CTC alignment drift on conversational Japanese)
        seg_iter, info = self.asr_model.transcribe(
            audio_path,
            language=language or WHISPERX_DEFAULT_LANG,
            beam_size=WHISPERX_BEAM_SIZE,
            vad_filter=True,
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        detected_lang = getattr(info, "language", None) or language or WHISPERX_DEFAULT_LANG

        raw_segments: list[dict[str, Any]] = []
        for s in seg_iter:
            text = (s.text or "").strip()
            if not text:
                continue
            words: list[dict[str, Any]] = []
            for w in s.words or []:
                w_txt = (w.word or "").strip()
                if not w_txt:
                    continue
                words.append(
                    {
                        "word": w_txt,
                        "start": round(float(w.start), 3),
                        "end": round(float(w.end), 3),
                        "score": round(float(getattr(w, "probability", 1.0)), 4),
                    }
                )
            raw_segments.append(
                {
                    "start": round(float(s.start), 3),
                    "end": round(float(s.end), 3),
                    "text": text,
                    "words": words,
                }
            )

        # 2. Load 16kHz audio array for duration & in-memory pyannote speaker diarization
        audio = whisperx.load_audio(audio_path)
        duration_sec = round(float(len(audio)) / 16000.0, 3)

        result: dict[str, Any] = {"segments": raw_segments}
        diarization_applied = False
        if diarize and self.diarize_pipeline is not None and raw_segments:
            diar_kwargs: dict[str, Any] = {}
            if min_speakers is not None:
                diar_kwargs["min_speakers"] = min_speakers
            if max_speakers is not None:
                diar_kwargs["max_speakers"] = max_speakers
            diarize_segments = self.diarize_pipeline(audio, **diar_kwargs)
            result = whisperx.assign_word_speakers(diarize_segments, result)
            diarization_applied = True

        # 3. Format OpenAI-compatible verbose_json with consolidated segment/word speakers
        out_segments: list[dict[str, Any]] = []
        flat_words: list[dict[str, Any]] = []
        full_texts: list[str] = []

        for idx, seg in enumerate(result.get("segments") or []):
            seg_start = round(float(seg.get("start", 0.0)), 3)
            seg_end = round(float(seg.get("end", seg_start)), 3)
            seg_text = str(seg.get("text") or "").strip()
            if not seg_text:
                continue

            seg_words: list[dict[str, Any]] = []
            for w in seg.get("words") or []:
                w_txt = str(w.get("word") or "").strip()
                if not w_txt:
                    continue
                item: dict[str, Any] = {
                    "word": w_txt,
                    "start": round(float(w.get("start", seg_start)), 3),
                    "end": round(float(w.get("end", seg_start)), 3),
                    "speaker": w.get("speaker"),
                }
                if w.get("score") is not None:
                    item["score"] = round(float(w["score"]), 4)
                seg_words.append(item)

            seg_speaker, seg_words = _consolidate_segment_speakers(
                seg_start, seg_end, seg.get("speaker"), seg_words
            )
            out_segments.append(
                {
                    "id": idx,
                    "start": seg_start,
                    "end": seg_end,
                    "text": seg_text,
                    "speaker": seg_speaker,
                    "words": seg_words,
                }
            )

        out_segments = _merge_segments(out_segments)
        flat_words = [w for seg in out_segments for w in (seg.get("words") or [])]
        full_texts = [seg["text"] for seg in out_segments if seg.get("text")]

        if WHISPERX_DEVICE == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        return {
            "task": "transcribe",
            "language": detected_lang,
            "duration": duration_sec,
            "text": " ".join(full_texts).strip(),
            "model": f"whisperx-{WHISPERX_MODEL}",
            "merge_mode": MERGE_MODE,
            "diarization_enabled": diarization_applied,
            "diarization_error": self.diarize_error,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
            "segments": out_segments,
            "words": flat_words,
        }


runtime = WhisperXRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await asyncio.to_thread(runtime.ensure_loaded)
    yield


app = FastAPI(title="WhisperX OpenAI-Compatible API Server", version="0.2.0", lifespan=lifespan)


def _check_auth(authorization: str | None) -> None:
    if not WHISPERX_API_KEY:
        return
    if not authorization or authorization != f"Bearer {WHISPERX_API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid API key")


@app.get("/v1/models")
async def list_models(authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    return {
        "object": "list",
        "data": [
            {
                "id": f"whisperx-{WHISPERX_MODEL}",
                "object": "model",
                "device": WHISPERX_DEVICE,
                "cuda_available": torch.cuda.is_available(),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "diarization_ready": runtime.diarize_pipeline is not None,
                "diarization_error": runtime.diarize_error,
            }
        ],
    }


@app.post("/v1/audio/transcriptions")
async def transcribe_audio(
    file: UploadFile = File(...),
    model: str = Form(default=f"whisperx-{WHISPERX_MODEL}"),
    language: str = Form(default=WHISPERX_DEFAULT_LANG),
    response_format: str = Form(default="verbose_json"),
    diarize: str = Form(default="true"),
    min_speakers: int | None = Form(default=None),
    max_speakers: int | None = Form(default=None),
    authorization: str | None = Header(default=None),
):
    _check_auth(authorization)
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    audio_bytes = await file.read()

    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_path = Path(tmp.name)
    try:
        tmp.write(audio_bytes)
        tmp.close()

        do_diarize = diarize.lower() not in ("false", "0", "no")
        async with runtime.lock:
            payload = await asyncio.to_thread(
                runtime.transcribe_sync,
                str(tmp_path),
                language=language,
                diarize=do_diarize,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
            )

        if response_format == "json":
            return {"text": payload["text"], "model": payload["model"]}
        return payload
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=os.environ.get("WHISPERX_HOST", "0.0.0.0"),
        port=int(os.environ.get("WHISPERX_PORT", "8005")),
    )
