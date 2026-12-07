from __future__ import annotations

import json
import mimetypes
import time
from pathlib import Path
from typing import Any

import httpx

from app.adapters.base import ASRResult, BaseASRAdapter, SegmentTimestamp, WordTimestamp
from app.config import ASRProviderConfig


def _auth_headers(cfg: ASRProviderConfig) -> dict[str, str]:
    api_key = cfg.get_api_key()
    if api_key:
        return {"Authorization": f"Bearer {api_key}"}
    return {}


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext == ".wav":
        return "audio/wav"
    if ext == ".mp3":
        return "audio/mpeg"
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _parse_haas_verbose_json(payload: dict[str, Any]) -> tuple[list[SegmentTimestamp], list[WordTimestamp]]:
    """Parse OpenAI-compatible verbose_json segments, words, and optional speaker labels (Haas & WhisperX)."""
    top_words: list[WordTimestamp] = []
    for w in payload.get("words") or []:
        word_text = str(w.get("word") or w.get("text") or "")
        if not word_text:
            continue
        top_words.append(
            WordTimestamp(
                word=word_text,
                start=float(w.get("start", 0.0)),
                end=float(w.get("end", 0.0)),
                speaker=w.get("speaker"),
            )
        )

    segments: list[SegmentTimestamp] = []
    for idx, s in enumerate(payload.get("segments") or []):
        seg_start = float(s.get("start", 0.0))
        seg_end = float(s.get("end", 0.0))
        seg_speaker = s.get("speaker")
        seg_words: list[WordTimestamp] = []
        for sw in s.get("words") or []:
            wt = str(sw.get("word") or sw.get("text") or "")
            if wt:
                seg_words.append(
                    WordTimestamp(
                        word=wt,
                        start=float(sw.get("start", seg_start)),
                        end=float(sw.get("end", seg_end)),
                        speaker=sw.get("speaker") or seg_speaker,
                    )
                )
        if not seg_words and top_words:
            seg_words = [
                w
                for w in top_words
                if (w.start + w.end) / 2.0 >= seg_start - 1e-3
                and (w.start + w.end) / 2.0 <= seg_end + 1e-3
            ]
        if not seg_speaker and seg_words:
            counts: dict[str, int] = {}
            for sw in seg_words:
                if sw.speaker:
                    counts[sw.speaker] = counts.get(sw.speaker, 0) + 1
            if counts:
                seg_speaker = max(counts.items(), key=lambda kv: kv[1])[0]

        segments.append(
            SegmentTimestamp(
                id=int(s.get("id", idx)),
                start=seg_start,
                end=seg_end,
                text=str(s.get("text") or "").strip(),
                speaker=seg_speaker,
                words=seg_words,
            )
        )

    if not top_words and segments:
        for seg in segments:
            top_words.extend(seg.words)

    return segments, top_words


class HaasASRAdapter(BaseASRAdapter):
    """Local Haas-ja OpenAI-compatible ASR adapter with verbose_json + segment/word timestamps."""

    async def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "ja",
        prompt: str | None = None,
        keywords: list[str] | None = None,
        biasing_threshold: float | None = None,
    ) -> ASRResult:
        path = Path(audio_path)
        url = f"{self.config.base_url.rstrip('/')}/audio/transcriptions"
        # httpx requires data to be a Mapping; list values repeat multipart fields cleanly
        form_data: dict[str, Any] = {
            "model": self.config.model,
            "language": language,
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["segment", "word"],
        }
        request_meta: dict[str, Any] = {
            "audio_file": path.name,
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment", "word"],
        }

        t0 = time.perf_counter()
        audio_bytes = path.read_bytes()
        files = {"file": (path.name, audio_bytes, _guess_mime(path))}
        async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
            resp = await client.post(
                url,
                headers=_auth_headers(self.config),
                data=form_data,
                files=files,
            )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        resp.raise_for_status()
        payload = resp.json()

        segments, words = _parse_haas_verbose_json(payload)
        full_text = str(payload.get("text") or "".join(s.text for s in segments)).strip()
        duration_sec = payload.get("duration")

        return ASRResult(
            provider_id=self.provider_id,
            model_name=self.config.model,
            text=full_text,
            segments=segments,
            words=words,
            duration_sec=float(duration_sec) if duration_sec is not None else None,
            model_fingerprint=resp.headers.get("X-ASR-Model-Fingerprint"),
            raw_response=payload,
            latency_ms=latency_ms,
            request_meta=request_meta,
        )

    async def health_check(self) -> dict[str, Any]:
        info = await super().health_check()
        url = f"{self.config.base_url.rstrip('/')}/models"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url, headers=_auth_headers(self.config))
            info["reachable"] = resp.status_code < 500
            info["http_status"] = resp.status_code
        except Exception as exc:
            info["reachable"] = False
            info["error"] = str(exc)
        return info


class SarashinaASRAdapter(BaseASRAdapter):
    """Sarashina3.2 ASR adapter (<=60s 16kHz mono 16bit WAV, keywords/biasing_threshold, Fingerprint)."""

    async def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "ja",
        prompt: str | None = None,
        keywords: list[str] | None = None,
        biasing_threshold: float | None = None,
    ) -> ASRResult:
        path = Path(audio_path)
        url = f"{self.config.base_url.rstrip('/')}/audio/transcriptions"
        data: dict[str, str] = {
            "model": self.config.model,
            "language": language,
        }

        sanitized_keywords: list[str] = []
        if keywords:
            max_kw = self.config.capabilities.max_keywords or 200
            max_chars = self.config.capabilities.max_keyword_chars or 64
            for kw in keywords:
                k = kw.strip()
                if k and len(k) <= max_chars and k not in sanitized_keywords:
                    sanitized_keywords.append(k)
                if len(sanitized_keywords) >= max_kw:
                    break
            if sanitized_keywords:
                data["keywords"] = json.dumps(sanitized_keywords, ensure_ascii=False)
                if biasing_threshold is not None:
                    data["biasing_threshold"] = str(biasing_threshold)

        request_meta: dict[str, Any] = {
            "audio_file": path.name,
            "keywords_count": len(sanitized_keywords),
            "biasing_threshold": biasing_threshold if sanitized_keywords else None,
        }

        t0 = time.perf_counter()
        audio_bytes = path.read_bytes()
        files = {"file": (path.name, audio_bytes, "audio/wav")}
        async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
            resp = await client.post(
                url,
                headers=_auth_headers(self.config),
                data=data,
                files=files,
            )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        resp.raise_for_status()
        payload = resp.json()

        return ASRResult(
            provider_id=self.provider_id,
            model_name=self.config.model,
            text=str(payload.get("text") or "").strip(),
            model_fingerprint=resp.headers.get("X-ASR-Model-Fingerprint"),
            raw_response=payload,
            latency_ms=latency_ms,
            request_meta=request_meta,
        )


class WhisperXASRAdapter(BaseASRAdapter):
    """Local WhisperX server adapter (large-v3-turbo + forced alignment + pyannote diarization)."""

    async def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "ja",
        prompt: str | None = None,
        keywords: list[str] | None = None,
        biasing_threshold: float | None = None,
    ) -> ASRResult:
        path = Path(audio_path)
        url = f"{self.config.base_url.rstrip('/')}/audio/transcriptions"
        form_data: dict[str, Any] = {
            "model": self.config.model,
            "language": language,
            "response_format": "verbose_json",
            "diarize": "true" if self.config.capabilities.supports_diarization else "false",
        }
        request_meta: dict[str, Any] = {
            "audio_file": path.name,
            "response_format": "verbose_json",
            "diarize": self.config.capabilities.supports_diarization,
        }

        t0 = time.perf_counter()
        audio_bytes = path.read_bytes()
        files = {"file": (path.name, audio_bytes, _guess_mime(path))}
        async with httpx.AsyncClient(timeout=self.config.timeout_sec) as client:
            resp = await client.post(
                url,
                headers=_auth_headers(self.config),
                data=form_data,
                files=files,
            )
        latency_ms = int((time.perf_counter() - t0) * 1000)
        resp.raise_for_status()
        payload = resp.json()

        segments, words = _parse_haas_verbose_json(payload)
        full_text = str(payload.get("text") or "".join(s.text for s in segments)).strip()
        duration_sec = payload.get("duration")

        return ASRResult(
            provider_id=self.provider_id,
            model_name=str(payload.get("model") or self.config.model),
            text=full_text,
            segments=segments,
            words=words,
            duration_sec=float(duration_sec) if duration_sec is not None else None,
            model_fingerprint=resp.headers.get("X-ASR-Model-Fingerprint"),
            raw_response=payload,
            latency_ms=latency_ms,
            request_meta={
                **request_meta,
                "diarization_enabled": payload.get("diarization_enabled"),
            },
        )

    async def health_check(self) -> dict[str, Any]:
        info = await super().health_check()
        url = f"{self.config.base_url.rstrip('/')}/models"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url, headers=_auth_headers(self.config))
            info["reachable"] = resp.status_code < 500
            info["http_status"] = resp.status_code
        except Exception as exc:
            info["reachable"] = False
            info["error"] = str(exc)
        return info


def create_asr_adapter(provider_id: str, config: ASRProviderConfig) -> BaseASRAdapter:
    mapping = {
        "whisperx": WhisperXASRAdapter,
        "haas": HaasASRAdapter,
        "sarashina_asr": SarashinaASRAdapter,
    }
    cls = mapping.get(config.adapter)
    if not cls:
        raise ValueError(f"Unsupported ASR adapter: {config.adapter}")
    return cls(provider_id=provider_id, config=config)
