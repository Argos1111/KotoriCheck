from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from app.config import ASRProviderConfig


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    speaker: str | None = None


class SegmentTimestamp(BaseModel):
    id: int = 0
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: list[WordTimestamp] = Field(default_factory=list)


class ASRResult(BaseModel):
    provider_id: str
    model_name: str
    text: str
    segments: list[SegmentTimestamp] = Field(default_factory=list)
    words: list[WordTimestamp] = Field(default_factory=list)
    duration_sec: float | None = None
    model_fingerprint: str | None = None
    raw_response: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = 0
    request_meta: dict[str, Any] = Field(default_factory=dict)


class BaseASRAdapter(ABC):
    def __init__(self, provider_id: str, config: ASRProviderConfig) -> None:
        self.provider_id = provider_id
        self.config = config

    @abstractmethod
    async def transcribe(
        self,
        audio_path: str | Path,
        *,
        language: str = "ja",
        prompt: str | None = None,
        keywords: list[str] | None = None,
        biasing_threshold: float | None = None,
    ) -> ASRResult:
        """Transcribe a single audio file and return normalized ASRResult."""

    async def health_check(self) -> dict[str, Any]:
        """Lightweight reachability check."""
        return {
            "provider_id": self.provider_id,
            "display_name": self.config.display_name,
            "base_url": self.config.base_url,
            "enabled": self.config.enabled,
            "api_key_configured": bool(self.config.get_api_key())
            or self.config.data_policy.execution_axis == "local",
        }
