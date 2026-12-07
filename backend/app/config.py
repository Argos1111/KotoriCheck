from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _expand_env_vars(value: Any) -> Any:
    """Recursively expand ${VAR:-default} expressions in loaded YAML data."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            env_val = os.environ.get(var_name)
            return env_val if env_val not in (None, "") else default_val

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    return value


class DataPolicy(BaseModel):
    origin_axis: Literal["domestic_model", "overseas_open_model", "overseas_proprietary"]
    execution_axis: Literal["local", "domestic_cloud", "overseas_cloud"]
    cross_border_transfer: bool = False
    plan_tier: str = "free"
    retention: bool = False
    training_use: bool = False
    pii_allowed: bool = False
    third_party_copyright_allowed: bool = False
    notes: str = ""


class ASRCapabilities(BaseModel):
    supports_verbose_json: bool = False
    supports_word_timestamps: bool = False
    supports_segment_timestamps: bool = False
    supports_diarization: bool = False
    anchor_priority: int = 10
    supports_keywords: bool = False
    max_keywords: int = 0
    max_keyword_chars: int = 0
    supports_biasing_threshold: bool = False
    supports_prompt: bool = False
    max_duration_sec: int = 60
    max_file_mb: int = 30
    required_format: str = "wav_16k_mono_16bit"


class ASRProviderConfig(BaseModel):
    display_name: str
    adapter: str
    base_url: str
    api_key_env: str = ""
    model: str
    timeout_sec: float = 180.0
    enabled: bool = True
    capabilities: ASRCapabilities = Field(default_factory=ASRCapabilities)
    data_policy: DataPolicy

    def get_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "")


class LLMCapabilities(BaseModel):
    supports_thinking_trace: bool = False
    supports_tool_calling: bool = False
    supports_web_search: bool = False
    supports_responses_api_deep_research: bool = False
    max_allowed_domains: int = 0
    supports_structured_outputs: bool = False
    supports_guardrail: bool = False


class LLMProviderConfig(BaseModel):
    display_name: str
    adapter: str
    base_url: str
    api_key_env: str = ""
    model: str
    guardrail_model: str | None = None
    reasoning_effort: str | None = None
    timeout_sec: float = 180.0
    enabled: bool = True
    default_for_merge: bool = False
    default_for_audit: bool = False
    default_for_web_research: bool = False
    capabilities: LLMCapabilities = Field(default_factory=LLMCapabilities)
    data_policy: DataPolicy

    def get_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "")


class AppConfig(BaseModel):
    data_dir: str = "./data"
    sqlite_path: str = "./data/factcheck.db"
    default_sensitivity_profile: str = "public_open"
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    asr_max_concurrency: int = 3
    whisper_pass1_mode: Literal["chunked_30s", "whole_compressed"] = "chunked_30s"


class FactCheckConfig(BaseModel):
    allowed_primary_domains: list[str] = Field(default_factory=list)


class Settings(BaseModel):
    app: AppConfig = Field(default_factory=AppConfig)
    asr_providers: dict[str, ASRProviderConfig] = Field(default_factory=dict)
    llm_providers: dict[str, LLMProviderConfig] = Field(default_factory=dict)
    factcheck: FactCheckConfig = Field(default_factory=FactCheckConfig)
    project_root: Path = Field(default_factory=lambda: Path.cwd())

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p
        return (self.project_root / p).resolve()


def load_settings(config_path: str | Path | None = None) -> Settings:
    """Load config.yaml and .env into typed Settings."""
    if config_path is None:
        # Locate config.yaml from current directory or relative to this file
        candidate = Path(__file__).resolve().parents[2] / "config.yaml"
        config_path = candidate if candidate.exists() else Path("config.yaml")
    else:
        config_path = Path(config_path)

    project_root = config_path.resolve().parent
    env_file = project_root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    expanded = _expand_env_vars(raw)
    settings = Settings.model_validate(expanded)
    settings.project_root = project_root
    return settings
