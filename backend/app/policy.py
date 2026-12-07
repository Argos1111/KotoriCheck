from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field

from app.config import ASRProviderConfig, LLMProviderConfig, Settings


class SensitivityProfile(str, Enum):
    PUBLIC_OPEN = "public_open"
    BROADCAST_COPYRIGHTED = "broadcast_copyrighted"
    CONFIDENTIAL_DOMESTIC = "confidential_domestic"
    LOCAL_ONLY = "local_only"


class PolicyDecision(BaseModel):
    profile: SensitivityProfile
    asr_mode: Literal["3-way", "2-way", "1-way", "none"]
    allowed_asr_ids: list[str] = Field(default_factory=list)
    blocked_asr_reasons: dict[str, str] = Field(default_factory=dict)
    allowed_merge_llm_ids: list[str] = Field(default_factory=list)
    blocked_merge_llm_reasons: dict[str, str] = Field(default_factory=dict)
    web_search_allowed: bool = False
    web_search_provider_id: str | None = None
    web_search_requires_anonymization: bool = True
    warnings: list[str] = Field(default_factory=list)


def _check_asr_for_profile(
    provider_id: str, cfg: ASRProviderConfig, profile: SensitivityProfile
) -> tuple[bool, str | None, str | None]:
    """Return (allowed, block_reason, warning)."""
    if not cfg.enabled:
        return False, "config.yaml で無効化されています", None

    dp = cfg.data_policy

    if profile == SensitivityProfile.LOCAL_ONLY:
        if dp.execution_axis != "local":
            return False, f"local_only プロファイルではクラウド実行 ({dp.execution_axis}) を禁止", None
        return True, None, None

    if profile == SensitivityProfile.CONFIDENTIAL_DOMESTIC:
        if dp.cross_border_transfer:
            return False, "国外データ移転があるため confidential_domestic では禁止", None
        if dp.training_use:
            return False, f"学習利用あり (plan_tier={dp.plan_tier}) のため機密素材の送信を禁止", None
        if not dp.pii_allowed:
            return False, "個人情報入力不可ポリシーのため機密素材の送信を禁止", None
        return True, None, None

    if profile == SensitivityProfile.BROADCAST_COPYRIGHTED:
        if not dp.third_party_copyright_allowed:
            return (
                False,
                f"第三者著作物の入力不可 (plan_tier={dp.plan_tier}) のため放送・配信素材を自動除外",
                None,
            )
        if dp.training_use:
            return (
                False,
                f"学習利用オプトアウト不可 (plan_tier={dp.plan_tier}) のため著作物素材を自動除外",
                None,
            )
        return True, None, None

    # public_open
    warn = None
    if dp.training_use:
        warn = (
            f"{cfg.display_name} ({provider_id}) は plan_tier={dp.plan_tier} のため入出力が学習利用される可能性があります。"
            "個人情報・第三者著作物が含まれないことを確認してください。"
        )
    return True, None, warn


def _check_merge_llm_for_profile(
    provider_id: str, cfg: LLMProviderConfig, profile: SensitivityProfile
) -> tuple[bool, str | None, str | None]:
    """Check whether an LLM provider may receive raw transcript text for merging / draft claims."""
    if not cfg.enabled:
        return False, "config.yaml で無効化されています", None

    dp = cfg.data_policy

    if profile == SensitivityProfile.LOCAL_ONLY:
        if dp.execution_axis != "local":
            return False, "local_only プロファイルではローカルLLMのみ許可", None
        return True, None, None

    if profile == SensitivityProfile.CONFIDENTIAL_DOMESTIC:
        if dp.execution_axis == "overseas_cloud" or dp.training_use or not dp.pii_allowed:
            return (
                False,
                f"機密素材ポリシー違反 (execution={dp.execution_axis}, training={dp.training_use}, pii={dp.pii_allowed})",
                None,
            )
        return True, None, None

    if profile == SensitivityProfile.BROADCAST_COPYRIGHTED:
        if dp.training_use or not dp.third_party_copyright_allowed:
            return (
                False,
                f"著作物素材の学習利用リスク (plan_tier={dp.plan_tier}) のため文字起こし統合から自動除外",
                None,
            )
        return True, None, None

    # public_open
    warn = None
    if dp.training_use:
        warn = f"{cfg.display_name} ({provider_id}) は学習利用あり (plan_tier={dp.plan_tier}) です。"
    return True, None, warn


def evaluate_policy(
    settings: Settings,
    profile: SensitivityProfile | str,
    require_api_keys: bool = False,
) -> PolicyDecision:
    """Evaluate allowed ASR/LLM providers and Web search permissions for a material sensitivity profile."""
    if isinstance(profile, str):
        profile = SensitivityProfile(profile)

    allowed_asr: list[str] = []
    blocked_asr: dict[str, str] = {}
    allowed_merge_llm: list[str] = []
    blocked_merge_llm: dict[str, str] = {}
    warnings: list[str] = []

    for pid, cfg in settings.asr_providers.items():
        ok, reason, warn = _check_asr_for_profile(pid, cfg, profile)
        if ok and require_api_keys and cfg.data_policy.execution_axis != "local" and not cfg.get_api_key():
            ok = False
            reason = f"環境変数 {cfg.api_key_env} が未設定のためスキップ"
        if ok:
            allowed_asr.append(pid)
            if warn:
                warnings.append(warn)
        else:
            blocked_asr[pid] = reason or "ポリシーにより除外"

    # Prioritize default_for_merge=True (e.g. local_llmjp) first
    sorted_llms = sorted(
        settings.llm_providers.items(),
        key=lambda kv: (not kv[1].default_for_merge, kv[1].data_policy.execution_axis != "local"),
    )
    for pid, cfg in sorted_llms:
        ok, reason, warn = _check_merge_llm_for_profile(pid, cfg, profile)
        if ok and require_api_keys and cfg.data_policy.execution_axis != "local" and not cfg.get_api_key():
            ok = False
            reason = f"環境変数 {cfg.api_key_env} が未設定のためスキップ"
        if ok:
            allowed_merge_llm.append(pid)
            if warn:
                warnings.append(warn)
        else:
            blocked_merge_llm[pid] = reason or "ポリシーにより除外"

    # Determine ASR mode
    n_asr = len(allowed_asr)
    if n_asr >= 3:
        asr_mode: Literal["3-way", "2-way", "1-way", "none"] = "3-way"
    elif n_asr == 2:
        asr_mode = "2-way"
        warnings.append(
            "2系統ASRモードで動作します（多数決が成立しないため、ホワイトリスト外の不一致はすべて要確認扱いになります）。"
        )
    elif n_asr == 1:
        asr_mode = "1-way"
        warnings.append(
            "1系統ASRモード（ローカル単一）で動作します。複数ASR比較は行われないため、重要箇所の人間聴取が必須です。"
        )
    else:
        asr_mode = "none"

    # Web search gate (allowed only for anonymized objective claims in public_open / broadcast_copyrighted)
    web_search_allowed = False
    web_search_provider_id: str | None = None
    if profile in (SensitivityProfile.PUBLIC_OPEN, SensitivityProfile.BROADCAST_COPYRIGHTED):
        for pid, cfg in settings.llm_providers.items():
            if cfg.enabled and cfg.capabilities.supports_web_search:
                if require_api_keys and not cfg.get_api_key():
                    continue
                web_search_allowed = True
                web_search_provider_id = pid
                if cfg.data_policy.cross_border_transfer:
                    warnings.append(
                        f"{cfg.display_name} のWeb検索は国外検索サービスを経由します。"
                        "話者の実名・個人情報を除いた匿名化命題のみを送信してください。"
                    )
                break
    else:
        warnings.append(
            f"{profile.value} プロファイルのため、外部Web検索ファクトチェックは自動ブロックされます。"
        )

    return PolicyDecision(
        profile=profile,
        asr_mode=asr_mode,
        allowed_asr_ids=allowed_asr,
        blocked_asr_reasons=blocked_asr,
        allowed_merge_llm_ids=allowed_merge_llm,
        blocked_merge_llm_reasons=blocked_merge_llm,
        web_search_allowed=web_search_allowed,
        web_search_provider_id=web_search_provider_id,
        web_search_requires_anonymization=True,
        warnings=warnings,
    )
