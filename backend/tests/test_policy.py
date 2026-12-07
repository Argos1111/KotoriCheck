from __future__ import annotations

from app.config import load_settings
from app.policy import SensitivityProfile, evaluate_policy


def test_public_open_allows_three_way_with_whisperx_and_warns_free_training():
    settings = load_settings()
    dec = evaluate_policy(settings, SensitivityProfile.PUBLIC_OPEN)
    assert dec.asr_mode == "3-way"
    assert set(dec.allowed_asr_ids) == {"whisperx", "haas", "sarashina_asr"}
    assert dec.allowed_merge_llm_ids[0] == "sarashina_llm"
    assert set(dec.allowed_merge_llm_ids) == {"plamo_prime", "sarashina_llm", "local_llmjp"}
    assert dec.web_search_allowed is True
    assert dec.web_search_requires_anonymization is True
    assert any("学習利用" in w for w in dec.warnings)


def test_broadcast_copyrighted_blocks_sarashina_free_and_drops_to_local_two_way():
    settings = load_settings()
    dec = evaluate_policy(settings, SensitivityProfile.BROADCAST_COPYRIGHTED)
    assert dec.asr_mode == "2-way"
    assert set(dec.allowed_asr_ids) == {"whisperx", "haas"}
    assert "sarashina_asr" in dec.blocked_asr_reasons
    assert dec.allowed_merge_llm_ids == ["local_llmjp"]
    assert "plamo_prime" in dec.blocked_merge_llm_reasons
    assert "sarashina_llm" in dec.blocked_merge_llm_reasons


def test_confidential_domestic_uses_local_two_way_and_blocks_web_search():
    settings = load_settings()
    dec = evaluate_policy(settings, SensitivityProfile.CONFIDENTIAL_DOMESTIC)
    assert dec.asr_mode == "2-way"
    assert set(dec.allowed_asr_ids) == {"whisperx", "haas"}
    assert dec.allowed_merge_llm_ids == ["local_llmjp"]
    assert dec.web_search_allowed is False


def test_local_only_allows_both_local_whisperx_and_haas():
    settings = load_settings()
    dec = evaluate_policy(settings, SensitivityProfile.LOCAL_ONLY)
    assert dec.asr_mode == "2-way"
    assert set(dec.allowed_asr_ids) == {"whisperx", "haas"}
    assert dec.allowed_merge_llm_ids == ["local_llmjp"]
    assert dec.web_search_allowed is False
