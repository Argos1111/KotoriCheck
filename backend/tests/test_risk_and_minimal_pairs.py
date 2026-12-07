from __future__ import annotations

from eval.minimal_pairs import run_minimal_pair_benchmark

from app.services.risk_analyzer import analyze_segment_risk, assemble_grounded_text


def test_minimal_pair_benchmark_zero_false_greens():
    report = run_minimal_pair_benchmark()
    summary = report["summary"]
    assert summary["critical_total"] >= 28
    assert summary["false_green_count"] == 0, f"False greens detected: {report['critical_results']}"
    assert summary["false_green_rate"] == 0.0
    assert summary["critical_red_recall"] >= 0.95
    assert all(r["passed"] for r in report["critical_results"])
    assert summary["whitelist_green_precision"] == 1.0


def test_grounded_text_assembly_blocks_unseen_hallucination():
    texts = {
        "haas": "ディープ飼育の推論モデルが話題です",
        "whisper": "ディープシークレットの推論モデルが話題です",
        "sarashina": "D飼育の推論モデルが話題です",
    }
    res = analyze_segment_risk(texts, asr_mode="3-way")
    assert res.pre_merge_risk in ("YELLOW", "RED")
    assert len(res.diff_slots) >= 1

    # Even if an adversarial/buggy LLM tries to select a nonexistent model ID or inject text,
    # assemble_grounded_text ONLY outputs verbatim ASR substrings.
    bad_selections = {
        slot["slot_id"]: "DeepSeek_HALLUCINATED"
        for slot in res.diff_slots
        if slot["type"] == "slot"
    }
    grounded, _ = assemble_grounded_text(res.diff_slots, bad_selections)
    assert "DeepSeek" not in grounded
    assert "推論モデルが話題です" in grounded


def test_katakana_kanji_homophone_and_majority_grounded_text():
    # Live case #35: WhisperX & Sarashina both got メモリ while Haas got 目盛り
    texts = {
        "whisper": "64ぐらい用意したいから そうするとね今だってねメモリも高いし",
        "haas": "64ぐらい用意したいからそうするとね今だってね目盛りも高いし。",
        "sarashina": "64ぐらい用意したいからそうするとね今だってねメモリも高いし",
    }
    res = analyze_segment_risk(texts, asr_mode="3-way")
    assert res.pre_merge_risk in ("YELLOW", "RED")
    assert "メモリ" in res.grounded_text
    assert "目盛り" not in res.grounded_text
    assert any(
        {d["model_a_text"], d["model_b_text"]} == {"メモリ", "目盛り"}
        for d in res.non_whitelist_diffs
    )

    # Even on a whitelisted variant (できる x2 vs 出来る x1), majority surface wins
    res_wl = analyze_segment_risk(
        {
            "whisper": "対応できる見込みです",
            "haas": "対応出来る見込みです",
            "sarashina": "対応できる見込みです",
        },
        asr_mode="3-way",
    )
    assert res_wl.pre_merge_risk == "GREEN"
    assert "対応できる見込みです" == res_wl.grounded_text


def test_seg21_independent_slots_allow_minority_hybrid_selection():
    # Live case #21: Haas alone got 革ジャン (minority) while WhisperX got 5090でございますね
    texts = {
        "whisper": "カワジャン先生の5090でございますね",
        "haas": "革ジャン先生の号セ",
        "sarashina": "川ジャン先生の5090でございますけど。",
    }
    res = analyze_segment_risk(texts, asr_mode="3-way")
    assert res.pre_merge_risk == "RED"
    slot_items = [s for s in res.diff_slots if s["type"] == "slot"]
    assert len(slot_items) == 2
    assert slot_items[0]["options"] == {
        "whisper": "カワジャン",
        "haas": "革ジャン",
        "sarashina": "川ジャン",
    }
    assert slot_items[1]["options"]["whisper"] == "5090でございますね"
    assert slot_items[1]["options"]["haas"] == "号セ"

    # Selecting minority haas on slot_0 + whisper on slot_1 yields exact hybrid grounded_text
    grounded, attr = assemble_grounded_text(
        res.diff_slots,
        {"slot_0": "haas", "slot_1": "whisper"},
    )
    assert grounded == "革ジャン先生の5090でございますね"
    assert attr[0]["span"] == "革ジャン"
    assert attr[0]["supported_by"] == ["haas"]
    assert attr[2]["span"] == "5090でございますね"
    assert attr[2]["supported_by"] == ["whisper"]
