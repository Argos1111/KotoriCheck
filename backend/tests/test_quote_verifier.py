from __future__ import annotations

from app.services.quote_verifier import find_candidate_segments


def test_find_candidate_segments_matches_across_all_three_asr_lanes():
    segments = [
        {
            "id": "seg_0",
            "seq_index": 0,
            "start_sec": 0.0,
            "end_sec": 4.0,
            "grounded_text": "こんにちは、今日はいい天気ですね",
            "haas_text": "こんにちは、今日はいい天気ですね",
            "whisper_text": "こんにちは今日はいい天気ですね",
            "sarashina_text": "こんにちは、今日はいい天気ですね",
        },
        {
            "id": "seg_1",
            "seq_index": 1,
            "start_sec": 66.7,
            "end_sec": 69.9,
            "grounded_text": "40数万とかだったはずなので50万近辺",
            "haas_text": "",
            "whisper_text": "確かに僕の記憶の限りだと40数万とかだったはずなので50万近辺",
            "sarashina_text": "確かに僕の記憶の限りだと40数万とかだったはずなので50万金店",
        },
        {
            "id": "seg_2",
            "seq_index": 2,
            "start_sec": 83.1,
            "end_sec": 85.4,
            "grounded_text": "なんなら中古の経とかより全然高い",
            "haas_text": "なんなら中古の経とかより全然高い",
            "whisper_text": "なんなら中古のKとかより全然高い",
            "sarashina_text": "なんなら中古の経緯とかより全然高い",
        },
    ]

    # Should match seg_2 via katakana reading even when query uses the correct kanji "中古の軽"!
    res_kei = find_candidate_segments(segments, "中古の軽より全然高い")
    best_kei = max(res_kei, key=lambda x: x["match_score"])
    assert best_kei["segment_id"] == "seg_2"
    assert best_kei["match_score"] >= 80.0

    # Should match seg_1 even though Haas completely omitted it!
    res_40 = find_candidate_segments(segments, "発売当初は40数万円だった")
    best_40 = max(res_40, key=lambda x: x["match_score"])
    assert best_40["segment_id"] == "seg_1"
    assert best_40["match_score"] >= 50.0

    # Fabricated quote not spoken anywhere should score low
    res_fake = find_candidate_segments(segments, "火星移住計画は来年に延期された")
    best_fake = max(res_fake, key=lambda x: x["match_score"])
    assert best_fake["match_score"] < 40.0
