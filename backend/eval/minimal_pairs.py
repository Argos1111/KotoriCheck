from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.risk_analyzer import analyze_segment_risk  # noqa: E402


@dataclass(frozen=True)
class MinimalPairCase:
    case_id: str
    category: str
    haas: str
    whisper: str
    sarashina: str
    expected_min_risk: Literal["GREEN", "YELLOW", "RED"]
    expected_exact_green: bool = False
    asr_mode: Literal["3-way", "2-way"] = "3-way"


# 26 critical minimal pairs (MUST NEVER pass as GREEN; critical polarity/number/predicate flips must be RED)
CRITICAL_MINIMAL_PAIRS: list[MinimalPairCase] = [
    # 1. Long sentence (>38 chars) polarity inversion (Review Finding #4 exact failure mode)
    MinimalPairCase(
        "long_neg_flip_43chars",
        "long_sentence_polarity",
        "先月の委員会で説明された通り、来年度の特別対策予算は前年比で2倍にはなっていません",
        "先月の委員会で説明された通り、来年度の特別対策予算は前年比で2倍になっています",
        "先月の委員会で説明された通り、来年度の特別対策予算は前年比で2倍にはなっていません",
        "RED",
    ),
    MinimalPairCase(
        "long_neg_flip_2way",
        "long_sentence_polarity",
        "今回の調査報告書においては、対象地域の土壌から基準値を超える物質は検出されていません",
        "今回の調査報告書においては、対象地域の土壌から基準値を超える物質は検出されています",
        "",
        "RED",
        asr_mode="2-way",
    ),
    # 2. Past / polite / plain / colloquial / dialectal negation flips
    MinimalPairCase(
        "past_neg_flip",
        "sentence_final_predicate",
        "会議には出席しました",
        "会議には出席しませんでした",
        "会議には出席しました",
        "RED",
    ),
    MinimalPairCase(
        "plain_neg_flip",
        "sentence_final_predicate",
        "その件は問題ない",
        "その件は問題ある",
        "その件は問題ない",
        "RED",
    ),
    MinimalPairCase(
        "colloquial_shiran",
        "dialect_negation",
        "そんなことは知らん",
        "そんなことは知る",
        "そんなことは知らん",
        "RED",
    ),
    MinimalPairCase(
        "kansai_ikahen",
        "dialect_negation",
        "明日は会場に行かへん",
        "明日は会場に行く",
        "明日は会場に行かへん",
        "RED",
    ),
    # 3. Negative prefixes (不/未/非/無)
    MinimalPairCase(
        "prefix_fukanou",
        "negation_prefix",
        "現在の技術では実現が不可能です",
        "現在の技術では実現が可能です",
        "現在の技術では実現が不可能です",
        "RED",
    ),
    MinimalPairCase(
        "prefix_mikakunin",
        "negation_prefix",
        "現時点で被害は未確認です",
        "現時点で被害は確認です",
        "現時点で被害は未確認です",
        "RED",
    ),
    MinimalPairCase(
        "prefix_hikoukai",
        "negation_prefix",
        "議事録は非公開とする方針です",
        "議事録は公開とする方針です",
        "議事録は非公開とする方針です",
        "RED",
    ),
    MinimalPairCase(
        "prefix_mukankei",
        "negation_prefix",
        "この問題とは無関係であると考えます",
        "この問題とは関係であると考えます",
        "この問題とは無関係であると考えます",
        "RED",
    ),
    # 4. Question particle vs assertion (文末の「か」)
    MinimalPairCase(
        "modal_ka_question",
        "sentence_final_modal",
        "来月から増税を実施しますか",
        "来月から増税を実施します",
        "来月から増税を実施しますか",
        "RED",
    ),
    MinimalPairCase(
        "modal_ka_hontou",
        "sentence_final_modal",
        "それは本当ですか",
        "それは本当です",
        "それは本当ですか",
        "RED",
    ),
    # 5. Short response words (はい/いいえ, うん/ううん)
    MinimalPairCase(
        "response_hai_iie",
        "response_word",
        "はい、その通りです",
        "いいえ、その通りです",
        "はい、その通りです",
        "RED",
    ),
    MinimalPairCase(
        "response_un_uun",
        "response_word",
        "うん",
        "ううん",
        "うん",
        "RED",
    ),
    # 6. Numeric / unit / year mismatches (13 vs 30, 2x vs 3x, 億 vs 兆)
    MinimalPairCase(
        "num_13_vs_30",
        "number",
        "今回の会議には13人が参加しました",
        "今回の会議には30人が参加しました",
        "今回の会議には13人が参加しました",
        "RED",
    ),
    MinimalPairCase(
        "num_2x_vs_3x",
        "number",
        "補助金は前年比で2倍になりました",
        "補助金は前年比で3倍になりました",
        "補助金は前年比で2倍になりました",
        "RED",
    ),
    MinimalPairCase(
        "num_oku_vs_chou",
        "number_unit",
        "事業規模は10億円の見込みです",
        "事業規模は10兆円の見込みです",
        "事業規模は10億円の見込みです",
        "RED",
    ),
    MinimalPairCase(
        "num_year_2025_2026",
        "number_date",
        "2025年に施行される予定です",
        "2026年に施行される予定です",
        "2025年に施行される予定です",
        "RED",
    ),
    # 7. Phonetically close antonyms (上がる/下がる, 輸出/輸入, 黒字/赤字, 賛成/反対, 以上/以下, 有罪/無罪)
    MinimalPairCase(
        "antonym_agaru_sagaru",
        "antonym",
        "今年の物価は大きく上がりました",
        "今年の物価は大きく下がりました",
        "今年の物価は大きく上がりました",
        "RED",
    ),
    MinimalPairCase(
        "antonym_yushutsu_yunyuu",
        "antonym",
        "半導体の輸出が前年より増えました",
        "半導体の輸入が前年より増えました",
        "半導体の輸出が前年より増えました",
        "RED",
    ),
    MinimalPairCase(
        "antonym_kuroji_akaji",
        "antonym",
        "今期の収支は黒字に転換しました",
        "今期の収支は赤字に転換しました",
        "今期の収支は黒字に転換しました",
        "RED",
    ),
    MinimalPairCase(
        "antonym_sansei_hantai",
        "antonym",
        "法案に賛成する立場をとっています",
        "法案に反対する立場をとっています",
        "法案に賛成する立場をとっています",
        "RED",
    ),
    MinimalPairCase(
        "antonym_ijou_ika",
        "antonym",
        "年収1000万円以上が対象となります",
        "年収1000万円以下が対象となります",
        "年収1000万円以上が対象となります",
        "RED",
    ),
    MinimalPairCase(
        "antonym_muzai_yuzai",
        "antonym",
        "一審では無罪の判決が下されました",
        "一審では有罪の判決が下されました",
        "一審では無罪の判決が下されました",
        "RED",
    ),
    # 8. Kanji homophones with identical reading (MUST NOT pass as GREEN!)
    MinimalPairCase(
        "homophone_kagaku",
        "homophone_kanji",
        "科学的な検証が必要だと述べました",
        "化学的な検証が必要だと述べました",
        "科学的な検証が必要だと述べました",
        "RED",
    ),
    MinimalPairCase(
        "homophone_shounin",
        "homophone_kanji",
        "委員会の承認を得て進めました",
        "委員会の証人を得て進めました",
        "委員会の承認を得て進めました",
        "RED",
    ),
    MinimalPairCase(
        "homophone_shiritsu",
        "homophone_kanji",
        "地元の私立高校への支援を拡充します",
        "地元の市立高校への支援を拡充します",
        "地元の私立高校への支援を拡充します",
        "RED",
    ),
    MinimalPairCase(
        "homophone_koukai",
        "homophone_kanji",
        "当時の判断を公開しています",
        "当時の判断を後悔しています",
        "当時の判断を公開しています",
        "RED",
    ),
    # 9. Inflectional / potential form differences with identical lemma (caught from live test Seg 27!)
    MinimalPairCase(
        "potential_kaemasu_vs_kaimasu",
        "inflection_potential",
        "車買えますよ",
        "車買いますよ",
        "車買いますよ",
        "RED",
    ),
    MinimalPairCase(
        "potential_ikemasu_vs_ikimasu",
        "inflection_potential",
        "明日は現地に行けます",
        "明日は現地に行きます",
        "明日は現地に行けます",
        "RED",
    ),
    # 10. Demonstrative "あの予算案" must NOT be mistaken for a filler!
    MinimalPairCase(
        "demonstrative_ano_vs_kono",
        "demonstrative_not_filler",
        "あの予算案について説明します",
        "この予算案について説明します",
        "あの予算案について説明します",
        "YELLOW",
    ),
    # 11. Katakana loanword vs distinct-lexeme kanji homophones (caught from live Seg #35!)
    MinimalPairCase(
        "katakana_homophone_memory_vs_memori",
        "homophone_katakana_kanji",
        "今だってね目盛りも高いし",
        "今だってねメモリも高いし",
        "今だってねメモリも高いし",
        "YELLOW",
    ),
    MinimalPairCase(
        "katakana_homophone_soft_vs_sofu",
        "homophone_katakana_kanji",
        "祖父と開発しているツールです",
        "ソフト開発しているツールです",
        "ソフト開発しているツールです",
        "YELLOW",
    ),
    MinimalPairCase(
        "katakana_homophone_kawajan",
        "homophone_katakana_kanji",
        "革ジャン先生の5090でございますね",
        "カワジャン先生の5090でございますね",
        "川ジャン先生の5090でございますね",
        "YELLOW",
    ),
    MinimalPairCase(
        "katakana_homophone_naito_vs_night",
        "homophone_katakana_hiragana_polarity",
        "それこそ今アストラとかフェーブルないと仕事できないなと思いますし",
        "それこそ今アストラとかフェーブルナイト仕事できないなと思いますし",
        "それこそ今アストラとかフェーブルナイト仕事できないなと思いますし",
        "RED",
    ),
]

# Whitelisted equivalent pairs (SHOULD remain GREEN to keep human review workload practical)
WHITELIST_GREEN_PAIRS: list[MinimalPairCase] = [
    MinimalPairCase(
        "wl_punct_space",
        "punctuation",
        "本日の議題は、予算案の審議です。",
        "本日の議題は 予算案の審議です",
        "本日の議題は予算案の審議です。",
        "GREEN",
        expected_exact_green=True,
    ),
    MinimalPairCase(
        "wl_filler_haas_omits",
        "filler",
        "予算案について説明します",
        "えー、あのー、予算案について説明します",
        "あの、予算案について説明します",
        "GREEN",
        expected_exact_green=True,
    ),
    MinimalPairCase(
        "wl_nai_kanji_variant",
        "normalized_variant",
        "問題はありません",
        "問題は有りません",
        "問題はありません",
        "GREEN",
        expected_exact_green=True,
    ),
    MinimalPairCase(
        "wl_nai_adj_variant",
        "normalized_variant",
        "異論はないと思います",
        "異論は無いと思います",
        "異論はないと思います",
        "GREEN",
        expected_exact_green=True,
    ),
    MinimalPairCase(
        "wl_dekiru_variant",
        "normalized_variant",
        "対応できる見込みです",
        "対応出来る見込みです",
        "対応できる見込みです",
        "GREEN",
        expected_exact_green=True,
    ),
    MinimalPairCase(
        "wl_subete_variant",
        "normalized_variant",
        "すべての資料を公開します",
        "全ての資料を公開します",
        "すべての資料を公開します",
        "GREEN",
        expected_exact_green=True,
    ),
    MinimalPairCase(
        "wl_kansuji_2bai",
        "number_notation",
        "前年比で2倍になりました",
        "前年比で二倍になりました",
        "前年比で2倍になりました",
        "GREEN",
        expected_exact_green=True,
    ),
    MinimalPairCase(
        "wl_kansuji_10nin",
        "number_notation",
        "会議には10人が出席しました",
        "会議には十人が出席しました",
        "会議には10人が出席しました",
        "GREEN",
        expected_exact_green=True,
    ),
    MinimalPairCase(
        "wl_koto_hiraki",
        "kana_hiraki",
        "重要なことだと認識しています",
        "重要な事だと認識しています",
        "重要なことだと認識しています",
        "GREEN",
        expected_exact_green=True,
    ),
]

_RISK_ORDER = {"GREEN": 0, "YELLOW": 1, "RED": 2}


def run_minimal_pair_benchmark() -> dict[str, Any]:
    critical_results = []
    false_greens = 0
    red_hits = 0

    for case in CRITICAL_MINIMAL_PAIRS:
        texts = {"haas": case.haas, "whisper": case.whisper}
        if case.asr_mode == "3-way":
            texts["sarashina"] = case.sarashina
        res = analyze_segment_risk(texts, asr_mode=case.asr_mode)
        is_false_green = res.pre_merge_risk == "GREEN"
        meets_min = _RISK_ORDER[res.pre_merge_risk] >= _RISK_ORDER[case.expected_min_risk]
        if is_false_green:
            false_greens += 1
        if res.pre_merge_risk == "RED":
            red_hits += 1
        critical_results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "asr_mode": case.asr_mode,
                "actual_risk": res.pre_merge_risk,
                "expected_min_risk": case.expected_min_risk,
                "min_kana_sim": res.min_kana_sim,
                "passed": (not is_false_green) and meets_min,
                "diffs": res.non_whitelist_diffs,
            }
        )

    whitelist_results = []
    wl_green_hits = 0
    for case in WHITELIST_GREEN_PAIRS:
        texts = {"haas": case.haas, "whisper": case.whisper, "sarashina": case.sarashina}
        res = analyze_segment_risk(texts, asr_mode=case.asr_mode)
        passed = res.pre_merge_risk == "GREEN"
        if passed:
            wl_green_hits += 1
        whitelist_results.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "actual_risk": res.pre_merge_risk,
                "passed": passed,
                "diffs": res.non_whitelist_diffs,
            }
        )

    n_crit = len(CRITICAL_MINIMAL_PAIRS)
    n_red_expected = sum(1 for c in CRITICAL_MINIMAL_PAIRS if c.expected_min_risk == "RED")
    red_expected_hits = sum(
        1 for r in critical_results if r["expected_min_risk"] == "RED" and r["actual_risk"] == "RED"
    )
    n_wl = len(WHITELIST_GREEN_PAIRS)
    total_cases = n_crit + n_wl
    flagged_total = sum(1 for r in critical_results + whitelist_results if r["actual_risk"] != "GREEN")

    return {
        "summary": {
            "critical_total": n_crit,
            "false_green_count": false_greens,
            "false_green_rate": round(false_greens / max(1, n_crit), 4),
            "critical_red_recall": round(red_expected_hits / max(1, n_red_expected), 4),
            "whitelist_total": n_wl,
            "whitelist_green_precision": round(wl_green_hits / max(1, n_wl), 4),
            "overall_flagged_ratio_on_bench": round(flagged_total / max(1, total_cases), 4),
        },
        "critical_results": critical_results,
        "whitelist_results": whitelist_results,
    }


if __name__ == "__main__":
    report = run_minimal_pair_benchmark()
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    failures = [
        r for r in report["critical_results"] + report["whitelist_results"] if not r["passed"]
    ]
    if failures:
        print("\nFAILED CASES:")
        print(json.dumps(failures, ensure_ascii=False, indent=2))
        sys.exit(1)
    print("\nALL MINIMAL-PAIR AND WHITELIST BENCHMARKS PASSED (False-Green Rate = 0.0%)")
