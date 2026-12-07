from __future__ import annotations

"""
BC-250 Haas vs Reference FP16 Haas comparison utility (Design Spec v2.1 Section 7 DoD #4).

Compares two verbose_json outputs (e.g., BC-250 RDNA2 runtime vs official NVIDIA FP16 reference)
on:
  - Character Error Rate (CER) on raw text and katakana reading
  - Segment count & start/end timestamp drift (mean, p95, max ms)
  - Word count & aligned word timestamp drift (mean, p95, max ms)
"""

import argparse
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
from rapidfuzz.distance import Levenshtein

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.asr_adapters import _parse_haas_verbose_json  # noqa: E402
from app.services.jp_nlp import reading_string  # noqa: E402


def compare_haas_outputs(ref_payload: dict[str, Any], target_payload: dict[str, Any]) -> dict[str, Any]:
    ref_segs, ref_words = _parse_haas_verbose_json(ref_payload)
    tgt_segs, tgt_words = _parse_haas_verbose_json(target_payload)

    ref_text = str(ref_payload.get("text") or "".join(s.text for s in ref_segs)).strip()
    tgt_text = str(target_payload.get("text") or "".join(s.text for s in tgt_segs)).strip()

    cer = Levenshtein.distance(ref_text, tgt_text) / max(1, len(ref_text))
    ref_kana = reading_string(ref_text)
    tgt_kana = reading_string(tgt_text)
    kana_cer = Levenshtein.distance(ref_kana, tgt_kana) / max(1, len(ref_kana))

    # Align word sequences to measure start/end timestamp drift on matched words
    ref_w_strs = [w.word for w in ref_words]
    tgt_w_strs = [w.word for w in tgt_words]
    sm = SequenceMatcher(None, ref_w_strs, tgt_w_strs, autojunk=False)
    start_drifts_ms: list[float] = []
    end_drifts_ms: list[float] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                rw = ref_words[i1 + k]
                tw = tgt_words[j1 + k]
                start_drifts_ms.append(abs(tw.start - rw.start) * 1000.0)
                end_drifts_ms.append(abs(tw.end - rw.end) * 1000.0)

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"count": 0, "mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        arr = np.array(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean_ms": round(float(np.mean(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "max_ms": round(float(np.max(arr)), 2),
        }

    return {
        "ref_segment_count": len(ref_segs),
        "target_segment_count": len(tgt_segs),
        "ref_word_count": len(ref_words),
        "target_word_count": len(tgt_words),
        "text_cer": round(cer, 4),
        "kana_cer": round(kana_cer, 4),
        "matched_word_start_drift": _stats(start_drifts_ms),
        "matched_word_end_drift": _stats(end_drifts_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare BC-250 Haas verbose_json against reference FP16 output")
    parser.add_argument("--ref", required=True, help="Reference FP16 verbose_json file")
    parser.add_argument("--target", required=True, help="Target (BC-250) verbose_json file")
    args = parser.parse_args()

    ref_data = json.loads(Path(args.ref).read_text(encoding="utf-8"))
    tgt_data = json.loads(Path(args.target).read_text(encoding="utf-8"))
    report = compare_haas_outputs(ref_data, tgt_data)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
