from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from rapidfuzz.distance import Levenshtein

from app.adapters.base import SegmentTimestamp, WordTimestamp
from app.services.jp_nlp import reading_string, tokenize_jp
from app.services.media import compute_rms_dbfs


@dataclass
class ChunkTranscript:
    chunk_index: int
    core_start_sec: float
    core_end_sec: float
    padded_start_sec: float
    padded_end_sec: float
    text: str


@dataclass
class AlignedSegment:
    seq_index: int
    start_sec: float
    end_sec: float
    haas_text: str
    whisper_text: str
    sarashina_text: str
    haas_words: list[dict[str, Any]] = field(default_factory=list)
    anomaly_type: str = "none"  # "none" | "phantom_suspect" | "anchor_omission_suspect"
    gap_sec: float | None = None
    gap_rms_dbfs: float | None = None
    speaker_role: str | None = None
    speaker_name: str | None = None
    initial_verified_turns: list[dict[str, Any]] = field(default_factory=list)


def _strip_for_align(text: str) -> tuple[str, list[int]]:
    """
    Build punctuation/filler-stripped comparison string plus mapping from each stripped
    char index back to original string char index.
    """
    tokens = tokenize_jp(text, normalize_numbers=False)
    # Wait: normalize_numbers=False preserves exact char indices into original text!
    chars: list[str] = []
    idx_map: list[int] = []
    for tok in tokens:
        if tok.is_punct or tok.is_filler:
            continue
        for offset, ch in enumerate(tok.surface):
            chars.append(ch)
            idx_map.append(tok.begin + offset)
    return "".join(chars), idx_map


def stitch_overlapped_chunks(chunks: list[ChunkTranscript], max_overlap_chars: int = 80) -> str:
    """
    Seamlessly merge adjacent overlapped chunk transcripts using longest-common-substring
    matching near the boundary so overlap audio is not duplicated.
    """
    if not chunks:
        return ""
    ordered = sorted(chunks, key=lambda c: c.chunk_index)
    merged = ordered[0].text.strip()

    for nxt in ordered[1:]:
        nxt_text = nxt.text.strip()
        if not nxt_text:
            continue
        if not merged:
            merged = nxt_text
            continue

        tail_len = min(len(merged), max_overlap_chars)
        head_len = min(len(nxt_text), max_overlap_chars)
        tail = merged[-tail_len:]
        head = nxt_text[:head_len]

        matcher = SequenceMatcher(None, tail, head, autojunk=False)
        match = matcher.find_longest_match(0, len(tail), 0, len(head))

        # Require a meaningful overlap near the boundary (tail end & head start)
        if match.size >= 4 and (len(tail) - (match.a + match.size) <= 15) and (match.b <= 15):
            cut_prev = len(merged) - len(tail) + match.a
            merged = merged[:cut_prev] + nxt_text[match.b :]
        else:
            # Fallback: reading-level overlap check when kanji differs at seam
            tail_read = reading_string(tail)
            head_read = reading_string(head)
            rm = SequenceMatcher(None, tail_read, head_read, autojunk=False).find_longest_match(
                0, len(tail_read), 0, len(head_read)
            )
            if rm.size >= 6 and (len(tail_read) - (rm.a + rm.size) <= 20) and (rm.b <= 20):
                # Estimate proportion of head consumed
                frac = (rm.b + rm.size) / max(1, len(head_read))
                est_cut = min(len(head), max(1, int(round(len(head) * frac))))
                merged = merged + nxt_text[est_cut:]
            else:
                merged = merged + nxt_text

    return merged


def _align_target_to_haas_segments(
    haas_segments: list[SegmentTimestamp],
    target_text: str,
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Align a single model's text (`target_text`) against a list of Haas anchor segments
    within a time-constrained window.

    Returns:
      - projected_texts: list of strings aligned 1:1 to haas_segments
      - insertions: list of long unmatched target insertions occurring at segment gaps
        (candidates for phantom_suspect or anchor_omission_suspect)
    """
    n_segs = len(haas_segments)
    if n_segs == 0:
        if target_text.strip():
            return [], [{"gap_index": 0, "text": target_text.strip(), "start_sec": 0.0, "end_sec": 0.0}]
        return [], []

    if not target_text.strip():
        return [""] * n_segs, []

    # Build concatenated anchor string with per-char segment ownership
    anchor_chars: list[str] = []
    char_to_seg: list[int] = []
    for seg_i, seg in enumerate(haas_segments):
        stripped, _ = _strip_for_align(seg.text)
        for ch in stripped:
            anchor_chars.append(ch)
            char_to_seg.append(seg_i)
    anchor_str = "".join(anchor_chars)

    target_stripped, target_orig_map = _strip_for_align(target_text)
    if not anchor_str:
        return [""] * n_segs, [
            {
                "gap_index": 0,
                "text": target_text.strip(),
                "start_sec": haas_segments[0].start,
                "end_sec": haas_segments[-1].end,
            }
        ]
    if not target_stripped:
        return [""] * n_segs, []

    # Align on katakana-ish / stripped surface via SequenceMatcher opcodes
    # Also use reading fallback if surface match ratio is very low
    matcher = SequenceMatcher(None, anchor_str, target_stripped, autojunk=False)
    opcodes = matcher.get_opcodes()

    # Map each target_stripped index -> owning segment index (or -1 for gap insertion)
    seg_char_ranges: list[list[int]] = [[] for _ in range(n_segs)]
    gap_insertions: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in opcodes:
        if j1 == j2:
            continue

        orig_start = target_orig_map[j1]
        orig_end = target_orig_map[j2 - 1] + 1

        if tag in ("equal", "replace"):
            # Distribute target slice proportionally across spanned anchor segments
            spanned_segs = sorted(set(char_to_seg[i1:i2]))
            if len(spanned_segs) == 1:
                seg_char_ranges[spanned_segs[0]].extend([orig_start, orig_end])
            else:
                # Split target span across spanned segments proportionally to anchor lengths
                seg_counts: list[tuple[int, int]] = []
                for s_idx in spanned_segs:
                    cnt = sum(1 for k in range(i1, i2) if char_to_seg[k] == s_idx)
                    seg_counts.append((s_idx, cnt))
                total_cnt = max(1, sum(c for _, c in seg_counts))
                cursor = j1
                for idx_pos, (s_idx, cnt) in enumerate(seg_counts):
                    if idx_pos == len(seg_counts) - 1:
                        next_cursor = j2
                    else:
                        step = int(round((j2 - j1) * (cnt / total_cnt)))
                        next_cursor = min(j2, max(cursor, cursor + step))
                    if next_cursor > cursor:
                        os_i = target_orig_map[cursor]
                        oe_i = target_orig_map[next_cursor - 1] + 1
                        seg_char_ranges[s_idx].extend([os_i, oe_i])
                    cursor = next_cursor
        elif tag == "insert":
            inserted_stripped_len = j2 - j1
            inserted_orig = target_text[orig_start:orig_end].strip()

            # Check if insertion occurs cleanly between two segments (or before first / after last)
            at_boundary = (
                i1 == 0
                or i1 == len(anchor_str)
                or char_to_seg[i1 - 1] != char_to_seg[i1]
            )
            if at_boundary and inserted_stripped_len >= 5:
                gap_idx = 0 if i1 == 0 else (n_segs if i1 == len(anchor_str) else char_to_seg[i1])
                gap_start = 0.0 if gap_idx == 0 else haas_segments[gap_idx - 1].end
                gap_end = (
                    haas_segments[0].start
                    if gap_idx == 0
                    else (
                        haas_segments[-1].end
                        if gap_idx == n_segs
                        else haas_segments[gap_idx].start
                    )
                )
                gap_insertions.append(
                    {
                        "gap_index": gap_idx,
                        "text": inserted_orig,
                        "start_sec": gap_start,
                        "end_sec": max(gap_start, gap_end),
                    }
                )
            else:
                # Inline insertion inside a segment -> attach to owning segment
                owner = char_to_seg[min(i1, len(anchor_str) - 1)]
                seg_char_ranges[owner].extend([orig_start, orig_end])

    projected: list[str] = []
    for s_idx in range(n_segs):
        bounds = seg_char_ranges[s_idx]
        if not bounds:
            projected.append("")
        else:
            lo = min(bounds)
            hi = max(bounds)
            # Extend hi across immediately trailing punctuation so sentences look natural
            while hi < len(target_text) and target_text[hi] in "。、！？!?」』）)":
                hi += 1
            projected.append(target_text[lo:hi].strip())

    return projected, gap_insertions


def _align_chunk_constrained(
    haas_segments: list[SegmentTimestamp],
    model_chunks: list[ChunkTranscript],
) -> tuple[list[str], list[dict[str, Any]]]:
    """
    Align a model's transcripts against Haas segments using chunk time bounds as constraints
    to prevent global drift across long audio.
    """
    n_segs = len(haas_segments)
    if not model_chunks:
        return [""] * n_segs, []

    if len(model_chunks) == 1:
        return _align_target_to_haas_segments(haas_segments, model_chunks[0].text)

    # Multi-chunk constrained alignment:
    # Stitch full text only within groups or align each chunk to Haas segments inside its core window.
    # To avoid seam truncation at chunk borders, we assign each Haas segment to the chunk whose
    # core [core_start_sec, core_end_sec] contains the segment midpoint, then align chunk text to
    # the segments overlapping [padded_start_sec, padded_end_sec] and keep only core-owned outputs.
    projected = [""] * n_segs
    all_insertions: list[dict[str, Any]] = []

    ordered_chunks = sorted(model_chunks, key=lambda c: c.chunk_index)
    for chunk in ordered_chunks:
        window_indices = [
            idx
            for idx, seg in enumerate(haas_segments)
            if seg.end >= chunk.padded_start_sec - 0.5 and seg.start <= chunk.padded_end_sec + 0.5
        ]
        if not window_indices:
            if chunk.text.strip():
                all_insertions.append(
                    {
                        "gap_index": 0,
                        "text": chunk.text.strip(),
                        "start_sec": chunk.core_start_sec,
                        "end_sec": chunk.core_end_sec,
                    }
                )
            continue

        window_segs = [haas_segments[i] for i in window_indices]
        local_proj, local_ins = _align_target_to_haas_segments(window_segs, chunk.text)

        for local_i, global_i in enumerate(window_indices):
            seg = haas_segments[global_i]
            mid = (seg.start + seg.end) / 2.0
            in_core = (chunk.core_start_sec - 1e-3 <= mid <= chunk.core_end_sec + 1e-3) or (
                chunk.chunk_index == ordered_chunks[-1].chunk_index and mid >= chunk.core_start_sec
            )
            if in_core and (not projected[global_i] or len(local_proj[local_i]) > len(projected[global_i])):
                projected[global_i] = local_proj[local_i]

        for ins in local_ins:
            mid = (ins["start_sec"] + ins["end_sec"]) / 2.0
            is_last = chunk.chunk_index == ordered_chunks[-1].chunk_index
            in_core_ins = (
                (chunk.core_start_sec - 1e-3 <= mid <= chunk.core_end_sec + 1e-3)
                if is_last
                else (chunk.core_start_sec - 1e-3 <= mid < chunk.core_end_sec)
            )
            if in_core_ins:
                # Translate local gap_index to global segment gap index
                l_gap = ins["gap_index"]
                g_gap = window_indices[0] if l_gap == 0 else (
                    window_indices[-1] + 1 if l_gap >= len(window_indices) else window_indices[l_gap]
                )
                # Deduplicate identical/near-identical insertions at the same boundary gap
                duplicate = any(
                    abs(int(prev["gap_index"]) - g_gap) <= 1
                    and _kana_similarity(prev["text"], ins["text"]) >= 0.80
                    for prev in all_insertions
                )
                if not duplicate:
                    all_insertions.append(
                        {
                            "gap_index": g_gap,
                            "text": ins["text"],
                            "start_sec": ins["start_sec"],
                            "end_sec": ins["end_sec"],
                        }
                    )

    return projected, all_insertions


def _kana_similarity(a: str, b: str) -> float:
    ra = reading_string(a)
    rb = reading_string(b)
    if not ra and not rb:
        return 1.0
    if not ra or not rb:
        return 0.0
    return float(Levenshtein.normalized_similarity(ra, rb))


def _extract_initial_speaker_info(
    seg: SegmentTimestamp,
) -> tuple[str | None, str | None, list[dict[str, Any]]]:
    """
    Extract initial (unverified) speaker metadata & optional multi-speaker turns
    from a diarized anchor segment (e.g. WhisperX + pyannote).
    """
    words_with_spk = [w for w in seg.words if w.speaker]
    if words_with_spk:
        # Group consecutive words by speaker
        raw_runs: list[list[Any]] = []
        for w in seg.words:
            spk = w.speaker or seg.speaker
            if not spk:
                continue
            if raw_runs and raw_runs[-1][0] == spk:
                raw_runs[-1][1].append(w.word)
            else:
                raw_runs.append([spk, [w.word]])

        # Smooth tiny 1-token flicker sandwiched between identical speakers (A -> 1char B -> A)
        if len(raw_runs) >= 3:
            smoothed: list[list[Any]] = []
            for idx, run in enumerate(raw_runs):
                if (
                    0 < idx < len(raw_runs) - 1
                    and len("".join(run[1])) <= 2
                    and smoothed
                    and smoothed[-1][0] == raw_runs[idx + 1][0]
                ):
                    smoothed[-1][1].extend(run[1])
                elif smoothed and smoothed[-1][0] == run[0]:
                    smoothed[-1][1].extend(run[1])
                else:
                    smoothed.append([run[0], list(run[1])])
            raw_runs = smoothed

        if len(raw_runs) == 1:
            spk = raw_runs[0][0]
            return (
                "speaker",
                spk,
                [{"speaker_role": "speaker", "speaker_name": spk, "text": seg.text}],
            )
        if len(raw_runs) > 1:
            turns = [
                {
                    "speaker_role": "speaker",
                    "speaker_name": spk,
                    "text": "".join(toks).strip(),
                }
                for spk, toks in raw_runs
                if "".join(toks).strip()
            ]
            unique_names: list[str] = []
            for t in turns:
                if t["speaker_name"] not in unique_names:
                    unique_names.append(t["speaker_name"])
            if len(unique_names) == 1:
                return (
                    "speaker",
                    unique_names[0],
                    [{"speaker_role": "speaker", "speaker_name": unique_names[0], "text": seg.text}],
                )
            return "multi_speaker", " / ".join(unique_names), turns

    if seg.speaker:
        return (
            "speaker",
            seg.speaker,
            [{"speaker_role": "speaker", "speaker_name": seg.speaker, "text": seg.text}],
        )
    return None, None, []


def align_multi_way(
    *,
    anchor_slot: str,  # "whisper" (WhisperX) | "haas"
    anchor_segments: list[SegmentTimestamp],
    other_chunks_by_slot: dict[str, list[ChunkTranscript]],
    master_wav_path: str | Path | None = None,
    duration_sec: float | None = None,
) -> list[AlignedSegment]:
    """
    Anchor-agnostic 3-way aligner.
    Supports either WhisperX (`anchor_slot="whisper"`, recommended with diarization)
    or Haas (`anchor_slot="haas"`, fallback) as the segment/word timestamp anchor.
    """
    all_slots = ("haas", "whisper", "sarashina")
    other_slots = [s for s in all_slots if s != anchor_slot]

    proj_by_slot: dict[str, list[str]] = {}
    ins_by_slot: dict[str, list[dict[str, Any]]] = {}
    for slot in other_slots:
        p, ins = _align_chunk_constrained(anchor_segments, other_chunks_by_slot.get(slot, []))
        proj_by_slot[slot] = p
        ins_by_slot[slot] = ins

    def _measure_gap(start_s: float, end_s: float) -> tuple[float, float | None]:
        g_end = max(start_s, end_s)
        if g_end <= start_s and duration_sec:
            g_end = min(duration_sec, start_s + 1.0)
        gap_sec = round(max(0.0, g_end - start_s), 3)
        rms = None
        if master_wav_path and g_end > start_s + 0.05:
            try:
                rms = compute_rms_dbfs(master_wav_path, start_s, g_end)
            except Exception:
                rms = None
        return gap_sec, rms

    # Pair insertions across the 2 non-anchor slots to separate anchor omission vs single phantom
    slot_a, slot_b = other_slots[0], other_slots[1]
    ins_a = ins_by_slot.get(slot_a, [])
    ins_b = ins_by_slot.get(slot_b, [])
    anomalies_by_gap: dict[int, list[AlignedSegment]] = {}
    used_b: set[int] = set()

    def _make_gap_seg(
        start_s: float, end_s: float, texts: dict[str, str], anomaly_type: str
    ) -> AlignedSegment:
        gap_sec, gap_rms = _measure_gap(start_s, end_s)
        return AlignedSegment(
            seq_index=0,
            start_sec=start_s,
            end_sec=end_s,
            haas_text=texts.get("haas", ""),
            whisper_text=texts.get("whisper", ""),
            sarashina_text=texts.get("sarashina", ""),
            haas_words=[],
            anomaly_type=anomaly_type,
            gap_sec=gap_sec,
            gap_rms_dbfs=gap_rms,
        )

    for a_item in ins_a:
        g_idx = int(a_item["gap_index"])
        matched_b_idx: int | None = None
        for b_i, b_item in enumerate(ins_b):
            if b_i in used_b:
                continue
            if int(b_item["gap_index"]) == g_idx:
                matched_b_idx = b_i
                break
        if matched_b_idx is None:
            for b_i, b_item in enumerate(ins_b):
                if b_i in used_b:
                    continue
                if abs(int(b_item["gap_index"]) - g_idx) <= 1:
                    if _kana_similarity(a_item["text"], b_item["text"]) >= 0.70:
                        matched_b_idx = b_i
                        break

        if matched_b_idx is not None:
            used_b.add(matched_b_idx)
            seg = _make_gap_seg(
                float(a_item["start_sec"]),
                float(a_item["end_sec"]),
                {slot_a: a_item["text"], slot_b: ins_b[matched_b_idx]["text"]},
                "anchor_omission_suspect",
            )
        else:
            seg = _make_gap_seg(
                float(a_item["start_sec"]),
                float(a_item["end_sec"]),
                {slot_a: a_item["text"]},
                "phantom_suspect",
            )
        anomalies_by_gap.setdefault(g_idx, []).append(seg)

    for b_i, b_item in enumerate(ins_b):
        if b_i in used_b:
            continue
        g_idx = int(b_item["gap_index"])
        seg = _make_gap_seg(
            float(b_item["start_sec"]),
            float(b_item["end_sec"]),
            {slot_b: b_item["text"]},
            "phantom_suspect",
        )
        anomalies_by_gap.setdefault(g_idx, []).append(seg)

    # Assemble interleaved segments
    result: list[AlignedSegment] = []
    for idx, a_seg in enumerate(anchor_segments):
        if idx in anomalies_by_gap:
            result.extend(anomalies_by_gap[idx])

        slot_texts = {
            anchor_slot: a_seg.text,
            slot_a: proj_by_slot[slot_a][idx],
            slot_b: proj_by_slot[slot_b][idx],
        }
        anomaly = "none"
        gap_sec = None
        gap_rms = None
        if not reading_string(a_seg.text) and (
            reading_string(slot_texts[slot_a]) or reading_string(slot_texts[slot_b])
        ):
            gap_sec, gap_rms = _measure_gap(a_seg.start, a_seg.end)
            if (
                reading_string(slot_texts[slot_a])
                and reading_string(slot_texts[slot_b])
                and _kana_similarity(slot_texts[slot_a], slot_texts[slot_b]) >= 0.70
            ):
                anomaly = "anchor_omission_suspect"
            else:
                anomaly = "phantom_suspect"

        spk_role, spk_name, init_turns = _extract_initial_speaker_info(a_seg)
        result.append(
            AlignedSegment(
                seq_index=0,
                start_sec=a_seg.start,
                end_sec=a_seg.end,
                haas_text=slot_texts["haas"],
                whisper_text=slot_texts["whisper"],
                sarashina_text=slot_texts["sarashina"],
                haas_words=[w.model_dump() for w in a_seg.words],
                anomaly_type=anomaly,
                gap_sec=gap_sec,
                gap_rms_dbfs=gap_rms,
                speaker_role=spk_role,
                speaker_name=spk_name,
                initial_verified_turns=init_turns,
            )
        )

    trailing_gap = len(anchor_segments)
    if trailing_gap in anomalies_by_gap:
        result.extend(anomalies_by_gap[trailing_gap])

    for seq_i, seg in enumerate(result):
        seg.seq_index = seq_i
    return result


def align_three_way(
    haas_segments: list[SegmentTimestamp],
    whisper_chunks: list[ChunkTranscript] | None = None,
    sarashina_chunks: list[ChunkTranscript] | None = None,
    master_wav_path: str | Path | None = None,
    duration_sec: float | None = None,
) -> list[AlignedSegment]:
    """Backwards-compatible wrapper using Haas as the timestamp anchor."""
    return align_multi_way(
        anchor_slot="haas",
        anchor_segments=haas_segments,
        other_chunks_by_slot={
            "whisper": whisper_chunks or [],
            "sarashina": sarashina_chunks or [],
        },
        master_wav_path=master_wav_path,
        duration_sec=duration_sec,
    )
