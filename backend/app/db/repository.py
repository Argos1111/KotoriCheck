from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from app.db.schema import SCHEMA_SQL


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_interval_coverage(
    target_start: float,
    target_end: float,
    played_intervals: list[tuple[float, float]],
) -> float:
    """Compute fraction [0.0, 1.0] of [target_start, target_end] covered by union of played intervals."""
    duration = max(0.0, target_end - target_start)
    if duration <= 1e-6:
        return 1.0 if played_intervals else 0.0

    clipped: list[tuple[float, float]] = []
    for s, e in played_intervals:
        cs = max(target_start, min(s, e))
        ce = min(target_end, max(s, e))
        if ce > cs:
            clipped.append((cs, ce))

    if not clipped:
        return 0.0

    clipped.sort(key=lambda x: x[0])
    merged: list[list[float]] = [[clipped[0][0], clipped[0][1]]]
    for s, e in clipped[1:]:
        if s <= merged[-1][1] + 1e-3:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    covered = sum(e - s for s, e in merged)
    return min(1.0, covered / duration)


class Repository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA_SQL)
            # Non-destructive migration for existing SQLite databases created before verified_turns_json
            cur = await db.execute("PRAGMA table_info(segments)")
            cols = {row[1] for row in await cur.fetchall()}
            if "verified_turns_json" not in cols:
                await db.execute(
                    "ALTER TABLE segments ADD COLUMN verified_turns_json TEXT NOT NULL DEFAULT '[]'"
                )
            await db.commit()

    async def _connect(self) -> aiosqlite.Connection:
        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    # --- Projects ---

    async def create_project(
        self,
        title: str,
        sensitivity_profile: str,
        asr_mode: str,
        uttered_date: str | None,
        source_media_path: str,
        normalized_wav_path: str,
        compressed_audio_path: str | None,
        duration_sec: float,
        policy_decision: dict[str, Any] | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        pid = project_id or f"proj_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT INTO projects (
                    id, title, sensitivity_profile, asr_mode, uttered_date,
                    source_media_path, normalized_wav_path, compressed_audio_path,
                    duration_sec, status, policy_decision_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pid,
                    title,
                    sensitivity_profile,
                    asr_mode,
                    uttered_date,
                    source_media_path,
                    normalized_wav_path,
                    compressed_audio_path,
                    duration_sec,
                    "created",
                    json.dumps(policy_decision or {}, ensure_ascii=False),
                    now,
                ),
            )
            await conn.commit()
        finally:
            await conn.close()
        proj = await self.get_project(pid)
        assert proj is not None
        return proj

    async def get_project(self, project_id: str) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM projects WHERE id = ?", (project_id,))
            row = await cur.fetchone()
            if not row:
                return None
            d = dict(row)
            d["policy_decision"] = json.loads(d.pop("policy_decision_json") or "{}")
            return d
        finally:
            await conn.close()

    async def list_projects(self) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM projects ORDER BY created_at DESC")
            rows = await cur.fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["policy_decision"] = json.loads(d.pop("policy_decision_json") or "{}")
                out.append(d)
            return out
        finally:
            await conn.close()

    async def update_project_status(self, project_id: str, status: str) -> None:
        conn = await self._connect()
        try:
            await conn.execute("UPDATE projects SET status = ? WHERE id = ?", (status, project_id))
            await conn.commit()
        finally:
            await conn.close()

    # --- Raw API Runs (Audit Trail) ---

    async def log_raw_api_run(
        self,
        project_id: str,
        stage: str,
        provider_id: str,
        model_name: str,
        request_meta: dict[str, Any],
        raw_response: Any,
        latency_ms: int,
        model_fingerprint: str | None = None,
    ) -> str:
        run_id = f"run_{uuid.uuid4().hex[:12]}"
        raw_str = (
            raw_response
            if isinstance(raw_response, str)
            else json.dumps(raw_response, ensure_ascii=False)
        )
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT INTO raw_api_runs (
                    id, project_id, stage, provider_id, model_name,
                    model_fingerprint, request_meta_json, raw_response_json,
                    latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    project_id,
                    stage,
                    provider_id,
                    model_name,
                    model_fingerprint,
                    json.dumps(request_meta, ensure_ascii=False),
                    raw_str,
                    latency_ms,
                    utc_now_iso(),
                ),
            )
            await conn.commit()
        finally:
            await conn.close()
        return run_id

    async def list_raw_api_runs(self, project_id: str) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM raw_api_runs WHERE project_id = ? ORDER BY created_at ASC",
                (project_id,),
            )
            rows = await cur.fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["request_meta"] = json.loads(d.pop("request_meta_json") or "{}")
                out.append(d)
            return out
        finally:
            await conn.close()

    # --- Segments ---

    async def replace_segments(self, project_id: str, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            await conn.execute("DELETE FROM segments WHERE project_id = ?", (project_id,))
            for seg in segments:
                seg_id = seg.get("id") or f"seg_{uuid.uuid4().hex[:12]}"
                seg["id"] = seg_id
                await conn.execute(
                    """
                    INSERT INTO segments (
                        id, project_id, seq_index, start_sec, end_sec,
                        haas_text, whisper_text, sarashina_text, haas_words_json,
                        anomaly_type, gap_sec, gap_rms_dbfs,
                        min_kana_sim, max_kana_sim, pre_merge_risk, post_merge_risk,
                        non_whitelist_diffs_json, diff_slots_json,
                        grounded_text, source_attribution_json,
                        has_llm_inference, llm_inferences_json,
                        speaker_role, speaker_name, speaker_verified,
                        human_status, final_verified_text, verified_turns_json, verified_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seg_id,
                        project_id,
                        seg["seq_index"],
                        seg["start_sec"],
                        seg["end_sec"],
                        seg.get("haas_text", ""),
                        seg.get("whisper_text", ""),
                        seg.get("sarashina_text", ""),
                        json.dumps(seg.get("haas_words", []), ensure_ascii=False),
                        seg.get("anomaly_type", "none"),
                        seg.get("gap_sec"),
                        seg.get("gap_rms_dbfs"),
                        seg.get("min_kana_sim", 1.0),
                        seg.get("max_kana_sim", 1.0),
                        seg.get("pre_merge_risk", "GREEN"),
                        seg.get("post_merge_risk", seg.get("pre_merge_risk", "GREEN")),
                        json.dumps(seg.get("non_whitelist_diffs", []), ensure_ascii=False),
                        json.dumps(seg.get("diff_slots", []), ensure_ascii=False),
                        seg.get("grounded_text", ""),
                        json.dumps(seg.get("source_attribution", []), ensure_ascii=False),
                        int(bool(seg.get("has_llm_inference", False))),
                        json.dumps(seg.get("llm_inferences", []), ensure_ascii=False),
                        seg.get("speaker_role"),
                        seg.get("speaker_name"),
                        int(bool(seg.get("speaker_verified", False))),
                        seg.get("human_status", "unverified"),
                        seg.get("final_verified_text"),
                        json.dumps(seg.get("verified_turns", []), ensure_ascii=False),
                        seg.get("verified_at"),
                    ),
                )
            await conn.commit()
        finally:
            await conn.close()
        return await self.list_segments(project_id)

    def _hydrate_segment(self, row: aiosqlite.Row) -> dict[str, Any]:
        d = dict(row)
        d["haas_words"] = json.loads(d.pop("haas_words_json") or "[]")
        d["non_whitelist_diffs"] = json.loads(d.pop("non_whitelist_diffs_json") or "[]")
        d["diff_slots"] = json.loads(d.pop("diff_slots_json") or "[]")
        d["source_attribution"] = json.loads(d.pop("source_attribution_json") or "[]")
        d["llm_inferences"] = json.loads(d.pop("llm_inferences_json") or "[]")
        d["verified_turns"] = json.loads(d.pop("verified_turns_json", "[]") or "[]")
        d["has_llm_inference"] = bool(d["has_llm_inference"])
        d["speaker_verified"] = bool(d["speaker_verified"])
        return d

    async def list_segments(self, project_id: str) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM segments WHERE project_id = ? ORDER BY seq_index ASC",
                (project_id,),
            )
            rows = await cur.fetchall()
            return [self._hydrate_segment(r) for r in rows]
        finally:
            await conn.close()

    async def get_segment(self, segment_id: str) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM segments WHERE id = ?", (segment_id,))
            row = await cur.fetchone()
            return self._hydrate_segment(row) if row else None
        finally:
            await conn.close()

    async def _sync_unverified_single_turn(
        self,
        conn: aiosqlite.Connection,
        segment_id: str,
        grounded_text: str,
    ) -> None:
        """
        Keep pre-seeded Pass 1 single-turn draft text in sync with updated grounded_text
        for unverified segments (preserving speaker_name/role). Never alters human-verified
        or rejected segments, nor multi-speaker splits.
        """
        cur = await conn.execute(
            "SELECT human_status, verified_turns_json FROM segments WHERE id = ?",
            (segment_id,),
        )
        row = await cur.fetchone()
        if not row or row["human_status"] != "unverified":
            return
        turns = json.loads(row["verified_turns_json"] or "[]")
        if isinstance(turns, list) and len(turns) == 1 and isinstance(turns[0], dict):
            if turns[0].get("text") != grounded_text:
                turns[0]["text"] = grounded_text
                await conn.execute(
                    "UPDATE segments SET verified_turns_json = ? WHERE id = ?",
                    (json.dumps(turns, ensure_ascii=False), segment_id),
                )

    async def update_segment_stage1_analysis(
        self,
        *,
        segment_id: str,
        min_kana_sim: float,
        max_kana_sim: float,
        pre_merge_risk: str,
        post_merge_risk: str,
        non_whitelist_diffs: list[dict[str, Any]],
        diff_slots: list[dict[str, Any]],
        grounded_text: str,
        source_attribution: list[dict[str, Any]],
    ) -> dict[str, Any]:
        conn = await self._connect()
        try:
            await conn.execute(
                """
                UPDATE segments
                SET min_kana_sim = ?,
                    max_kana_sim = ?,
                    pre_merge_risk = ?,
                    post_merge_risk = ?,
                    non_whitelist_diffs_json = ?,
                    diff_slots_json = ?,
                    grounded_text = ?,
                    source_attribution_json = ?
                WHERE id = ?
                """,
                (
                    min_kana_sim,
                    max_kana_sim,
                    pre_merge_risk,
                    post_merge_risk,
                    json.dumps(non_whitelist_diffs, ensure_ascii=False),
                    json.dumps(diff_slots, ensure_ascii=False),
                    grounded_text,
                    json.dumps(source_attribution, ensure_ascii=False),
                    segment_id,
                ),
            )
            await self._sync_unverified_single_turn(conn, segment_id, grounded_text)
            await conn.commit()
        finally:
            await conn.close()
        seg = await self.get_segment(segment_id)
        assert seg is not None
        return seg

    async def update_segment_merge(
        self,
        *,
        segment_id: str,
        grounded_text: str,
        source_attribution: list[dict[str, Any]],
        has_llm_inference: bool,
        llm_inferences: list[dict[str, Any]],
        post_merge_risk: str,
    ) -> dict[str, Any]:
        conn = await self._connect()
        try:
            await conn.execute(
                """
                UPDATE segments
                SET grounded_text = ?,
                    source_attribution_json = ?,
                    has_llm_inference = ?,
                    llm_inferences_json = ?,
                    post_merge_risk = ?
                WHERE id = ?
                """,
                (
                    grounded_text,
                    json.dumps(source_attribution, ensure_ascii=False),
                    int(bool(has_llm_inference)),
                    json.dumps(llm_inferences, ensure_ascii=False),
                    post_merge_risk,
                    segment_id,
                ),
            )
            await self._sync_unverified_single_turn(conn, segment_id, grounded_text)
            await conn.commit()
        finally:
            await conn.close()
        seg = await self.get_segment(segment_id)
        assert seg is not None
        return seg

    # --- Pass 2 Runs ---

    async def save_pass2_run(
        self,
        *,
        segment_id: str,
        padded_start_sec: float,
        padded_end_sec: float,
        clip_wav_path: str,
        denoise_applied: bool,
        target_candidates: list[str],
        distractor_term: str | None,
        baseline_results: dict[str, Any],
        hinted_results: dict[str, Any],
        distractor_results: dict[str, Any],
        eval_status: str,
    ) -> dict[str, Any]:
        run_id = f"p2_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT INTO pass2_runs (
                    id, segment_id, padded_start_sec, padded_end_sec, clip_wav_path,
                    denoise_applied, target_candidates_json, distractor_term,
                    baseline_results_json, hinted_results_json, distractor_results_json,
                    eval_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    segment_id,
                    padded_start_sec,
                    padded_end_sec,
                    clip_wav_path,
                    int(bool(denoise_applied)),
                    json.dumps(target_candidates, ensure_ascii=False),
                    distractor_term,
                    json.dumps(baseline_results, ensure_ascii=False),
                    json.dumps(hinted_results, ensure_ascii=False),
                    json.dumps(distractor_results, ensure_ascii=False),
                    eval_status,
                    now,
                ),
            )
            await conn.commit()
        finally:
            await conn.close()

        runs = await self.list_pass2_runs(segment_id)
        for r in runs:
            if r["id"] == run_id:
                return r
        raise RuntimeError("Failed to retrieve saved Pass 2 run")

    def _hydrate_pass2(self, row: aiosqlite.Row) -> dict[str, Any]:
        d = dict(row)
        d["denoise_applied"] = bool(d["denoise_applied"])
        d["target_candidates"] = json.loads(d.pop("target_candidates_json") or "[]")
        d["baseline_results"] = json.loads(d.pop("baseline_results_json") or "{}")
        d["hinted_results"] = json.loads(d.pop("hinted_results_json") or "{}")
        d["distractor_results"] = json.loads(d.pop("distractor_results_json") or "{}")
        return d

    async def list_pass2_runs(self, segment_id: str) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM pass2_runs WHERE segment_id = ? ORDER BY created_at DESC",
                (segment_id,),
            )
            rows = await cur.fetchall()
            return [self._hydrate_pass2(r) for r in rows]
        finally:
            await conn.close()

    async def get_pass2_run(self, run_id: str) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM pass2_runs WHERE id = ?", (run_id,))
            row = await cur.fetchone()
            return self._hydrate_pass2(row) if row else None
        finally:
            await conn.close()

    async def list_audit_logs(self, segment_id: str) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT * FROM verification_audit_logs WHERE segment_id = ? ORDER BY created_at DESC",
                (segment_id,),
            )
            rows = await cur.fetchall()
            return [dict(r) for r in rows]
        finally:
            await conn.close()

    async def rename_speaker_in_project(
        self,
        project_id: str,
        old_name: str,
        new_name: str,
        new_role: str | None = None,
    ) -> dict[str, Any]:
        """Batch-rename a diarized speaker label (e.g. SPEAKER_00 -> 山川) across all segments in a project."""
        old_clean = old_name.strip()
        new_clean = new_name.strip()
        if not old_clean or not new_clean:
            raise ValueError("old_name と new_name はどちらも必須です。")

        segs = await self.list_segments(project_id)
        updated_ids: list[str] = []
        now = utc_now_iso()

        conn = await self._connect()
        try:
            for seg in segs:
                changed = False
                turns = list(seg.get("verified_turns") or [])
                for t in turns:
                    if str(t.get("speaker_name") or "").strip() == old_clean:
                        t["speaker_name"] = new_clean
                        if new_role:
                            t["speaker_role"] = new_role
                        changed = True

                seg_spk = str(seg.get("speaker_name") or "").strip()
                if not turns and seg_spk == old_clean:
                    changed = True

                if not changed:
                    continue

                if len(turns) > 1:
                    unique_names: list[str] = []
                    for t in turns:
                        nm = str(t.get("speaker_name") or "").strip()
                        if nm and nm not in unique_names:
                            unique_names.append(nm)
                    new_seg_spk = " / ".join(unique_names) if unique_names else new_clean
                    new_seg_role = "multi_speaker" if len(unique_names) > 1 else (new_role or turns[0].get("speaker_role") or "speaker")
                    new_final_text = (
                        "\n".join(
                            f"{t.get('speaker_name') or t.get('speaker_role')}: {t.get('text', '')}"
                            for t in turns
                        )
                        if seg.get("final_verified_text")
                        else seg.get("final_verified_text")
                    )
                elif len(turns) == 1:
                    new_seg_spk = str(turns[0].get("speaker_name") or new_clean)
                    new_seg_role = new_role or turns[0].get("speaker_role") or seg.get("speaker_role") or "speaker"
                    new_final_text = seg.get("final_verified_text")
                else:
                    new_seg_spk = new_clean
                    new_seg_role = new_role or seg.get("speaker_role") or "speaker"
                    new_final_text = seg.get("final_verified_text")

                await conn.execute(
                    """
                    UPDATE segments
                    SET speaker_name = ?,
                        speaker_role = ?,
                        verified_turns_json = ?,
                        final_verified_text = ?
                    WHERE id = ?
                    """,
                    (
                        new_seg_spk,
                        new_seg_role,
                        json.dumps(turns, ensure_ascii=False),
                        new_final_text,
                        seg["id"],
                    ),
                )
                await conn.execute(
                    """
                    INSERT INTO verification_audit_logs (
                        id, segment_id, action, before_text, after_text,
                        before_speaker, after_speaker, created_at
                    ) VALUES (?, ?, 'batch_rename_speaker', ?, ?, ?, ?, ?)
                    """,
                    (
                        f"aud_{uuid.uuid4().hex[:12]}",
                        seg["id"],
                        seg.get("final_verified_text") or seg.get("grounded_text"),
                        new_final_text or seg.get("grounded_text"),
                        seg_spk,
                        new_seg_spk,
                        now,
                    ),
                )
                updated_ids.append(seg["id"])
            await conn.commit()
        finally:
            await conn.close()

        return {
            "project_id": project_id,
            "old_name": old_clean,
            "new_name": new_clean,
            "updated_segment_count": len(updated_ids),
            "updated_segment_ids": updated_ids,
        }

    async def list_project_pass2_runs(self, project_id: str) -> dict[str, list[dict[str, Any]]]:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                """
                SELECT p2.* FROM pass2_runs p2
                JOIN segments s ON s.id = p2.segment_id
                WHERE s.project_id = ?
                ORDER BY p2.created_at DESC
                """,
                (project_id,),
            )
            rows = await cur.fetchall()
            grouped: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                item = self._hydrate_pass2(r)
                grouped.setdefault(item["segment_id"], []).append(item)
            return grouped
        finally:
            await conn.close()

    # --- Claims (2-Stage: draft -> final) ---

    def _hydrate_claim(self, row: aiosqlite.Row) -> dict[str, Any]:
        d = dict(row)
        d["segment_ids"] = json.loads(d.pop("segment_ids_json") or "[]")
        d["all_segments_verified"] = bool(d["all_segments_verified"])
        d["is_stale"] = bool(d["is_stale"])
        return d

    async def replace_draft_claims(
        self, project_id: str, draft_claims: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        now = utc_now_iso()
        conn = await self._connect()
        try:
            await conn.execute(
                "DELETE FROM claims WHERE project_id = ? AND stage = 'draft'",
                (project_id,),
            )
            for c in draft_claims:
                cid = c.get("id") or f"clm_{uuid.uuid4().hex[:12]}"
                await conn.execute(
                    """
                    INSERT INTO claims (
                        id, project_id, stage, segment_ids_json, start_sec, end_sec,
                        speaker_name, uttered_date, claim_text, anonymized_query_text,
                        surrounding_context, claim_type, all_segments_verified, is_stale, created_at
                    ) VALUES (?, ?, 'draft', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        cid,
                        project_id,
                        json.dumps(c.get("segment_ids", []), ensure_ascii=False),
                        float(c.get("start_sec", 0.0)),
                        float(c.get("end_sec", 0.0)),
                        c.get("speaker_name"),
                        c.get("uttered_date"),
                        c["claim_text"],
                        c.get("anonymized_query_text"),
                        c.get("surrounding_context"),
                        c.get("claim_type", "fact"),
                        int(bool(c.get("all_segments_verified", False))),
                        now,
                    ),
                )
            await conn.commit()
        finally:
            await conn.close()
        return await self.list_claims(project_id)

    async def list_claims(
        self, project_id: str, stage: str | None = None
    ) -> list[dict[str, Any]]:
        conn = await self._connect()
        try:
            if stage:
                cur = await conn.execute(
                    "SELECT * FROM claims WHERE project_id = ? AND stage = ? ORDER BY start_sec ASC",
                    (project_id, stage),
                )
            else:
                cur = await conn.execute(
                    "SELECT * FROM claims WHERE project_id = ? ORDER BY start_sec ASC",
                    (project_id,),
                )
            rows = await cur.fetchall()
            return [self._hydrate_claim(r) for r in rows]
        finally:
            await conn.close()

    async def get_claim(self, claim_id: str) -> dict[str, Any] | None:
        conn = await self._connect()
        try:
            cur = await conn.execute("SELECT * FROM claims WHERE id = ?", (claim_id,))
            row = await cur.fetchone()
            return self._hydrate_claim(row) if row else None
        finally:
            await conn.close()

    async def finalize_claim(
        self,
        *,
        claim_id: str,
        claim_text: str,
        anonymized_query_text: str,
        surrounding_context: str,
        speaker_name: str,
        uttered_date: str | None,
    ) -> dict[str, Any]:
        claim = await self.get_claim(claim_id)
        if not claim:
            raise ValueError(f"Claim not found: {claim_id}")

        seg_ids: list[str] = claim["segment_ids"]
        if not seg_ids:
            raise ValueError("Claim has no linked segments")

        # Enforce that EVERY linked segment (even GREEN!) is human-verified + speaker-verified
        unverified: list[str] = []
        for sid in seg_ids:
            seg = await self.get_segment(sid)
            if not seg or seg["human_status"] != "verified" or not seg["speaker_verified"]:
                unverified.append(sid)
        if unverified:
            raise ValueError(
                f"正式Claimへの昇格には全根拠セグメントの音声聴取・話者確定（Verified）が必須です。"
                f"未確定セグメント: {', '.join(unverified)}"
            )

        conn = await self._connect()
        try:
            await conn.execute(
                """
                UPDATE claims
                SET stage = 'final',
                    claim_text = ?,
                    anonymized_query_text = ?,
                    surrounding_context = ?,
                    speaker_name = ?,
                    uttered_date = ?,
                    all_segments_verified = 1,
                    is_stale = 0
                WHERE id = ?
                """,
                (
                    claim_text,
                    anonymized_query_text,
                    surrounding_context,
                    speaker_name,
                    uttered_date,
                    claim_id,
                ),
            )
            await conn.commit()
        finally:
            await conn.close()

        updated = await self.get_claim(claim_id)
        assert updated is not None
        return updated

    async def get_project_playback_map(self, project_id: str) -> dict[str, float]:
        """Compute playback coverage [0.0, 1.0] for every segment in a project."""
        segs = await self.list_segments(project_id)
        conn = await self._connect()
        try:
            cur = await conn.execute(
                """
                SELECT pe.segment_id, pe.played_start_sec, pe.played_end_sec
                FROM playback_evidences pe
                JOIN segments s ON s.id = pe.segment_id
                WHERE s.project_id = ?
                """,
                (project_id,),
            )
            rows = await cur.fetchall()
        finally:
            await conn.close()

        by_seg: dict[str, list[tuple[float, float]]] = {}
        for r in rows:
            by_seg.setdefault(r["segment_id"], []).append(
                (float(r["played_start_sec"]), float(r["played_end_sec"]))
            )

        return {
            s["id"]: round(
                compute_interval_coverage(
                    float(s["start_sec"]), float(s["end_sec"]), by_seg.get(s["id"], [])
                ),
                4,
            )
            for s in segs
        }

    # --- Playback Evidence & Strict Human Verification ---

    async def record_playback(
        self,
        segment_id: str,
        played_start_sec: float,
        played_end_sec: float,
        playback_rate: float = 1.0,
    ) -> dict[str, Any]:
        seg = await self.get_segment(segment_id)
        if not seg:
            raise ValueError(f"Segment not found: {segment_id}")

        ev_id = f"pb_{uuid.uuid4().hex[:12]}"
        now = utc_now_iso()
        conn = await self._connect()
        try:
            await conn.execute(
                """
                INSERT INTO playback_evidences (
                    id, segment_id, played_start_sec, played_end_sec, playback_rate, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ev_id, segment_id, played_start_sec, played_end_sec, playback_rate, now),
            )
            await conn.commit()
        finally:
            await conn.close()

        coverage = await self.get_playback_coverage(segment_id)
        return {
            "id": ev_id,
            "segment_id": segment_id,
            "coverage": coverage,
            "recorded_at": now,
        }

    async def get_playback_coverage(self, segment_id: str) -> float:
        seg = await self.get_segment(segment_id)
        if not seg:
            raise ValueError(f"Segment not found: {segment_id}")

        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT played_start_sec, played_end_sec FROM playback_evidences WHERE segment_id = ?",
                (segment_id,),
            )
            rows = await cur.fetchall()
            intervals = [(float(r["played_start_sec"]), float(r["played_end_sec"])) for r in rows]
            return compute_interval_coverage(float(seg["start_sec"]), float(seg["end_sec"]), intervals)
        finally:
            await conn.close()

    async def _segment_has_claims(self, project_id: str, segment_id: str) -> bool:
        conn = await self._connect()
        try:
            cur = await conn.execute(
                "SELECT segment_ids_json FROM claims WHERE project_id = ?", (project_id,)
            )
            rows = await cur.fetchall()
            for r in rows:
                seg_ids = json.loads(r["segment_ids_json"] or "[]")
                if segment_id in seg_ids:
                    return True
            return False
        finally:
            await conn.close()

    async def verify_segment(
        self,
        segment_id: str,
        human_status: str,
        final_verified_text: str | None = None,
        speaker_role: str | None = None,
        speaker_name: str | None = None,
        speaker_verified: bool = False,
        verified_turns: list[dict[str, Any]] | None = None,
        min_coverage_required: float = 0.95,
    ) -> dict[str, Any]:
        """
        Enforce playback evidence & speaker verification rules before marking verified.
        Supports multi-speaker turns within a single segment (`verified_turns`) so overlapping
        or back-to-back speakers are never conflated under one speaker label.
        """
        seg = await self.get_segment(segment_id)
        if not seg:
            raise ValueError(f"Segment not found: {segment_id}")

        if human_status not in ("verified", "rejected", "unverified"):
            raise ValueError(f"Invalid human_status: {human_status}")

        # Normalize turns: either explicit verified_turns or backwards-compatible single-speaker fields
        normalized_turns: list[dict[str, str]] = []
        if verified_turns is not None and len(verified_turns) > 0:
            for idx, t in enumerate(verified_turns):
                t_role = str(t.get("speaker_role") or "speaker").strip()
                t_name = str(t.get("speaker_name") or "").strip()
                t_text = str(t.get("text") or "").strip()
                if not t_text:
                    if human_status == "verified":
                        raise ValueError(f"ターン #{idx + 1} の発話テキストが空です。")
                    continue
                normalized_turns.append(
                    {"speaker_role": t_role, "speaker_name": t_name, "text": t_text}
                )
        elif final_verified_text and final_verified_text.strip():
            normalized_turns.append(
                {
                    "speaker_role": speaker_role or "speaker",
                    "speaker_name": (speaker_name or "").strip(),
                    "text": final_verified_text.strip(),
                }
            )

        # Derive summary text & speaker fields for backwards compatibility
        if len(normalized_turns) == 1:
            resolved_text = normalized_turns[0]["text"]
            resolved_role = normalized_turns[0]["speaker_role"]
            resolved_speaker = normalized_turns[0]["speaker_name"] or None
        elif len(normalized_turns) > 1:
            resolved_text = "\n".join(
                f"{t['speaker_name'] or t['speaker_role']}: {t['text']}" for t in normalized_turns
            )
            resolved_role = "multi_speaker"
            unique_names: list[str] = []
            for t in normalized_turns:
                if t["speaker_name"] and t["speaker_name"] not in unique_names:
                    unique_names.append(t["speaker_name"])
            resolved_speaker = " / ".join(unique_names) if unique_names else None
        else:
            resolved_text = (final_verified_text or "").strip()
            resolved_role = speaker_role
            resolved_speaker = (speaker_name or "").strip() or None

        has_claim = await self._segment_has_claims(seg["project_id"], segment_id)
        must_listen = seg["post_merge_risk"] == "RED" or seg["has_llm_inference"] or has_claim

        if human_status == "verified":
            if not normalized_turns:
                raise ValueError("Verified 確定には少なくとも1件の発話ターンが必要です。")
            missing_spk = [
                f"#{i + 1}"
                for i, t in enumerate(normalized_turns)
                if not t["speaker_role"] or not t["speaker_name"]
            ]
            if not speaker_verified or missing_spk:
                detail = f"（未入力ターン: {', '.join(missing_spk)}）" if missing_spk else ""
                raise ValueError(
                    f"Verified 確定には全ターンの話者区分・話者名の入力および話者確認チェック (speaker_verified=true) が必須です{detail}。"
                )
            if must_listen:
                coverage = await self.get_playback_coverage(segment_id)
                if coverage < min_coverage_required:
                    raise ValueError(
                        f"RED / AI推定補完 / Claim根拠区間は全区間の再生証跡（{min_coverage_required:.0%}以上）が必須です"
                        f"（現在の聴取カバレッジ: {coverage:.1%}）。"
                    )

        now = utc_now_iso()
        before_text = seg["final_verified_text"] or seg["grounded_text"]
        before_speaker = f"{seg['speaker_role'] or ''}:{seg['speaker_name'] or ''}"
        after_speaker = f"{resolved_role or ''}:{resolved_speaker or ''}"
        was_verified = seg["human_status"] == "verified"
        text_changed_after_verify = was_verified and (seg["final_verified_text"] != resolved_text)

        conn = await self._connect()
        try:
            await conn.execute(
                """
                UPDATE segments
                SET human_status = ?,
                    final_verified_text = ?,
                    verified_turns_json = ?,
                    speaker_role = ?,
                    speaker_name = ?,
                    speaker_verified = ?,
                    verified_at = ?
                WHERE id = ?
                """,
                (
                    human_status,
                    resolved_text,
                    json.dumps(normalized_turns, ensure_ascii=False),
                    resolved_role,
                    resolved_speaker,
                    int(bool(speaker_verified)),
                    now if human_status == "verified" else None,
                    segment_id,
                ),
            )
            await conn.execute(
                """
                INSERT INTO verification_audit_logs (
                    id, segment_id, action, before_text, after_text,
                    before_speaker, after_speaker, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"aud_{uuid.uuid4().hex[:12]}",
                    segment_id,
                    f"set_{human_status}",
                    before_text,
                    resolved_text,
                    before_speaker,
                    after_speaker,
                    now,
                ),
            )

            # Invalidate linked claims if a previously verified segment was modified
            if text_changed_after_verify or human_status != "verified":
                cur = await conn.execute(
                    "SELECT id, segment_ids_json FROM claims WHERE project_id = ?",
                    (seg["project_id"],),
                )
                claim_rows = await cur.fetchall()
                for cr in claim_rows:
                    seg_ids = json.loads(cr["segment_ids_json"] or "[]")
                    if segment_id in seg_ids:
                        await conn.execute(
                            "UPDATE claims SET is_stale = 1, all_segments_verified = 0 WHERE id = ?",
                            (cr["id"],),
                        )

            await conn.commit()
        finally:
            await conn.close()

        updated = await self.get_segment(segment_id)
        assert updated is not None
        return updated
