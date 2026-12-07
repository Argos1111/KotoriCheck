from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx

from app.adapters.asr_adapters import create_asr_adapter
from app.adapters.base import ASRResult, BaseASRAdapter, SegmentTimestamp, WordTimestamp
from app.config import Settings
from app.db.repository import Repository
from app.policy import PolicyDecision, evaluate_policy
from app.services.aligner import ChunkTranscript, align_multi_way
from app.services.media import plan_boundary_chunks, slice_wav
from app.services.risk_analyzer import analyze_segment_risk


class ProviderExecutionError(RuntimeError):
    """Raised when an upstream ASR/LLM provider fails during execution."""

    def __init__(self, provider_id: str, display_name: str, message: str) -> None:
        super().__init__(message)
        self.provider_id = provider_id
        self.display_name = display_name


def _format_provider_error(
    provider_id: str,
    display_name: str,
    exc: Exception,
    context: str = "",
) -> str:
    ctx = f" [{context}]" if context else ""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        body = (exc.response.text or "").strip().replace("\n", " ")[:240]
        detail = f"HTTP {exc.response.status_code}" + (f": {body}" if body else "")
    elif isinstance(exc, httpx.TimeoutException):
        detail = f"タイムアウト ({type(exc).__name__})"
    elif isinstance(exc, httpx.HTTPError):
        msg = str(exc).strip()
        detail = f"通信エラー ({type(exc).__name__}" + (f": {msg})" if msg else ": サーバー側で接続が切断されました)")
    else:
        msg = str(exc).strip()
        detail = f"{type(exc).__name__}" + (f": {msg}" if msg else "")
    return f"音声認識プロバイダ「{display_name} ({provider_id})」の処理に失敗しました{ctx}: {detail}"


def _provider_to_slot(provider_id: str) -> str:
    """Map concrete ASR provider IDs onto the 3 canonical comparison slots."""
    if provider_id == "whisperx":
        return "whisper"
    if provider_id == "sarashina_asr":
        return "sarashina"
    return "haas"


class Pass1Runner:
    """
    Executes Pass 1 strictly independent multi-ASR transcription (NO keyword/prompt injection).
    Automatically selects the highest-priority timestamped anchor (WhisperX preferred -> Haas fallback),
    uses its sentence/speaker boundaries for chunked ASR providers, aligns all active systems,
    and ingests WhisperX diarization labels into unverified initial speaker turns.
    """

    def __init__(
        self,
        settings: Settings,
        repo: Repository,
        adapters_override: dict[str, BaseASRAdapter] | None = None,
    ) -> None:
        self.settings = settings
        self.repo = repo
        self.adapters_override = adapters_override or {}

    def _get_adapter(self, provider_id: str) -> BaseASRAdapter:
        if provider_id in self.adapters_override:
            return self.adapters_override[provider_id]
        cfg = self.settings.asr_providers[provider_id]
        return create_asr_adapter(provider_id, cfg)

    async def _run_chunked_asr(
        self,
        *,
        project_id: str,
        provider_id: str,
        master_wav: Path,
        work_dir: Path,
        boundary_times: list[float],
        duration_sec: float,
        max_core_sec: float,
        overlap_sec: float,
        hard_limit_sec: float,
    ) -> list[ChunkTranscript]:
        adapter = self._get_adapter(provider_id)
        cfg = self.settings.asr_providers[provider_id]
        plans = plan_boundary_chunks(
            boundary_times_sec=boundary_times,
            duration_sec=duration_sec,
            max_core_sec=max_core_sec,
            overlap_sec=overlap_sec,
            hard_limit_sec=hard_limit_sec,
        )
        # Keep local GPU/unified-memory ASR servers (e.g., Haas on BC-250) sequential to prevent OOM/connection reset
        max_conc = (
            1
            if cfg.data_policy.execution_axis == "local"
            else max(1, self.settings.app.asr_max_concurrency)
        )
        sem = asyncio.Semaphore(max_conc)

        async def _transcribe_one(plan) -> ChunkTranscript:
            chunk_wav = work_dir / f"{provider_id}_chunk_{plan.chunk_index:03d}.wav"
            slice_wav(master_wav, plan.padded_start_sec, plan.padded_end_sec, chunk_wav)
            async with sem:
                try:
                    # Pass 1 independence rule: NEVER pass keywords or prompts!
                    res: ASRResult = await adapter.transcribe(chunk_wav, language="ja")
                except Exception as exc:
                    ctx = (
                        f"chunk {plan.chunk_index + 1}/{len(plans)}: "
                        f"{plan.padded_start_sec:.1f}–{plan.padded_end_sec:.1f}秒"
                    )
                    raise ProviderExecutionError(
                        provider_id,
                        cfg.display_name,
                        _format_provider_error(provider_id, cfg.display_name, exc, ctx),
                    ) from exc
            await self.repo.log_raw_api_run(
                project_id=project_id,
                stage="pass1_asr",
                provider_id=provider_id,
                model_name=res.model_name,
                model_fingerprint=res.model_fingerprint,
                request_meta={
                    **res.request_meta,
                    "chunk_index": plan.chunk_index,
                    "core_range": [plan.core_start_sec, plan.core_end_sec],
                    "padded_range": [plan.padded_start_sec, plan.padded_end_sec],
                },
                raw_response=res.raw_response,
                latency_ms=res.latency_ms,
            )
            return ChunkTranscript(
                chunk_index=plan.chunk_index,
                core_start_sec=plan.core_start_sec,
                core_end_sec=plan.core_end_sec,
                padded_start_sec=plan.padded_start_sec,
                padded_end_sec=plan.padded_end_sec,
                text=res.text,
            )

        results = await asyncio.gather(*[_transcribe_one(p) for p in plans])
        return sorted(results, key=lambda c: c.chunk_index)

    async def _run_whole_asr(
        self,
        *,
        project_id: str,
        provider_id: str,
        audio_path: Path,
        duration_sec: float,
        extra_meta: dict[str, Any] | None = None,
    ) -> tuple[ASRResult, list[ChunkTranscript]]:
        adapter = self._get_adapter(provider_id)
        cfg = self.settings.asr_providers[provider_id]
        try:
            res = await adapter.transcribe(audio_path, language="ja")
        except Exception as exc:
            size_mb = audio_path.stat().st_size / (1024 * 1024) if audio_path.exists() else 0.0
            ctx = f"{duration_sec:.1f}秒 / {size_mb:.1f}MB"
            raise ProviderExecutionError(
                provider_id,
                cfg.display_name,
                _format_provider_error(provider_id, cfg.display_name, exc, ctx),
            ) from exc
        await self.repo.log_raw_api_run(
            project_id=project_id,
            stage="pass1_asr",
            provider_id=provider_id,
            model_name=res.model_name,
            model_fingerprint=res.model_fingerprint,
            request_meta={**res.request_meta, **(extra_meta or {})},
            raw_response=res.raw_response,
            latency_ms=res.latency_ms,
        )
        return res, [
            ChunkTranscript(
                chunk_index=0,
                core_start_sec=0.0,
                core_end_sec=duration_sec,
                padded_start_sec=0.0,
                padded_end_sec=duration_sec,
                text=res.text,
            )
        ]

    async def _run_anchor_asr(
        self,
        *,
        project_id: str,
        provider_id: str,
        master_wav: Path,
        work_dir: Path,
        duration_sec: float,
    ) -> ASRResult:
        """
        Run a timestamped anchor ASR. Sends the whole WAV if it fits safely inside
        provider limits; otherwise slices sequentially into safe windows and offsets
        returned segment/word timestamps back to global recording time.
        """
        adapter = self._get_adapter(provider_id)
        cfg = self.settings.asr_providers[provider_id]
        wav_mb = master_wav.stat().st_size / (1024 * 1024) if master_wav.exists() else 0.0

        if (
            duration_sec <= cfg.capabilities.max_duration_sec
            and wav_mb <= cfg.capabilities.max_file_mb
        ):
            try:
                res = await adapter.transcribe(master_wav, language="ja")
            except Exception as exc:
                ctx = f"anchor / {duration_sec:.1f}秒 / {wav_mb:.1f}MB"
                raise ProviderExecutionError(
                    provider_id,
                    cfg.display_name,
                    _format_provider_error(provider_id, cfg.display_name, exc, ctx),
                ) from exc
            await self.repo.log_raw_api_run(
                project_id=project_id,
                stage="pass1_asr",
                provider_id=provider_id,
                model_name=res.model_name,
                model_fingerprint=res.model_fingerprint,
                request_meta={**res.request_meta, "role": "anchor"},
                raw_response=res.raw_response,
                latency_ms=res.latency_ms,
            )
            return res

        # Chunked anchor fallback (e.g., Haas acting as anchor on long >6min audio)
        safe_core = min(300.0, max(60.0, float(cfg.capabilities.max_duration_sec) - 15.0))
        plans = plan_boundary_chunks(
            boundary_times_sec=[],
            duration_sec=duration_sec,
            max_core_sec=safe_core,
            overlap_sec=0.0,
            hard_limit_sec=float(cfg.capabilities.max_duration_sec),
        )
        merged_segments: list[SegmentTimestamp] = []
        merged_words: list[WordTimestamp] = []
        merged_texts: list[str] = []
        total_latency = 0
        last_model_name = cfg.model
        last_fingerprint: str | None = None

        for plan in plans:
            chunk_wav = work_dir / f"{provider_id}_anchor_chunk_{plan.chunk_index:03d}.wav"
            slice_wav(master_wav, plan.padded_start_sec, plan.padded_end_sec, chunk_wav)
            try:
                res = await adapter.transcribe(chunk_wav, language="ja")
            except Exception as exc:
                ctx = (
                    f"anchor chunk {plan.chunk_index + 1}/{len(plans)}: "
                    f"{plan.padded_start_sec:.1f}–{plan.padded_end_sec:.1f}秒"
                )
                raise ProviderExecutionError(
                    provider_id,
                    cfg.display_name,
                    _format_provider_error(provider_id, cfg.display_name, exc, ctx),
                ) from exc
            await self.repo.log_raw_api_run(
                project_id=project_id,
                stage="pass1_asr",
                provider_id=provider_id,
                model_name=res.model_name,
                model_fingerprint=res.model_fingerprint,
                request_meta={
                    **res.request_meta,
                    "role": "anchor",
                    "chunk_index": plan.chunk_index,
                    "core_range": [plan.core_start_sec, plan.core_end_sec],
                },
                raw_response=res.raw_response,
                latency_ms=res.latency_ms,
            )
            offset = plan.padded_start_sec
            total_latency += res.latency_ms
            last_model_name = res.model_name
            last_fingerprint = res.model_fingerprint or last_fingerprint
            if res.text.strip():
                merged_texts.append(res.text.strip())
            for seg in res.segments:
                shifted_words = [
                    WordTimestamp(
                        word=w.word,
                        start=round(w.start + offset, 3),
                        end=round(w.end + offset, 3),
                        speaker=w.speaker,
                    )
                    for w in seg.words
                ]
                merged_segments.append(
                    SegmentTimestamp(
                        id=len(merged_segments),
                        start=round(seg.start + offset, 3),
                        end=round(seg.end + offset, 3),
                        text=seg.text,
                        speaker=seg.speaker,
                        words=shifted_words,
                    )
                )
            for w in res.words:
                merged_words.append(
                    WordTimestamp(
                        word=w.word,
                        start=round(w.start + offset, 3),
                        end=round(w.end + offset, 3),
                        speaker=w.speaker,
                    )
                )

        return ASRResult(
            provider_id=provider_id,
            model_name=last_model_name,
            text="\n".join(merged_texts),
            segments=merged_segments,
            words=merged_words,
            duration_sec=duration_sec,
            model_fingerprint=last_fingerprint,
            raw_response={"chunked_anchor_count": len(plans)},
            latency_ms=total_latency,
            request_meta={"role": "anchor", "chunk_count": len(plans)},
        )

    async def run_project_pass1(
        self,
        project_id: str,
        *,
        whisper_mode: str | None = None,
        require_api_keys: bool = False,
    ) -> dict[str, Any]:
        project = await self.repo.get_project(project_id)
        if not project:
            raise ValueError(f"Project not found: {project_id}")

        await self.repo.update_project_status(project_id, "pass1_running")
        policy: PolicyDecision = evaluate_policy(
            self.settings,
            project["sensitivity_profile"],
            require_api_keys=require_api_keys,
        )

        # Restrict to overridden adapters if unit test explicitly injected a subset
        allowed_ids = list(policy.allowed_asr_ids)
        if self.adapters_override:
            overridden_allowed = [pid for pid in allowed_ids if pid in self.adapters_override]
            if overridden_allowed:
                allowed_ids = overridden_allowed

        anchor_candidates = sorted(
            [
                pid
                for pid in allowed_ids
                if self.settings.asr_providers[pid].capabilities.supports_segment_timestamps
            ],
            key=lambda pid: self.settings.asr_providers[pid].capabilities.anchor_priority,
        )
        if not anchor_candidates:
            await self.repo.update_project_status(project_id, "failed")
            raise RuntimeError("No timestamp-capable anchor ASR (whisperx / haas) is enabled.")

        master_wav = Path(project["normalized_wav_path"])
        compressed_mp3 = (
            Path(project["compressed_audio_path"]) if project.get("compressed_audio_path") else None
        )
        duration_sec = float(project["duration_sec"])
        chunks_dir = master_wav.parent / "pass1_chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        w_mode = whisper_mode or self.settings.app.whisper_pass1_mode

        try:
            # Step 1: Run highest-priority anchor (e.g. WhisperX); automatically fallback to Haas if unreachable
            anchor_id: str | None = None
            anchor_res: ASRResult | None = None
            anchor_fallback_notes: list[str] = []
            active_provider_ids = list(allowed_ids)

            for cand_id in anchor_candidates:
                try:
                    res = await self._run_anchor_asr(
                        project_id=project_id,
                        provider_id=cand_id,
                        master_wav=master_wav,
                        work_dir=chunks_dir,
                        duration_sec=duration_sec,
                    )
                    anchor_id = cand_id
                    anchor_res = res
                    break
                except Exception as exc:
                    anchor_fallback_notes.append(
                        f"アンカー候補 '{cand_id}' の実行に失敗したため次候補へフォールバックしました: {exc}"
                    )
                    if cand_id in active_provider_ids:
                        active_provider_ids.remove(cand_id)

            if anchor_id is None or anchor_res is None:
                raise RuntimeError(
                    "利用可能なアンカーASRがすべて失敗しました: " + " / ".join(anchor_fallback_notes)
                )

            anchor_slot = _provider_to_slot(anchor_id)
            anchor_boundaries = [seg.end for seg in anchor_res.segments]

            # Step 2: Run remaining allowed ASR systems in parallel using anchor's natural boundaries
            other_provider_ids = [
                pid for pid in active_provider_ids if pid != anchor_id and _provider_to_slot(pid) != anchor_slot
            ]
            # Deduplicate by comparison slot, preferring higher anchor_priority
            chosen_by_slot: dict[str, str] = {anchor_slot: anchor_id}
            for pid in sorted(
                other_provider_ids,
                key=lambda x: self.settings.asr_providers[x].capabilities.anchor_priority,
            ):
                slot = _provider_to_slot(pid)
                if slot not in chosen_by_slot:
                    chosen_by_slot[slot] = pid

            async def _run_secondary(slot: str, pid: str) -> tuple[str, list[ChunkTranscript]]:
                cfg = self.settings.asr_providers[pid]
                if pid == "sarashina_asr":
                    chunks = await self._run_chunked_asr(
                        project_id=project_id,
                        provider_id=pid,
                        master_wav=master_wav,
                        work_dir=chunks_dir,
                        boundary_times=anchor_boundaries,
                        duration_sec=duration_sec,
                        max_core_sec=52.0,
                        overlap_sec=3.0,
                        hard_limit_sec=59.0,
                    )
                    return slot, chunks

                # Haas or WhisperX running as secondary: send full WAV only if within BOTH duration & file-size limits;
                # otherwise split cleanly on anchor sentence boundaries (e.g. 5-min chunks for BC-250 Haas).
                wav_mb = master_wav.stat().st_size / (1024 * 1024) if master_wav.exists() else 0.0
                if (
                    duration_sec <= cfg.capabilities.max_duration_sec
                    and wav_mb <= cfg.capabilities.max_file_mb
                ):
                    _, chunks = await self._run_whole_asr(
                        project_id=project_id,
                        provider_id=pid,
                        audio_path=master_wav,
                        duration_sec=duration_sec,
                        extra_meta={"role": "secondary"},
                    )
                    return slot, chunks
                safe_core_sec = min(300.0, max(60.0, float(cfg.capabilities.max_duration_sec) - 20.0))
                chunks = await self._run_chunked_asr(
                    project_id=project_id,
                    provider_id=pid,
                    master_wav=master_wav,
                    work_dir=chunks_dir,
                    boundary_times=anchor_boundaries,
                    duration_sec=duration_sec,
                    max_core_sec=safe_core_sec,
                    overlap_sec=3.0,
                    hard_limit_sec=float(cfg.capabilities.max_duration_sec),
                )
                return slot, chunks

            sec_tasks = [
                _run_secondary(slot, pid)
                for slot, pid in chosen_by_slot.items()
                if slot != anchor_slot
            ]
            sec_results = await asyncio.gather(*sec_tasks)
            other_chunks_by_slot = dict(sec_results)

            # Determine effective ASR mode (3-way / 2-way / 1-way)
            n_active = len(chosen_by_slot)
            effective_asr_mode = "3-way" if n_active >= 3 else ("2-way" if n_active == 2 else "1-way")

            # Step 3: Anchor-agnostic multi-way alignment + physical gap energy verification
            aligned = align_multi_way(
                anchor_slot=anchor_slot,
                anchor_segments=anchor_res.segments,
                other_chunks_by_slot=other_chunks_by_slot,
                master_wav_path=master_wav,
                duration_sec=duration_sec,
            )

            # Step 4: Stage 1 strict whitelist kana risk analysis & diff slot extraction
            seg_dicts: list[dict[str, Any]] = []
            counts = {"GREEN": 0, "YELLOW": 0, "RED": 0}
            anomalies = {"phantom_suspect": 0, "anchor_omission_suspect": 0}

            for seg in aligned:
                texts_by_model: dict[str, str] = {}
                if "haas" in chosen_by_slot:
                    texts_by_model["haas"] = seg.haas_text
                if "whisper" in chosen_by_slot:
                    texts_by_model["whisper"] = seg.whisper_text
                if "sarashina" in chosen_by_slot:
                    texts_by_model["sarashina"] = seg.sarashina_text

                risk = analyze_segment_risk(
                    texts_by_model,
                    anomaly_type=seg.anomaly_type,
                    asr_mode=effective_asr_mode,
                )
                counts[risk.pre_merge_risk] += 1
                if seg.anomaly_type in anomalies:
                    anomalies[seg.anomaly_type] += 1

                # Keep initial diarized speaker suggestions unverified until human reviews!
                init_turns = seg.initial_verified_turns
                if len(init_turns) == 1 and risk.grounded_text:
                    init_turns = [
                        {
                            "speaker_role": init_turns[0].get("speaker_role", "speaker"),
                            "speaker_name": init_turns[0].get("speaker_name", ""),
                            "text": risk.grounded_text,
                        }
                    ]

                seg_dicts.append(
                    {
                        "seq_index": seg.seq_index,
                        "start_sec": seg.start_sec,
                        "end_sec": seg.end_sec,
                        "haas_text": seg.haas_text,
                        "whisper_text": seg.whisper_text,
                        "sarashina_text": seg.sarashina_text,
                        "haas_words": seg.haas_words,
                        "anomaly_type": seg.anomaly_type,
                        "gap_sec": seg.gap_sec,
                        "gap_rms_dbfs": seg.gap_rms_dbfs,
                        "min_kana_sim": risk.min_kana_sim,
                        "max_kana_sim": risk.max_kana_sim,
                        "pre_merge_risk": risk.pre_merge_risk,
                        "post_merge_risk": risk.post_merge_risk,
                        "non_whitelist_diffs": risk.non_whitelist_diffs,
                        "diff_slots": risk.diff_slots,
                        "grounded_text": risk.grounded_text,
                        "source_attribution": risk.source_attribution,
                        "has_llm_inference": False,
                        "llm_inferences": [],
                        "speaker_role": seg.speaker_role,
                        "speaker_name": seg.speaker_name,
                        "speaker_verified": False,
                        "verified_turns": init_turns,
                    }
                )

            saved_segments = await self.repo.replace_segments(project_id, seg_dicts)
            await self.repo.update_project_status(project_id, "pass1_done")

            total = len(saved_segments)
            review_required = counts["YELLOW"] + counts["RED"]
            return {
                "project_id": project_id,
                "anchor_provider": anchor_id,
                "anchor_slot": anchor_slot,
                "asr_mode": effective_asr_mode,
                "whisper_mode": w_mode,
                "active_providers_by_slot": chosen_by_slot,
                "allowed_asr_ids": list(chosen_by_slot.values()),
                "blocked_asr_reasons": policy.blocked_asr_reasons,
                "fallback_notes": anchor_fallback_notes,
                "summary": {
                    "total_segments": total,
                    "risk_counts": counts,
                    "review_required_count": review_required,
                    "review_required_ratio": round(review_required / total, 4) if total else 0.0,
                    "anomalies": anomalies,
                },
                "segments": saved_segments,
            }
        except Exception:
            await self.repo.update_project_status(project_id, "failed")
            raise
