from __future__ import annotations

import asyncio
import subprocess
import uuid
from pathlib import Path
from typing import Any, Literal

from app.adapters.asr_adapters import create_asr_adapter
from app.adapters.base import BaseASRAdapter
from app.config import Settings
from app.db.repository import Repository
from app.policy import evaluate_policy
from app.services.jp_nlp import reading_string
from app.services.media import slice_wav


def _apply_denoise_filter(in_wav: Path, out_wav: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Apply gentle speech band-pass + FFT denoise filter for noisy Pass 2 clips."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(in_wav),
        "-af",
        "highpass=f=100,lowpass=f=7600,afftdn=nf=-25",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg denoise failed: {res.stderr.strip()}")
    return out_wav


def _term_present_in_text(term: str, text: str) -> bool:
    """
    Check whether a candidate/distractor term appears verbatim (NFKC + case-insensitive) in text.
    Do NOT fall back to katakana reading match, because Pass 2 specifically tests kanji/spelling
    disambiguation between homophones (e.g. '中古の軽' vs '中古の経緯' or '計').
    """
    import unicodedata

    t = unicodedata.normalize("NFKC", term).strip().lower()
    body = unicodedata.normalize("NFKC", text).lower()
    if not t or not body:
        return False
    return t in body


def evaluate_pass2_three_conditions(
    *,
    target_candidates: list[str],
    distractor_term: str | None,
    baseline_results: dict[str, str],
    hinted_results: dict[str, str],
    distractor_results: dict[str, str],
) -> Literal["unassisted_match", "hint_selective_match", "hint_biased", "no_match"]:
    """
    Evaluate Pass 2 results across the 3 anti-self-fulfillment conditions (Review Finding #1):
      - unassisted_match: target candidate appears even in Condition A (baseline / no hints)
      - hint_biased: Condition C (phonetic distractor hint) induced the distractor word that was absent in baseline
      - hint_selective_match: target candidate appears in Condition B (hinted) AND Condition C was NOT fooled by distractor
      - no_match: target candidate did not appear in baseline or hinted runs
    """
    if not target_candidates:
        return "no_match"

    def _any_target_in(results: dict[str, str]) -> bool:
        return any(
            _term_present_in_text(cand, txt)
            for cand in target_candidates
            for txt in results.values()
        )

    if _any_target_in(baseline_results):
        return "unassisted_match"

    # Check if distractor hint caused a hallucinated/biased output that wasn't in baseline
    distractor_triggered = False
    if distractor_term and distractor_results:
        distractor_in_baseline = any(
            _term_present_in_text(distractor_term, txt) for txt in baseline_results.values()
        )
        distractor_in_control = any(
            _term_present_in_text(distractor_term, txt) for txt in distractor_results.values()
        )
        if distractor_in_control and not distractor_in_baseline:
            distractor_triggered = True

    if distractor_triggered:
        return "hint_biased"

    if _any_target_in(hinted_results):
        return "hint_selective_match"

    return "no_match"


class Pass2Runner:
    """
    Executes Pass 2 localized re-slicing (+/-2.0s margin, optional denoise) and 3-condition ASR verification:
      Condition A: Baseline (no hints)
      Condition B: Hinted with target candidate(s) (Sarashina keywords + Whisper prompt)
      Condition C: Control with phonetic distractor (detects keyword biasing / self-fulfillment)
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
        return create_asr_adapter(provider_id, self.settings.asr_providers[provider_id])

    def _compute_padded_bounds(
        self, start_sec: float, end_sec: float, duration_sec: float, padding_sec: float
    ) -> tuple[float, float]:
        p_start = max(0.0, start_sec - padding_sec)
        p_end = min(duration_sec, end_sec + padding_sec)
        # Ensure at least 5 seconds (if total duration permits) so context isn't clipped too tight
        if p_end - p_start < 5.0 and duration_sec >= 5.0:
            need = 5.0 - (p_end - p_start)
            p_start = max(0.0, p_start - need / 2.0)
            p_end = min(duration_sec, p_start + 5.0)
        # Strictly clamp to <= 55.0s for Sarashina 60s safety
        if p_end - p_start > 55.0:
            center = (start_sec + end_sec) / 2.0
            p_start = max(0.0, center - 27.5)
            p_end = min(duration_sec, p_start + 55.0)
        return round(p_start, 3), round(p_end, 3)

    async def _run_condition(
        self,
        *,
        project_id: str,
        segment_id: str,
        stage_name: str,
        clip_wav: Path,
        provider_ids: list[str],
        keywords: list[str] | None = None,
        prompt: str | None = None,
        biasing_threshold: float | None = None,
    ) -> dict[str, str]:
        async def _call_one(pid: str) -> tuple[str, str]:
            adapter = self._get_adapter(pid)
            cfg = self.settings.asr_providers[pid]
            kw_arg = keywords if (keywords and cfg.capabilities.supports_keywords) else None
            pr_arg = prompt if (prompt and cfg.capabilities.supports_prompt) else None
            bt_arg = (
                biasing_threshold
                if (kw_arg and cfg.capabilities.supports_biasing_threshold)
                else None
            )
            res = await adapter.transcribe(
                clip_wav,
                language="ja",
                keywords=kw_arg,
                prompt=pr_arg,
                biasing_threshold=bt_arg,
            )
            await self.repo.log_raw_api_run(
                project_id=project_id,
                stage=stage_name,
                provider_id=pid,
                model_name=res.model_name,
                model_fingerprint=res.model_fingerprint,
                request_meta={**res.request_meta, "segment_id": segment_id},
                raw_response=res.raw_response,
                latency_ms=res.latency_ms,
            )
            return pid, res.text

        pairs = await asyncio.gather(*[_call_one(pid) for pid in provider_ids])
        return dict(pairs)

    async def run_segment_recheck(
        self,
        segment_id: str,
        *,
        padding_sec: float = 2.0,
        denoise: bool = False,
        target_candidates: list[str] | None = None,
        distractor_term: str | None = None,
        biasing_threshold: float | None = None,
    ) -> dict[str, Any]:
        seg = await self.repo.get_segment(segment_id)
        if not seg:
            raise ValueError(f"Segment not found: {segment_id}")

        project = await self.repo.get_project(seg["project_id"])
        assert project is not None

        policy = evaluate_policy(self.settings, project["sensitivity_profile"])
        if not policy.allowed_asr_ids:
            raise RuntimeError("No ASR providers allowed under current policy")

        # Auto-populate target_candidates and distractor_term from LLM inferences if omitted
        inferred_cands: list[str] = []
        inferred_distractor: str | None = None
        for inf in seg.get("llm_inferences", []):
            for c in inf.get("candidates", []):
                val = str(c.get("phrase") or c.get("text") or "").strip()
                if val and val not in inferred_cands:
                    inferred_cands.append(val)
                short_val = str(c.get("text") or "").strip()
                if short_val and short_val not in inferred_cands:
                    inferred_cands.append(short_val)
            if not inferred_distractor and inf.get("phonetic_distractor"):
                inferred_distractor = str(inf["phonetic_distractor"]).strip()

        final_targets = (
            [t.strip() for t in target_candidates if t.strip()]
            if target_candidates is not None
            else inferred_cands
        )
        final_distractor = (
            distractor_term.strip() if distractor_term else inferred_distractor
        )

        master_wav = Path(project["normalized_wav_path"])
        p_start, p_end = self._compute_padded_bounds(
            float(seg["start_sec"]),
            float(seg["end_sec"]),
            float(project["duration_sec"]),
            padding_sec,
        )

        p2_dir = master_wav.parent / "pass2_clips"
        p2_dir.mkdir(parents=True, exist_ok=True)
        clip_uid = uuid.uuid4().hex[:8]
        raw_clip = p2_dir / f"{segment_id}_{clip_uid}.wav"
        slice_wav(master_wav, p_start, p_end, raw_clip)

        final_clip = raw_clip
        if denoise:
            denoised_clip = p2_dir / f"{segment_id}_{clip_uid}_denoised.wav"
            final_clip = _apply_denoise_filter(
                raw_clip, denoised_clip, ffmpeg_bin=self.settings.app.ffmpeg_bin
            )

        # Condition A: Baseline (no hints) across all allowed ASR providers
        baseline_results = await self._run_condition(
            project_id=project["id"],
            segment_id=segment_id,
            stage_name="pass2_baseline",
            clip_wav=final_clip,
            provider_ids=policy.allowed_asr_ids,
        )

        # Restrict keyword-list injection (Condition B/C) to providers with dedicated keyword biasing
        # (e.g. Sarashina3.2 ASR). Passing raw word lists into Whisper's `prompt` degrades decoding on short clips.
        hint_capable = [
            pid
            for pid in policy.allowed_asr_ids
            if self.settings.asr_providers[pid].capabilities.supports_keywords
        ]

        hinted_results: dict[str, str] = {}
        distractor_results: dict[str, str] = {}

        if final_targets and hint_capable:
            hinted_results = await self._run_condition(
                project_id=project["id"],
                segment_id=segment_id,
                stage_name="pass2_hinted",
                clip_wav=final_clip,
                provider_ids=hint_capable,
                keywords=final_targets,
                biasing_threshold=biasing_threshold,
            )

        if final_distractor and hint_capable:
            distractor_results = await self._run_condition(
                project_id=project["id"],
                segment_id=segment_id,
                stage_name="pass2_distractor",
                clip_wav=final_clip,
                provider_ids=hint_capable,
                keywords=[final_distractor],
                biasing_threshold=biasing_threshold,
            )

        eval_status = evaluate_pass2_three_conditions(
            target_candidates=final_targets,
            distractor_term=final_distractor,
            baseline_results=baseline_results,
            hinted_results=hinted_results,
            distractor_results=distractor_results,
        )

        return await self.repo.save_pass2_run(
            segment_id=segment_id,
            padded_start_sec=p_start,
            padded_end_sec=p_end,
            clip_wav_path=str(final_clip),
            denoise_applied=denoise,
            target_candidates=final_targets,
            distractor_term=final_distractor,
            baseline_results=baseline_results,
            hinted_results=hinted_results,
            distractor_results=distractor_results,
            eval_status=eval_status,
        )
