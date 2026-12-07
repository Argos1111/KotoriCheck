from __future__ import annotations

import logging
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.adapters.asr_adapters import create_asr_adapter
from app.adapters.llm_adapters import OpenAICompatibleLLMAdapter
from app.config import Settings, load_settings
from app.db.repository import Repository
from app.policy import SensitivityProfile, evaluate_policy
from app.services.claim_extractor import ClaimExtractorService
from app.services.llm_merger import LLMMergerService
from app.services.media import normalize_media
from app.services.pass1_runner import Pass1Runner, ProviderExecutionError
from app.services.pass2_runner import Pass2Runner
from app.services.quote_verifier import QuoteVerifierService

logger = logging.getLogger(__name__)


class PolicyPreviewRequest(BaseModel):
    sensitivity_profile: SensitivityProfile = SensitivityProfile.PUBLIC_OPEN
    require_api_keys: bool = False


class TranscribeRequest(BaseModel):
    whisper_mode: Literal["chunked_30s", "whole_compressed"] | None = None
    require_api_keys: bool = False


class MergeRequest(BaseModel):
    provider_id: str | None = None
    segment_ids: list[str] | None = None
    include_green: bool = False
    extract_draft_claims: bool = False


class VerifyQuoteRequest(BaseModel):
    query_quote: str = Field(..., min_length=1)
    use_llm: bool = True
    provider_id: str | None = None


class BatchRenameSpeakerRequest(BaseModel):
    old_name: str = Field(..., min_length=1)
    new_name: str = Field(..., min_length=1)
    new_role: Literal["speaker", "subject", "host", "interviewer", "quoted_vtr", "other", "unknown"] | None = None


class DraftClaimsRequest(BaseModel):
    provider_id: str | None = None


class FinalizeClaimRequest(BaseModel):
    provider_id: str | None = None


class RecheckRequest(BaseModel):
    padding_sec: float = Field(2.0, ge=0.5, le=10.0)
    denoise: bool = False
    target_candidates: list[str] | None = None
    distractor_term: str | None = None
    biasing_threshold: float | None = Field(None, ge=0.0, le=1.0)


class PlaybackRequest(BaseModel):
    played_start_sec: float = Field(..., ge=0.0)
    played_end_sec: float = Field(..., ge=0.0)
    playback_rate: float = Field(1.0, gt=0.0, le=4.0)


class SpeakerTurnInput(BaseModel):
    speaker_role: Literal[
        "speaker", "subject", "host", "interviewer", "quoted_vtr", "other", "unknown"
    ] = "speaker"
    speaker_name: str = ""
    text: str = ""


class VerifySegmentRequest(BaseModel):
    human_status: Literal["verified", "rejected", "unverified"] = "verified"
    final_verified_text: str | None = None
    speaker_role: Literal[
        "speaker", "subject", "host", "interviewer", "quoted_vtr", "other", "unknown", "multi_speaker"
    ] | None = None
    speaker_name: str | None = None
    speaker_verified: bool = False
    verified_turns: list[SpeakerTurnInput] | None = None


def create_app(
    settings: Settings | None = None,
    adapters_override: dict[str, Any] | None = None,
    llm_adapter_override: OpenAICompatibleLLMAdapter | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    db_path = cfg.resolve_path(cfg.app.sqlite_path)
    data_dir = cfg.resolve_path(cfg.app.data_dir)
    repo = Repository(db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        data_dir.mkdir(parents=True, exist_ok=True)
        await repo.init()
        yield

    app = FastAPI(
        title="KotoriCheck API",
        version="0.2.0",
        description="KotoriCheck — 国産AI×マルチエンジン 音声文字起こし・照合ツール",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.repo = repo
    app.state.adapters_override = adapters_override or {}
    app.state.llm_adapter_override = llm_adapter_override
    app.state.merge_progress = {}

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        asr_status = {}
        for pid, pcfg in cfg.asr_providers.items():
            adapter = app.state.adapters_override.get(pid) or create_asr_adapter(pid, pcfg)
            asr_status[pid] = {
                **(await adapter.health_check()),
                "data_policy": pcfg.data_policy.model_dump(),
            }
        return {
            "status": "ok",
            "asr_providers": asr_status,
            "llm_providers": {
                pid: {
                    "display_name": lcfg.display_name,
                    "model": lcfg.model,
                    "base_url": lcfg.base_url,
                    "enabled": lcfg.enabled,
                    "default_for_merge": lcfg.default_for_merge,
                    "data_policy": lcfg.data_policy.model_dump(),
                }
                for pid, lcfg in cfg.llm_providers.items()
            },
        }

    @app.post("/api/policy/preview")
    async def policy_preview(req: PolicyPreviewRequest) -> dict[str, Any]:
        decision = evaluate_policy(cfg, req.sensitivity_profile, require_api_keys=req.require_api_keys)
        return decision.model_dump()

    def _attach_live_merge_llms(proj: dict[str, Any]) -> dict[str, Any]:
        live_pol = evaluate_policy(cfg, proj["sensitivity_profile"])
        proj["allowed_merge_llms"] = [
            {
                "id": pid,
                "display_name": cfg.llm_providers[pid].display_name,
                "model": cfg.llm_providers[pid].model,
            }
            for pid in live_pol.allowed_merge_llm_ids
            if pid in cfg.llm_providers
        ]
        return proj

    @app.post("/api/projects")
    async def create_project(
        file: UploadFile = File(...),
        title: str = Form("無題プロジェクト"),
        sensitivity_profile: SensitivityProfile = Form(SensitivityProfile.PUBLIC_OPEN),
        uttered_date: str | None = Form(None),
    ) -> dict[str, Any]:
        proj_id = f"proj_{uuid.uuid4().hex[:12]}"
        proj_dir = data_dir / "projects" / proj_id
        proj_dir.mkdir(parents=True, exist_ok=True)

        safe_name = Path(file.filename or "upload.wav").name
        source_path = proj_dir / f"source_{safe_name}"
        with source_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        try:
            normalized = normalize_media(
                source_path,
                proj_dir,
                ffmpeg_bin=cfg.app.ffmpeg_bin,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"音声の正規化に失敗しました: {exc}") from exc

        policy = evaluate_policy(cfg, sensitivity_profile)
        project = await repo.create_project(
            project_id=proj_id,
            title=title,
            sensitivity_profile=sensitivity_profile.value,
            asr_mode=policy.asr_mode,
            uttered_date=uttered_date,
            source_media_path=str(source_path),
            normalized_wav_path=str(normalized.normalized_wav_path),
            compressed_audio_path=str(normalized.compressed_audio_path),
            duration_sec=normalized.duration_sec,
            policy_decision=policy.model_dump(),
        )
        return _attach_live_merge_llms(project)

    @app.get("/api/projects")
    async def list_projects() -> list[dict[str, Any]]:
        return [_attach_live_merge_llms(p) for p in await repo.list_projects()]

    @app.get("/api/projects/{project_id}")
    async def get_project(project_id: str) -> dict[str, Any]:
        proj = await repo.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return _attach_live_merge_llms(proj)

    @app.post("/api/projects/{project_id}/transcribe")
    async def transcribe_project(
        project_id: str,
        req: TranscribeRequest | None = None,
    ) -> dict[str, Any]:
        body = req or TranscribeRequest()
        runner = Pass1Runner(cfg, repo, adapters_override=app.state.adapters_override)
        try:
            return await runner.run_project_pass1(
                project_id,
                whisper_mode=body.whisper_mode,
                require_api_keys=body.require_api_keys,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ProviderExecutionError as exc:
            logger.error("Pass 1 provider error on %s: %s", project_id, exc)
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            logger.exception("Pass 1 HTTP error on %s", project_id)
            raise HTTPException(
                status_code=502,
                detail=f"外部/ローカルASRとの通信エラー ({type(exc).__name__}): {exc}",
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during Pass 1 on %s", project_id)
            raise HTTPException(
                status_code=500,
                detail=f"文字起こし処理で予期しないエラーが発生しました ({type(exc).__name__}): {exc}",
            ) from exc

    @app.get("/api/projects/{project_id}/merge/progress")
    async def get_merge_progress(project_id: str) -> dict[str, Any]:
        entry = app.state.merge_progress.get(project_id)
        if entry:
            return entry
        return {
            "project_id": project_id,
            "phase": "idle",
            "provider_id": None,
            "provider_name": None,
            "model_name": None,
            "completed_batches": 0,
            "total_batches": 0,
            "in_flight_batches": 0,
            "completed_segments": 0,
            "total_segments": 0,
            "inferred_count": 0,
            "concurrency": 0,
            "percent": 0,
            "elapsed_sec": 0.0,
            "message": "",
        }

    @app.post("/api/projects/{project_id}/merge")
    async def merge_project_segments(
        project_id: str,
        req: MergeRequest | None = None,
    ) -> dict[str, Any]:
        body = req or MergeRequest()
        merger = LLMMergerService(cfg, repo, llm_adapter_override=app.state.llm_adapter_override)
        app.state.merge_progress[project_id] = {
            "project_id": project_id,
            "phase": "preparing",
            "provider_id": body.provider_id,
            "provider_name": None,
            "model_name": None,
            "completed_batches": 0,
            "total_batches": 0,
            "in_flight_batches": 0,
            "completed_segments": 0,
            "total_segments": 0,
            "inferred_count": 0,
            "concurrency": 0,
            "percent": 0,
            "elapsed_sec": 0.0,
            "message": "AI照合を準備しています...",
        }

        def _on_progress(state: dict[str, Any]) -> None:
            app.state.merge_progress[project_id] = state

        try:
            merge_res = await merger.run_project_merge(
                project_id,
                provider_id=body.provider_id,
                segment_ids=body.segment_ids,
                include_green=body.include_green,
                progress_callback=_on_progress,
            )
        except ValueError as exc:
            app.state.merge_progress[project_id] = {
                **app.state.merge_progress.get(project_id, {}),
                "phase": "error",
                "message": str(exc),
            }
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            app.state.merge_progress[project_id] = {
                **app.state.merge_progress.get(project_id, {}),
                "phase": "error",
                "message": str(exc),
            }
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            logger.exception("LLM merge HTTP error on %s", project_id)
            msg = f"AI照合プロバイダとの通信エラー ({type(exc).__name__}): {exc}"
            app.state.merge_progress[project_id] = {
                **app.state.merge_progress.get(project_id, {}),
                "phase": "error",
                "message": msg,
            }
            raise HTTPException(status_code=502, detail=msg) from exc
        except Exception as exc:
            logger.exception("Unexpected error during LLM merge on %s", project_id)
            msg = f"AI照合処理で予期しないエラーが発生しました ({type(exc).__name__}): {exc}"
            app.state.merge_progress[project_id] = {
                **app.state.merge_progress.get(project_id, {}),
                "phase": "error",
                "message": msg,
            }
            raise HTTPException(status_code=500, detail=msg) from exc

        draft_claims: list[dict[str, Any]] = []
        if body.extract_draft_claims:
            extractor = ClaimExtractorService(
                cfg, repo, llm_adapter_override=app.state.llm_adapter_override
            )
            draft_claims = await extractor.extract_draft_claims(
                project_id, provider_id=body.provider_id
            )

        await repo.update_project_status(project_id, "merged")
        return {**merge_res, "draft_claims": draft_claims}

    @app.post("/api/projects/{project_id}/claims/draft")
    async def extract_draft_claims(
        project_id: str,
        req: DraftClaimsRequest | None = None,
    ) -> list[dict[str, Any]]:
        body = req or DraftClaimsRequest()
        extractor = ClaimExtractorService(
            cfg, repo, llm_adapter_override=app.state.llm_adapter_override
        )
        try:
            return await extractor.extract_draft_claims(project_id, provider_id=body.provider_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/projects/{project_id}/claims")
    async def list_project_claims(project_id: str) -> list[dict[str, Any]]:
        proj = await repo.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        claims = await repo.list_claims(project_id)
        segs = {s["id"]: s for s in await repo.list_segments(project_id)}
        enriched = []
        for c in claims:
            linked = [segs[sid] for sid in c["segment_ids"] if sid in segs]
            verified_count = sum(
                1 for s in linked if s["human_status"] == "verified" and s["speaker_verified"]
            )
            c["verified_segment_count"] = verified_count
            c["total_segment_count"] = len(linked)
            c["ready_to_finalize"] = len(linked) > 0 and verified_count == len(linked)
            enriched.append(c)
        return enriched

    @app.post("/api/claims/{claim_id}/finalize")
    async def finalize_claim(
        claim_id: str,
        req: FinalizeClaimRequest | None = None,
    ) -> dict[str, Any]:
        body = req or FinalizeClaimRequest()
        extractor = ClaimExtractorService(
            cfg, repo, llm_adapter_override=app.state.llm_adapter_override
        )
        try:
            return await extractor.finalize_claim(claim_id, provider_id=body.provider_id)
        except ValueError as exc:
            msg = str(exc)
            code = 404 if "not found" in msg.lower() else 400
            raise HTTPException(status_code=code, detail=msg) from exc

    @app.get("/api/projects/{project_id}/segments")
    async def get_project_segments(project_id: str) -> dict[str, Any]:
        proj = await repo.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")

        segs = await repo.list_segments(project_id)
        playback_map = await repo.get_project_playback_map(project_id)
        pass2_map = await repo.list_project_pass2_runs(project_id)
        claims = await repo.list_claims(project_id)

        seg_to_claims: dict[str, list[str]] = {}
        for c in claims:
            for sid in c["segment_ids"]:
                seg_to_claims.setdefault(sid, []).append(c["id"])

        counts = {"GREEN": 0, "YELLOW": 0, "RED": 0}
        verified_count = 0
        for s in segs:
            r = s.get("post_merge_risk", "GREEN")
            if r in counts:
                counts[r] += 1
            if s.get("human_status") == "verified":
                verified_count += 1
            cov = playback_map.get(s["id"], 0.0)
            linked_cids = seg_to_claims.get(s["id"], [])
            s["playback_coverage"] = cov
            s["first_play_completed"] = cov >= 0.95
            s["linked_claim_ids"] = linked_cids
            s["must_listen"] = (
                s.get("post_merge_risk") == "RED"
                or bool(s.get("has_llm_inference"))
                or len(linked_cids) > 0
            )
            s["pass2_runs"] = pass2_map.get(s["id"], [])

        total = len(segs)
        review_req = counts["YELLOW"] + counts["RED"]
        return {
            "project_id": project_id,
            "asr_mode": proj["asr_mode"],
            "summary": {
                "total_segments": total,
                "risk_counts": counts,
                "verified_count": verified_count,
                "review_required_count": review_req,
                "review_required_ratio": round(review_req / total, 4) if total else 0.0,
            },
            "segments": segs,
        }

    @app.get("/api/projects/{project_id}/raw-runs")
    async def get_project_raw_runs(project_id: str) -> list[dict[str, Any]]:
        proj = await repo.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        return await repo.list_raw_api_runs(project_id)

    @app.get("/api/projects/{project_id}/audio")
    async def get_project_audio(project_id: str):
        proj = await repo.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        audio_path = Path(proj.get("compressed_audio_path") or proj["normalized_wav_path"])
        if not audio_path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found")
        media_type = "audio/mpeg" if audio_path.suffix.lower() == ".mp3" else "audio/wav"
        return FileResponse(audio_path, media_type=media_type)

    @app.post("/api/segments/{segment_id}/recheck")
    async def recheck_segment_pass2(
        segment_id: str,
        req: RecheckRequest | None = None,
    ) -> dict[str, Any]:
        body = req or RecheckRequest()
        runner = Pass2Runner(cfg, repo, adapters_override=app.state.adapters_override)
        try:
            return await runner.run_segment_recheck(
                segment_id,
                padding_sec=body.padding_sec,
                denoise=body.denoise,
                target_candidates=body.target_candidates,
                distractor_term=body.distractor_term,
                biasing_threshold=body.biasing_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPError as exc:
            logger.exception("Pass 2 HTTP error on %s", segment_id)
            raise HTTPException(
                status_code=502,
                detail=f"再認識プロバイダとの通信エラー ({type(exc).__name__}): {exc}",
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected error during Pass 2 on %s", segment_id)
            raise HTTPException(
                status_code=500,
                detail=f"再認識処理で予期しないエラーが発生しました ({type(exc).__name__}): {exc}",
            ) from exc

    @app.get("/api/segments/{segment_id}/pass2")
    async def list_segment_pass2(segment_id: str) -> list[dict[str, Any]]:
        seg = await repo.get_segment(segment_id)
        if not seg:
            raise HTTPException(status_code=404, detail="Segment not found")
        return await repo.list_pass2_runs(segment_id)

    @app.get("/api/pass2/{run_id}/clip")
    async def get_pass2_clip(run_id: str):
        run = await repo.get_pass2_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Pass 2 run not found")
        clip_path = Path(run["clip_wav_path"])
        if not clip_path.exists():
            raise HTTPException(status_code=404, detail="Clip WAV not found")
        return FileResponse(clip_path, media_type="audio/wav")

    @app.post("/api/segments/{segment_id}/playback")
    async def record_segment_playback(segment_id: str, req: PlaybackRequest) -> dict[str, Any]:
        try:
            res = await repo.record_playback(
                segment_id=segment_id,
                played_start_sec=req.played_start_sec,
                played_end_sec=req.played_end_sec,
                playback_rate=req.playback_rate,
            )
            res["first_play_completed"] = res["coverage"] >= 0.95
            return res
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.patch("/api/segments/{segment_id}/verify")
    async def verify_segment(segment_id: str, req: VerifySegmentRequest) -> dict[str, Any]:
        try:
            turns_payload = (
                [t.model_dump() for t in req.verified_turns]
                if req.verified_turns is not None
                else None
            )
            return await repo.verify_segment(
                segment_id=segment_id,
                human_status=req.human_status,
                final_verified_text=req.final_verified_text,
                speaker_role=req.speaker_role,
                speaker_name=req.speaker_name,
                speaker_verified=req.speaker_verified,
                verified_turns=turns_payload,
            )
        except ValueError as exc:
            msg = str(exc)
            code = 404 if "not found" in msg.lower() else 400
            raise HTTPException(status_code=code, detail=msg) from exc

    @app.get("/api/segments/{segment_id}/audit-logs")
    async def list_segment_audit_logs(segment_id: str) -> list[dict[str, Any]]:
        seg = await repo.get_segment(segment_id)
        if not seg:
            raise HTTPException(status_code=404, detail="Segment not found")
        return await repo.list_audit_logs(segment_id)

    @app.post("/api/projects/{project_id}/speakers/rename")
    async def rename_speaker_in_project(
        project_id: str,
        req: BatchRenameSpeakerRequest,
    ) -> dict[str, Any]:
        proj = await repo.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        try:
            return await repo.rename_speaker_in_project(
                project_id=project_id,
                old_name=req.old_name,
                new_name=req.new_name,
                new_role=req.new_role,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/projects/{project_id}/verify-quote")
    async def verify_quote_existence(
        project_id: str,
        req: VerifyQuoteRequest,
    ) -> dict[str, Any]:
        verifier = QuoteVerifierService(
            cfg, repo, llm_adapter_override=app.state.llm_adapter_override
        )
        try:
            return await verifier.verify_quote(
                project_id,
                req.query_quote,
                use_llm=req.use_llm,
                provider_id=req.provider_id,
            )
        except ValueError as exc:
            msg = str(exc)
            code = 404 if "not found" in msg.lower() else 400
            raise HTTPException(status_code=code, detail=msg) from exc

    @app.get("/api/projects/{project_id}/export-transcript")
    async def export_verified_transcript(
        project_id: str,
        verified_only: bool = False,
    ) -> dict[str, Any]:
        proj = await repo.get_project(project_id)
        if not proj:
            raise HTTPException(status_code=404, detail="Project not found")
        segs = await repo.list_segments(project_id)
        playback_map = await repo.get_project_playback_map(project_id)

        def _fmt_ts(sec: float) -> str:
            m = int(sec // 60)
            s = sec % 60
            return f"{m:02d}:{s:05.2f}"

        lines = [
            f"# {proj['title']} — 音声照合トランスクリプト",
            f"- 発言日: {proj.get('uttered_date') or '未設定'} / ASRモード: {proj['asr_mode']} / プロファイル: {proj['sensitivity_profile']}",
            "",
        ]
        items = []
        for s in segs:
            if s["human_status"] == "rejected":
                continue
            if verified_only and s["human_status"] != "verified":
                continue
            cov = playback_map.get(s["id"], 0.0)
            is_ver = s["human_status"] == "verified"
            turns = s.get("verified_turns") or []
            status_tag = f"✅聴取確認済 {int(round(cov * 100))}%" if is_ver else f"⚠️未聴取({s.get('post_merge_risk')})"
            if is_ver and len(turns) > 1:
                lines.append(f"- [{_fmt_ts(s['start_sec'])}–{_fmt_ts(s['end_sec'])}] ({status_tag})")
                for t in turns:
                    t_spk = t.get("speaker_name") or t.get("speaker_role") or "話者未確定"
                    lines.append(f"  - **{t_spk}**: 「{t.get('text', '')}」")
                txt = s.get("final_verified_text") or ""
            else:
                spk = (
                    (turns[0].get("speaker_name") if turns else None)
                    or s.get("speaker_name")
                    or (s.get("speaker_role") or "話者未確定")
                )
                txt = (
                    (turns[0].get("text") if (is_ver and turns) else None)
                    or (s.get("final_verified_text") if is_ver else s.get("grounded_text"))
                    or s.get("haas_text")
                    or ""
                )
                lines.append(f"- [{_fmt_ts(s['start_sec'])}–{_fmt_ts(s['end_sec'])}] **{spk}** ({status_tag}): 「{txt}」")
            items.append(
                {
                    "segment_id": s["id"],
                    "start_sec": s["start_sec"],
                    "end_sec": s["end_sec"],
                    "speaker_role": s.get("speaker_role"),
                    "speaker_name": s.get("speaker_name"),
                    "verified_turns": turns,
                    "human_status": s["human_status"],
                    "playback_coverage": cov,
                    "text": txt,
                }
            )

        return {
            "project_id": project_id,
            "title": proj["title"],
            "verified_only": verified_only,
            "count": len(items),
            "markdown": "\n".join(lines),
            "items": items,
        }

    return app


app = create_app()
