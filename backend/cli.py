from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path

# Allow running directly via `uv run python backend/cli.py ...`
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adapters.asr_adapters import create_asr_adapter  # noqa: E402
from app.config import load_settings  # noqa: E402
from app.db.repository import Repository  # noqa: E402
from app.policy import SensitivityProfile, evaluate_policy  # noqa: E402
from app.services.claim_extractor import ClaimExtractorService  # noqa: E402
from app.services.llm_merger import LLMMergerService  # noqa: E402
from app.services.media import normalize_media  # noqa: E402
from app.services.pass1_runner import Pass1Runner  # noqa: E402
from app.services.pass2_runner import Pass2Runner  # noqa: E402


async def cmd_policy(args: argparse.Namespace) -> None:
    settings = load_settings(args.config)
    decision = evaluate_policy(
        settings,
        SensitivityProfile(args.profile),
        require_api_keys=args.require_api_keys,
    )
    print(json.dumps(decision.model_dump(), ensure_ascii=False, indent=2))


def _probe_openai_endpoint_sync(base_url: str, api_key: str, timeout_sec: float = 8.0) -> dict:
    import httpx

    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = f"{base_url.rstrip('/')}/models"
    try:
        with httpx.Client(timeout=timeout_sec) as client:
            resp = client.get(url, headers=headers)
        info: dict = {"reachable": resp.status_code < 500, "http_status": resp.status_code}
        if resp.status_code == 200:
            try:
                body = resp.json()
                data = body.get("data") if isinstance(body, dict) else None
                if isinstance(data, list):
                    info["available_models"] = [
                        m.get("id") for m in data[:10] if isinstance(m, dict) and m.get("id")
                    ]
            except Exception:
                pass
        return info
    except Exception as exc:
        return {"reachable": False, "error": str(exc)}


def cmd_health(args: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor

    settings = load_settings(args.config)
    with ThreadPoolExecutor(max_workers=6) as pool:
        asr_futs = {
            pid: pool.submit(_probe_openai_endpoint_sync, cfg.base_url, cfg.get_api_key())
            for pid, cfg in settings.asr_providers.items()
        }
        llm_futs = {
            pid: pool.submit(_probe_openai_endpoint_sync, cfg.base_url, cfg.get_api_key())
            for pid, cfg in settings.llm_providers.items()
        }

        asr_out = {}
        for pid, cfg in settings.asr_providers.items():
            asr_out[pid] = {
                "display_name": cfg.display_name,
                "base_url": cfg.base_url,
                "configured_model": cfg.model,
                "api_key_configured": bool(cfg.get_api_key())
                or cfg.data_policy.execution_axis == "local",
                **asr_futs[pid].result(),
            }

        llm_out = {}
        for pid, cfg in settings.llm_providers.items():
            llm_out[pid] = {
                "display_name": cfg.display_name,
                "base_url": cfg.base_url,
                "configured_model": cfg.model,
                "api_key_configured": bool(cfg.get_api_key())
                or cfg.data_policy.execution_axis == "local",
                **llm_futs[pid].result(),
            }

    print(json.dumps({"asr_providers": asr_out, "llm_providers": llm_out}, ensure_ascii=False, indent=2))


async def cmd_pass1(args: argparse.Namespace) -> None:
    settings = load_settings(args.config)
    repo = Repository(settings.resolve_path(settings.app.sqlite_path))
    await repo.init()

    profile = SensitivityProfile(args.profile)
    policy = evaluate_policy(settings, profile, require_api_keys=args.require_api_keys)

    proj_id = f"proj_{uuid.uuid4().hex[:12]}"
    proj_dir = settings.resolve_path(settings.app.data_dir) / "projects" / proj_id
    normalized = normalize_media(args.audio, proj_dir, ffmpeg_bin=settings.app.ffmpeg_bin)

    await repo.create_project(
        project_id=proj_id,
        title=args.title or Path(args.audio).stem,
        sensitivity_profile=profile.value,
        asr_mode=policy.asr_mode,
        uttered_date=args.uttered_date,
        source_media_path=str(Path(args.audio).resolve()),
        normalized_wav_path=str(normalized.normalized_wav_path),
        compressed_audio_path=str(normalized.compressed_audio_path),
        duration_sec=normalized.duration_sec,
        policy_decision=policy.model_dump(),
    )

    runner = Pass1Runner(settings, repo)
    result = await runner.run_project_pass1(
        proj_id,
        whisper_mode=args.whisper_mode,
        require_api_keys=args.require_api_keys,
    )

    output_json = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(output_json, encoding="utf-8")
        print(f"Saved Pass 1 report to {args.out}")
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    else:
        print(output_json)


async def cmd_merge(args: argparse.Namespace) -> None:
    settings = load_settings(args.config)
    repo = Repository(settings.resolve_path(settings.app.sqlite_path))
    await repo.init()

    merger = LLMMergerService(settings, repo)
    seg_ids = [s.strip() for s in args.segments.split(",") if s.strip()] if args.segments else None
    res = await merger.run_project_merge(
        args.project_id,
        provider_id=args.provider,
        segment_ids=seg_ids,
        include_green=args.include_green,
    )
    if args.extract_claims:
        extractor = ClaimExtractorService(settings, repo)
        res["draft_claims"] = await extractor.extract_draft_claims(
            args.project_id, provider_id=args.provider
        )

    out_json = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(out_json, encoding="utf-8")
        print(f"Saved merge report to {args.out}")
        print(
            json.dumps(
                {
                    "project_id": res["project_id"],
                    "llm_provider": res["llm_provider"],
                    "model_name": res["model_name"],
                    "merged_count": res["merged_count"],
                    "inferred_count": res["inferred_count"],
                    "post_merge_risk_counts": res["post_merge_risk_counts"],
                    "draft_claims_count": len(res.get("draft_claims", [])),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(out_json)


async def cmd_recheck(args: argparse.Namespace) -> None:
    settings = load_settings(args.config)
    repo = Repository(settings.resolve_path(settings.app.sqlite_path))
    await repo.init()

    runner = Pass2Runner(settings, repo)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
    res = await runner.run_segment_recheck(
        args.segment_id,
        padding_sec=args.padding,
        denoise=args.denoise,
        target_candidates=targets,
        distractor_term=args.distractor,
        biasing_threshold=args.biasing_threshold,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="KotoriCheck CLI — 国産AI×マルチエンジン 音声文字起こし・照合ツール")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_pol = sub.add_parser("policy-check", help="Preview allowed/blocked providers for a sensitivity profile")
    p_pol.add_argument(
        "--profile",
        choices=[p.value for p in SensitivityProfile],
        default=SensitivityProfile.PUBLIC_OPEN.value,
    )
    p_pol.add_argument("--require-api-keys", action="store_true")

    sub.add_parser("health", help="Check ASR and LLM provider reachability and configuration")

    p_p1 = sub.add_parser("pass1", help="Run Pass 1 independent multi-ASR + alignment + risk analysis")
    p_p1.add_argument("--audio", required=True, help="Input audio/video file path")
    p_p1.add_argument("--title", default=None, help="Project title")
    p_p1.add_argument(
        "--profile",
        choices=[p.value for p in SensitivityProfile],
        default=SensitivityProfile.PUBLIC_OPEN.value,
    )
    p_p1.add_argument("--uttered-date", default=None, help="Utterance date (YYYY-MM-DD)")
    p_p1.add_argument("--whisper-mode", choices=["chunked_30s", "whole_compressed"], default=None)
    p_p1.add_argument("--require-api-keys", action="store_true")
    p_p1.add_argument("--out", default=None, help="Output JSON report path")

    p_m = sub.add_parser("merge", help="Run Stage 2 LLM slot-selection merge + warning-flagged inference")
    p_m.add_argument("--project-id", required=True, help="Project ID in SQLite")
    p_m.add_argument("--provider", default=None, help="LLM provider ID override (default: local_llmjp)")
    p_m.add_argument("--segments", default=None, help="Comma-separated segment IDs to merge")
    p_m.add_argument("--include-green", action="store_true")
    p_m.add_argument("--extract-claims", action="store_true")
    p_m.add_argument("--out", default=None)

    p_p2 = sub.add_parser("recheck", help="Run Pass 2 3-condition recheck (baseline / hinted / distractor)")
    p_p2.add_argument("--segment-id", required=True, help="Segment ID to recheck")
    p_p2.add_argument("--padding", type=float, default=2.0)
    p_p2.add_argument("--denoise", action="store_true")
    p_p2.add_argument("--targets", default=None, help="Comma-separated candidate terms")
    p_p2.add_argument("--distractor", default=None, help="Phonetic distractor term")
    p_p2.add_argument("--biasing-threshold", type=float, default=None)

    args = parser.parse_args()
    if args.command == "policy-check":
        asyncio.run(cmd_policy(args))
    elif args.command == "health":
        cmd_health(args)
    elif args.command == "pass1":
        asyncio.run(cmd_pass1(args))
    elif args.command == "merge":
        asyncio.run(cmd_merge(args))
    elif args.command == "recheck":
        asyncio.run(cmd_recheck(args))


if __name__ == "__main__":
    main()
