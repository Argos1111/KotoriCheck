from __future__ import annotations

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    sensitivity_profile TEXT NOT NULL,
    asr_mode TEXT NOT NULL,
    uttered_date TEXT,
    source_media_path TEXT NOT NULL,
    normalized_wav_path TEXT NOT NULL,
    compressed_audio_path TEXT,
    duration_sec REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'created',
    policy_decision_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_api_runs (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    provider_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_fingerprint TEXT,
    request_meta_json TEXT NOT NULL,
    raw_response_json TEXT NOT NULL,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_raw_api_runs_project ON raw_api_runs(project_id, stage);

CREATE TABLE IF NOT EXISTS segments (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    seq_index INTEGER NOT NULL,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    haas_text TEXT NOT NULL DEFAULT '',
    whisper_text TEXT NOT NULL DEFAULT '',
    sarashina_text TEXT NOT NULL DEFAULT '',
    haas_words_json TEXT NOT NULL DEFAULT '[]',
    anomaly_type TEXT NOT NULL DEFAULT 'none',
    gap_sec REAL,
    gap_rms_dbfs REAL,
    min_kana_sim REAL NOT NULL DEFAULT 1.0,
    max_kana_sim REAL NOT NULL DEFAULT 1.0,
    pre_merge_risk TEXT NOT NULL DEFAULT 'GREEN',
    post_merge_risk TEXT NOT NULL DEFAULT 'GREEN',
    non_whitelist_diffs_json TEXT NOT NULL DEFAULT '[]',
    diff_slots_json TEXT NOT NULL DEFAULT '[]',
    grounded_text TEXT NOT NULL DEFAULT '',
    source_attribution_json TEXT NOT NULL DEFAULT '[]',
    has_llm_inference INTEGER NOT NULL DEFAULT 0,
    llm_inferences_json TEXT NOT NULL DEFAULT '[]',
    speaker_role TEXT,
    speaker_name TEXT,
    speaker_verified INTEGER NOT NULL DEFAULT 0,
    human_status TEXT NOT NULL DEFAULT 'unverified',
    final_verified_text TEXT,
    verified_turns_json TEXT NOT NULL DEFAULT '[]',
    verified_at TEXT,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_segments_project_seq ON segments(project_id, seq_index);

CREATE TABLE IF NOT EXISTS pass2_runs (
    id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL,
    padded_start_sec REAL NOT NULL,
    padded_end_sec REAL NOT NULL,
    clip_wav_path TEXT NOT NULL,
    denoise_applied INTEGER NOT NULL DEFAULT 0,
    target_candidates_json TEXT NOT NULL DEFAULT '[]',
    distractor_term TEXT,
    baseline_results_json TEXT NOT NULL DEFAULT '{}',
    hinted_results_json TEXT NOT NULL DEFAULT '{}',
    distractor_results_json TEXT NOT NULL DEFAULT '{}',
    eval_status TEXT NOT NULL DEFAULT 'no_match',
    created_at TEXT NOT NULL,
    FOREIGN KEY (segment_id) REFERENCES segments(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS playback_evidences (
    id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL,
    played_start_sec REAL NOT NULL,
    played_end_sec REAL NOT NULL,
    playback_rate REAL NOT NULL DEFAULT 1.0,
    recorded_at TEXT NOT NULL,
    FOREIGN KEY (segment_id) REFERENCES segments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_playback_segment ON playback_evidences(segment_id);

CREATE TABLE IF NOT EXISTS verification_audit_logs (
    id TEXT PRIMARY KEY,
    segment_id TEXT NOT NULL,
    action TEXT NOT NULL,
    before_text TEXT,
    after_text TEXT,
    before_speaker TEXT,
    after_speaker TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (segment_id) REFERENCES segments(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_audit_segment ON verification_audit_logs(segment_id);

CREATE TABLE IF NOT EXISTS claims (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT 'draft',
    segment_ids_json TEXT NOT NULL DEFAULT '[]',
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    speaker_name TEXT,
    uttered_date TEXT,
    claim_text TEXT NOT NULL,
    anonymized_query_text TEXT,
    surrounding_context TEXT,
    claim_type TEXT NOT NULL DEFAULT 'fact',
    all_segments_verified INTEGER NOT NULL DEFAULT 0,
    is_stale INTEGER NOT NULL DEFAULT 0,
    human_final_verdict TEXT,
    human_final_note TEXT,
    human_decided_at TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_claims_project ON claims(project_id, stage);

CREATE TABLE IF NOT EXISTS evidence_snapshots (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL,
    source_url TEXT NOT NULL,
    domain TEXT NOT NULL,
    http_status INTEGER,
    fetch_status TEXT NOT NULL,
    extracted_text TEXT,
    snapshot_sha256 TEXT,
    fetched_at TEXT NOT NULL,
    FOREIGN KEY (claim_id) REFERENCES claims(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS factcheck_results (
    id TEXT PRIMARY KEY,
    claim_id TEXT NOT NULL,
    role TEXT NOT NULL,
    model_provider TEXT NOT NULL,
    jfc_verdict TEXT NOT NULL,
    is_misleading_context INTEGER NOT NULL DEFAULT 0,
    reasoning_summary TEXT NOT NULL,
    thinking_trace TEXT,
    cited_excerpts_json TEXT NOT NULL DEFAULT '[]',
    all_citations_matched INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (claim_id) REFERENCES claims(id) ON DELETE CASCADE
);
"""
