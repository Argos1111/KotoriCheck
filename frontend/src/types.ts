export type RiskLevel = 'GREEN' | 'YELLOW' | 'RED';
export type SensitivityProfile =
  | 'public_open'
  | 'broadcast_copyrighted'
  | 'confidential_domestic'
  | 'local_only';

export type SpeakerRole =
  | 'speaker'
  | 'subject'
  | 'host'
  | 'interviewer'
  | 'quoted_vtr'
  | 'other'
  | 'unknown'
  | 'multi_speaker';
export type HumanStatus = 'unverified' | 'verified' | 'rejected';

export interface SpeakerTurn {
  speaker_role: Exclude<SpeakerRole, 'multi_speaker'>;
  speaker_name: string;
  text: string;
}

export interface MergeLLMOption {
  id: string;
  display_name: string;
  model: string;
}

export interface Project {
  id: string;
  title: string;
  sensitivity_profile: SensitivityProfile;
  asr_mode: '3-way' | '2-way' | '1-way' | 'none';
  uttered_date: string | null;
  duration_sec: number;
  status: string;
  created_at: string;
  allowed_merge_llms?: MergeLLMOption[];
  policy_decision?: {
    allowed_asr_ids?: string[];
    blocked_asr_reasons?: Record<string, string>;
    allowed_merge_llm_ids?: string[];
    warnings?: string[];
  };
}

export interface NonWhitelistDiff {
  pair: string;
  reason: string;
  severity: 'RED' | 'YELLOW';
  model_a_text: string;
  model_b_text: string;
  flags: string[];
}

export interface SourceAttribution {
  span: string;
  slot_id?: string;
  selected_model?: string;
  supported_by: string[];
}

export interface InferenceCandidate {
  text: string;
  phrase: string;
  confidence_rank: number;
  phonetic_note: string;
  context_reason: string;
}

export interface LLMInference {
  slot_id: string;
  asr_variants: string[];
  candidates: InferenceCandidate[];
  phonetic_distractor: string | null;
  warning: string;
}

export interface Pass2Run {
  id: string;
  segment_id: string;
  padded_start_sec: number;
  padded_end_sec: number;
  clip_wav_path: string;
  denoise_applied: boolean;
  target_candidates: string[];
  distractor_term: string | null;
  baseline_results: Record<string, string>;
  hinted_results: Record<string, string>;
  distractor_results: Record<string, string>;
  eval_status: 'unassisted_match' | 'hint_selective_match' | 'hint_biased' | 'no_match';
  created_at: string;
}

export interface Segment {
  id: string;
  project_id: string;
  seq_index: number;
  start_sec: number;
  end_sec: number;
  haas_text: string;
  whisper_text: string;
  sarashina_text: string;
  anomaly_type: 'none' | 'phantom_suspect' | 'anchor_omission_suspect';
  gap_sec: number | null;
  gap_rms_dbfs: number | null;
  min_kana_sim: number;
  max_kana_sim: number;
  pre_merge_risk: RiskLevel;
  post_merge_risk: RiskLevel;
  non_whitelist_diffs: NonWhitelistDiff[];
  grounded_text: string;
  source_attribution: SourceAttribution[];
  has_llm_inference: boolean;
  llm_inferences: LLMInference[];
  speaker_role: SpeakerRole | null;
  speaker_name: string | null;
  speaker_verified: boolean;
  human_status: HumanStatus;
  final_verified_text: string | null;
  verified_turns: SpeakerTurn[];
  verified_at: string | null;
  // Enriched fields from GET /api/projects/{id}/segments
  playback_coverage: number;
  first_play_completed: boolean;
  linked_claim_ids: string[];
  must_listen: boolean;
  pass2_runs: Pass2Run[];
}

export interface SegmentsResponse {
  project_id: string;
  asr_mode: string;
  summary: {
    total_segments: number;
    risk_counts: Record<RiskLevel, number>;
    verified_count: number;
    review_required_count: number;
    review_required_ratio: number;
  };
  segments: Segment[];
}

export type QuoteVerdict =
  | 'verified_match'
  | 'partial_or_paraphrase'
  | 'contradicted_or_inverted'
  | 'not_found_hallucination_suspect';

export interface QuoteMatchedSegment {
  id: string;
  seq_index: number;
  start_sec: number;
  end_sec: number;
  human_status: HumanStatus;
  speaker_name: string | null;
  post_merge_risk: RiskLevel;
  text: string;
}

export interface QuoteVerifyResult {
  query_quote: string;
  verdict: QuoteVerdict;
  best_lexical_score: number;
  llm_used: boolean;
  llm_model: string | null;
  closest_transcript_excerpt: string;
  explanation: string;
  listen_focus: string;
  all_matched_segments_verified: boolean;
  matched_segments: QuoteMatchedSegment[];
  top_candidates: {
    segment_id: string;
    seq_index: number;
    start_sec: number;
    end_sec: number;
    match_score: number;
    grounded_text: string;
    haas_text: string;
    whisper_text: string;
    sarashina_text: string;
  }[];
}

export interface TranscriptExport {
  project_id: string;
  title: string;
  verified_only: boolean;
  count: number;
  markdown: string;
}

export interface MergeProgress {
  project_id: string;
  phase: 'idle' | 'preparing' | 'running' | 'done' | 'error';
  provider_id: string | null;
  provider_name: string | null;
  model_name: string | null;
  completed_batches: number;
  total_batches: number;
  in_flight_batches: number;
  completed_segments: number;
  total_segments: number;
  inferred_count: number;
  concurrency: number;
  percent: number;
  elapsed_sec: number;
  message: string;
}
