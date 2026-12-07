import type {
  HumanStatus,
  MergeProgress,
  Pass2Run,
  Project,
  QuoteVerifyResult,
  SegmentsResponse,
  SensitivityProfile,
  SpeakerRole,
  SpeakerTurn,
  TranscriptExport,
} from './types';

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => apiFetch<Record<string, unknown>>('/api/health'),

  listProjects: () => apiFetch<Project[]>('/api/projects'),

  createProject: (params: {
    file: File;
    title: string;
    sensitivity_profile: SensitivityProfile;
    uttered_date?: string;
  }) => {
    const form = new FormData();
    form.append('file', params.file);
    form.append('title', params.title);
    form.append('sensitivity_profile', params.sensitivity_profile);
    if (params.uttered_date) form.append('uttered_date', params.uttered_date);
    return apiFetch<Project>('/api/projects', { method: 'POST', body: form });
  },

  runPass1: (projectId: string, whisperMode: 'chunked_30s' | 'whole_compressed' = 'chunked_30s') =>
    apiFetch<SegmentsResponse>(`/api/projects/${projectId}/transcribe`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ whisper_mode: whisperMode }),
    }),

  runMerge: (projectId: string, includeGreen = false, providerId?: string) =>
    apiFetch<{
      merged_count: number;
      inferred_count: number;
      llm_provider?: string;
      model_name?: string;
    }>(
      `/api/projects/${projectId}/merge`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          include_green: includeGreen,
          extract_draft_claims: false,
          ...(providerId ? { provider_id: providerId } : {}),
        }),
      }
    ),

  getMergeProgress: (projectId: string) =>
    apiFetch<MergeProgress>(`/api/projects/${projectId}/merge/progress`),

  getSegments: (projectId: string) =>
    apiFetch<SegmentsResponse>(`/api/projects/${projectId}/segments`),

  verifyQuote: (projectId: string, queryQuote: string, useLlm = true) =>
    apiFetch<QuoteVerifyResult>(`/api/projects/${projectId}/verify-quote`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query_quote: queryQuote, use_llm: useLlm }),
    }),

  exportTranscript: (projectId: string, verifiedOnly = false) =>
    apiFetch<TranscriptExport>(
      `/api/projects/${projectId}/export-transcript?verified_only=${verifiedOnly ? 'true' : 'false'}`
    ),

  renameSpeaker: (projectId: string, oldName: string, newName: string) =>
    apiFetch<{ updated_segment_count: number }>(`/api/projects/${projectId}/speakers/rename`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ old_name: oldName, new_name: newName }),
    }),

  recordPlayback: (
    segmentId: string,
    playedStartSec: number,
    playedEndSec: number,
    playbackRate = 1.0
  ) =>
    apiFetch<{ id: string; segment_id: string; coverage: number; first_play_completed: boolean }>(
      `/api/segments/${segmentId}/playback`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          played_start_sec: playedStartSec,
          played_end_sec: playedEndSec,
          playback_rate: playbackRate,
        }),
      }
    ),

  runPass2Recheck: (
    segmentId: string,
    body: {
      padding_sec?: number;
      denoise?: boolean;
      target_candidates?: string[];
      distractor_term?: string;
    }
  ) =>
    apiFetch<Pass2Run>(`/api/segments/${segmentId}/recheck`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  verifySegment: (
    segmentId: string,
    body: {
      human_status: HumanStatus;
      final_verified_text?: string | null;
      speaker_role?: SpeakerRole | null;
      speaker_name?: string | null;
      speaker_verified: boolean;
      verified_turns?: SpeakerTurn[];
    }
  ) =>
    apiFetch(`/api/segments/${segmentId}/verify`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
};
