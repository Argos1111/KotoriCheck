import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  EyeOff,
  Lock,
  Plus,
  Scissors,
  Sparkles,
  Trash2,
  Users,
  Volume2,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import type { RiskLevel, Segment, SpeakerTurn } from '../types';
import { Pass2CompareDrawer } from './Pass2CompareDrawer';

const RISK_LABEL: Record<RiskLevel, string> = {
  RED: '要確認',
  YELLOW: '表現差',
  GREEN: '一致',
};

const DIFF_FLAG_LABEL: Record<string, string> = {
  sentence_final_predicate_diff: '文末表現',
  number_diff: '数値',
  homophone_kanji_diff: '同音異義語',
  negation_prefix_diff: '否定表現',
  polarity_negation_diff: '否定・肯定',
  response_word_diff: '応答・感嘆',
  modal_question_particle_diff: '疑問・終助詞',
  critical_antonym_or_homophone_pair: '重要語・対義語',
  one_side_empty: '片側認識なし',
};

function formatDiffFlags(flags: string[]): string {
  const labels = flags
    .map((f) => DIFF_FLAG_LABEL[f])
    .filter((v): v is string => Boolean(v))
    .filter((v, i, arr) => arr.indexOf(v) === i);
  return labels.length > 0 ? `（${labels.join('・')}）` : '';
}

function formatPairLabel(pair: string): string {
  return pair
    .replace(/whisper/gi, 'WhisperX')
    .replace(/haas/gi, 'Haas')
    .replace(/sarashina/gi, 'Sarashina')
    .replace(/_vs_|:/g, ' vs ');
}

interface DeduplicatedDiff {
  a: string;
  b: string;
  severity: 'RED' | 'YELLOW';
  flags: string[];
  pairs: string[];
}

function deduplicateDiffs(diffs: Segment['non_whitelist_diffs']): DeduplicatedDiff[] {
  const map = new Map<string, DeduplicatedDiff>();
  for (const d of diffs) {
    const a = (d.model_a_text || '').trim();
    const b = (d.model_b_text || '').trim();
    const key = a <= b ? `${a}\0${b}` : `${b}\0${a}`;
    const existing = map.get(key);
    if (!existing) {
      map.set(key, {
        a: a || 'なし',
        b: b || 'なし',
        severity: d.severity,
        flags: [...d.flags],
        pairs: [formatPairLabel(d.pair)],
      });
    } else {
      if (d.severity === 'RED') existing.severity = 'RED';
      for (const f of d.flags) {
        if (!existing.flags.includes(f)) existing.flags.push(f);
      }
      const p = formatPairLabel(d.pair);
      if (!existing.pairs.includes(p)) existing.pairs.push(p);
    }
  }
  return Array.from(map.values());
}

function formatClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${m}:${s.toFixed(1).padStart(4, '0')}`;
}

interface SegmentVerifierProps {
  segments: Segment[];
  selectedSegmentId: string | null;
  playheadSegmentId?: string | null;
  isAudioPlaying?: boolean;
  onSelectSegment: (segId: string) => void;
  onPlaySegment: (seg: Segment, loop?: boolean) => void;
  onRefresh: () => void;
}

const TURN_ROLE_OPTIONS: { value: SpeakerTurn['speaker_role']; label: string }[] = [
  { value: 'speaker', label: '発言者' },
  { value: 'host', label: '司会・聞き手' },
  { value: 'quoted_vtr', label: '引用VTR・読み上げ' },
  { value: 'other', label: 'その他' },
  { value: 'unknown', label: '不明' },
];

function normalizeTurnRole(role: string | null | undefined): SpeakerTurn['speaker_role'] {
  if (role === 'host' || role === 'interviewer') return 'host';
  if (role === 'quoted_vtr') return 'quoted_vtr';
  if (role === 'other') return 'other';
  if (role === 'unknown') return 'unknown';
  return 'speaker';
}

export const SegmentVerifier: React.FC<SegmentVerifierProps> = ({
  segments,
  selectedSegmentId,
  playheadSegmentId = null,
  isAudioPlaying = false,
  onSelectSegment,
  onPlaySegment,
  onRefresh,
}) => {
  const [filter, setFilter] = useState<'all' | 'must_listen' | 'unverified' | 'inferred'>('all');
  const [turns, setTurns] = useState<SpeakerTurn[]>([]);
  const [speakerVerified, setSpeakerVerified] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [splitHint, setSplitHint] = useState<string | null>(null);
  const [showPass2, setShowPass2] = useState(false);

  const textareaRefs = useRef<Record<number, HTMLTextAreaElement | null>>({});
  const listRef = useRef<HTMLDivElement | null>(null);
  const rowRefs = useRef<Map<string, HTMLDivElement>>(new Map());

  const selected = segments.find((s) => s.id === selectedSegmentId) || segments[0] || null;

  // Collect known speaker names across the whole project for 1-click assignment chips
  const knownSpeakers = useMemo(() => {
    const names = new Set<string>();
    for (const s of segments) {
      for (const t of s.verified_turns || []) {
        if (t.speaker_name?.trim()) names.add(t.speaker_name.trim());
      }
      if (s.speaker_name && !s.speaker_name.includes('/')) {
        names.add(s.speaker_name.trim());
      }
    }
    for (const t of turns) {
      if (t.speaker_name?.trim()) names.add(t.speaker_name.trim());
    }
    return Array.from(names);
  }, [segments, turns]);

  useEffect(() => {
    if (!selected) return;
    if (selected.verified_turns && selected.verified_turns.length > 0) {
      // For unverified single-turn segments seeded by Pass 1 diarization, prefer the latest
      // LLM-merged grounded_text so edits start from the updated merge result while preserving speaker_name.
      const useMergedText =
        selected.human_status === 'unverified' &&
        selected.verified_turns.length === 1 &&
        Boolean(selected.grounded_text);
      setTurns(
        selected.verified_turns.map((t, idx) => ({
          speaker_role: normalizeTurnRole(t.speaker_role),
          speaker_name: t.speaker_name || '',
          text: useMergedText && idx === 0 ? selected.grounded_text : t.text || '',
        }))
      );
    } else {
      const baseText =
        selected.final_verified_text ??
        selected.grounded_text ??
        selected.sarashina_text ??
        selected.whisper_text ??
        selected.haas_text ??
        '';
      setTurns([
        {
          speaker_role: normalizeTurnRole(selected.speaker_role),
          speaker_name:
            selected.speaker_name && !selected.speaker_name.includes('/')
              ? selected.speaker_name
              : '',
          text: baseText,
        },
      ]);
    }
    setSpeakerVerified(selected.speaker_verified);
    setError(null);
    setSplitHint(null);
    setShowPass2(selected.pass2_runs.length > 0);
  }, [selected?.id, selected?.verified_at, selected?.speaker_name, selected?.grounded_text]);

  // Smoothly keep the actively playing segment visible inside the left list (without moving outer page scroll)
  useEffect(() => {
    if (!isAudioPlaying || !playheadSegmentId) return;
    const listEl = listRef.current;
    const rowEl = rowRefs.current.get(playheadSegmentId);
    if (!listEl || !rowEl) return;

    const listRect = listEl.getBoundingClientRect();
    const rowRect = rowEl.getBoundingClientRect();
    const relTop = rowRect.top - listRect.top + listEl.scrollTop;
    const relBottom = relTop + rowRect.height;
    const viewTop = listEl.scrollTop;
    const viewBottom = viewTop + listEl.clientHeight;

    if (relTop < viewTop + 20 || relBottom > viewBottom - 36) {
      const targetTop = Math.max(0, relTop - listEl.clientHeight * 0.28);
      listEl.scrollTo({ top: targetTop, behavior: 'smooth' });
    }
  }, [playheadSegmentId, isAudioPlaying, filter]);

  const filtered = segments.filter((s) => {
    if (filter === 'must_listen') return s.must_listen;
    if (filter === 'unverified') return s.human_status !== 'verified';
    if (filter === 'inferred') return s.has_llm_inference;
    return true;
  });

  const updateTurn = (index: number, patch: Partial<SpeakerTurn>) => {
    setTurns((prev) => prev.map((t, i) => (i === index ? { ...t, ...patch } : t)));
  };

  const addTurnAfter = (index: number, initialText = '') => {
    setTurns((prev) => {
      const next = [...prev];
      // Suggest a different known speaker if available
      const curName = prev[index]?.speaker_name?.trim() || '';
      const altSpeaker = knownSpeakers.find((n) => n !== curName) || '';
      next.splice(index + 1, 0, {
        speaker_role: 'speaker',
        speaker_name: altSpeaker,
        text: initialText,
      });
      return next;
    });
  };

  const splitTurnAtCursor = (index: number) => {
    setSplitHint(null);
    const ta = textareaRefs.current[index];
    const current = turns[index];
    if (!current) return;

    const pos = ta ? ta.selectionStart : -1;
    if (pos <= 0 || pos >= current.text.length) {
      setSplitHint(
        '分割したい文字の間にテキストカーソルを置いてから「✂ カーソル位置で話者分割」を押してください。'
      );
      return;
    }

    const before = current.text.slice(0, pos).trim();
    const after = current.text.slice(pos).trim();
    if (!before || !after) {
      setSplitHint('前後にテキストが残る位置にカーソルを置いてください。');
      return;
    }

    const curName = current.speaker_name.trim();
    const altSpeaker = knownSpeakers.find((n) => n !== curName) || '';

    setTurns((prev) => {
      const next = [...prev];
      next[index] = { ...current, text: before };
      next.splice(index + 1, 0, {
        speaker_role: 'speaker',
        speaker_name: altSpeaker,
        text: after,
      });
      return next;
    });
  };

  const removeTurn = (index: number) => {
    if (turns.length <= 1) return;
    setTurns((prev) => prev.filter((_, i) => i !== index));
  };

  const applyInferenceToTurn = (asrVariants: string[], fullText: string) => {
    const replacement = fullText.trim();
    if (!replacement) return;
    setTurns((prev) => {
      if (prev.length === 0) {
        return [{ speaker_role: 'speaker', speaker_name: '', text: replacement }];
      }
      const next = [...prev];
      if (next.length === 1) {
        next[0] = { ...next[0], text: replacement };
        return next;
      }
      // Multi-speaker segment: replace the matching turn (or first turn if none matches)
      let targetIdx = 0;
      outer: for (let i = 0; i < next.length; i++) {
        for (const variant of asrVariants) {
          if (variant && next[i].text.includes(variant)) {
            targetIdx = i;
            break outer;
          }
        }
      }
      next[targetIdx] = { ...next[targetIdx], text: replacement };
      return next;
    });
  };

  const handleVerify = async (status: 'verified' | 'rejected') => {
    if (!selected) return;
    setSaving(true);
    setError(null);
    try {
      await api.verifySegment(selected.id, {
        human_status: status,
        speaker_verified: speakerVerified,
        verified_turns: turns.map((t) => ({
          speaker_role: t.speaker_role,
          speaker_name: t.speaker_name.trim(),
          text: t.text.trim(),
        })),
      });
      onRefresh();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  // Blind first-listen rule: hide AI contextual inferences until 95% playback coverage is recorded on server
  const isBlindLocked = Boolean(
    selected && (selected.must_listen || selected.has_llm_inference) && !selected.first_play_completed
  );

  const coveragePct = selected ? Math.round(selected.playback_coverage * 100) : 0;
  const allTurnsFilled =
    turns.length > 0 &&
    turns.every((t) => t.text.trim().length > 0 && t.speaker_name.trim().length > 0);
  const canVerify = Boolean(
    selected &&
      speakerVerified &&
      allTurnsFilled &&
      (!selected.must_listen || selected.first_play_completed)
  );

  return (
    <div className="verifier-layout">
      <div className="segment-list-pane">
        <div className="filter-bar">
          {(
            [
              ['all', `すべて (${segments.length})`],
              ['must_listen', `要確認 (${segments.filter((s) => s.must_listen).length})`],
              ['inferred', `AI候補 (${segments.filter((s) => s.has_llm_inference).length})`],
              ['unverified', `未確定 (${segments.filter((s) => s.human_status !== 'verified').length})`],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              className={`chip-btn ${filter === key ? 'active' : ''}`}
              onClick={() => setFilter(key)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="segment-list" ref={listRef}>
          {filtered.map((seg) => {
            const active = selected?.id === seg.id;
            const isNowPlaying = isAudioPlaying && playheadSegmentId === seg.id;
            const isPausedHere = !isAudioPlaying && playheadSegmentId === seg.id && !active;
            const multiCount = seg.verified_turns?.length ?? 0;
            const speakerTag =
              multiCount > 1
                ? `${multiCount}話者`
                : seg.verified_turns?.[0]?.speaker_name || seg.speaker_name || '';
            return (
              <div
                key={seg.id}
                ref={(el) => {
                  if (el) rowRefs.current.set(seg.id, el);
                  else rowRefs.current.delete(seg.id);
                }}
                className={`segment-row ${active ? 'selected' : ''} ${
                  isNowPlaying ? 'playing' : isPausedHere ? 'playhead-paused' : ''
                }`}
                onClick={() => onSelectSegment(seg.id)}
              >
                <div className="segment-row-top">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 }}>
                    <span className="mono-time">
                      #{String(seg.seq_index).padStart(2, '0')} {formatClock(seg.start_sec)}–
                      {formatClock(seg.end_sec)}
                    </span>
                    {speakerTag && <span className="segment-row-speaker">{speakerTag}</span>}
                  </div>
                  <div className="badge-row">
                    {isNowPlaying && <span className="badge badge-playing">▶ 再生中</span>}
                    {isPausedHere && <span className="badge badge-playhead">再生位置</span>}
                    {seg.human_status === 'verified' ? (
                      <span className="badge badge-green">確定済</span>
                    ) : seg.human_status === 'rejected' ? (
                      <span className="badge badge-muted">除外済</span>
                    ) : (
                      <span className={`badge badge-${seg.post_merge_risk.toLowerCase()}`}>
                        {RISK_LABEL[seg.post_merge_risk]}
                      </span>
                    )}
                    {seg.has_llm_inference && seg.human_status !== 'verified' && (
                      <span className="badge badge-purple">AI候補</span>
                    )}
                    {seg.anomaly_type === 'anchor_omission_suspect' && (
                      <span className="badge badge-red">認識漏れ疑い</span>
                    )}
                  </div>
                </div>
                <div className="segment-row-text">
                  {seg.final_verified_text ||
                    seg.grounded_text ||
                    seg.sarashina_text ||
                    seg.whisper_text ||
                    seg.haas_text ||
                    '(空)'}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="segment-detail-pane">
        {!selected ? (
          <div className="empty-state">左の一覧から発言を選択してください</div>
        ) : (
          <>
            <div className="detail-header">
              <div>
                <h3>
                  発言 #{selected.seq_index}{' '}
                  <span className="mono-time">
                    ({formatClock(selected.start_sec)} – {formatClock(selected.end_sec)})
                  </span>
                </h3>
                <div className="badge-row" style={{ marginTop: 6 }}>
                  <span className={`badge badge-${selected.post_merge_risk.toLowerCase()}`}>
                    {RISK_LABEL[selected.post_merge_risk]}
                  </span>
                  {selected.human_status === 'verified' && (
                    <span className="badge badge-green">確定済</span>
                  )}
                  <span className="badge badge-muted">
                    読み一致率: {(selected.min_kana_sim * 100).toFixed(0)}%
                  </span>
                  {selected.anomaly_type === 'anchor_omission_suspect' && (
                    <span className="badge badge-red">認識漏れ疑い</span>
                  )}
                  {selected.anomaly_type === 'phantom_suspect' && (
                    <span className="badge badge-red">無音区間の誤認識疑い</span>
                  )}
                </div>
              </div>

              <div className="detail-actions">
                <button
                  className="btn btn-primary"
                  onClick={() => onPlaySegment(selected, false)}
                >
                  <Volume2 size={15} /> この区間を再生
                </button>
                <button
                  className="btn btn-ghost"
                  onClick={() => onPlaySegment(selected, true)}
                >
                  ループ再生
                </button>
              </div>
            </div>

            {/* Playback coverage evidence meter */}
            <div className="coverage-bar-box">
              <div className="coverage-label">
                <span>
                  音声の確認状況: <b>{coveragePct}%</b>
                  {selected.must_listen ? '（確定するには最後まで再生してください）' : '（任意）'}
                </span>
                {selected.first_play_completed ? (
                  <span className="text-green">聴取済み</span>
                ) : (
                  <span className="text-amber">未聴取</span>
                )}
              </div>
              <div className="progress-track">
                <div
                  className={`progress-fill ${selected.first_play_completed ? 'done' : ''}`}
                  style={{ width: `${Math.min(100, coveragePct)}%` }}
                />
              </div>
            </div>

            {/* Lane 1: Code-assembled grounded_text */}
            <div className="card-block">
              <div className="block-title">
                文字起こし結果（自動統合）
              </div>
              <div className="grounded-display">
                {selected.source_attribution.length > 0
                  ? selected.source_attribution.map((attr, idx) => (
                      <span
                        key={idx}
                        className={`attr-span ${attr.slot_id ? 'from-slot' : ''}`}
                        title={`一致したエンジン: ${attr.supported_by.join(', ')}`}
                      >
                        {attr.span}
                      </span>
                    ))
                  : selected.grounded_text || '(空)'}
              </div>
            </div>

            {/* 3-Model Raw ASR Comparison */}
            <div className="card-block">
              <div className="block-title">エンジン別の認識結果</div>
              <div className="asr-table">
                <div className="asr-row">
                  <span className="asr-label">WhisperX</span>
                  <span className="asr-text">
                    {selected.whisper_text || <i className="muted-sm">(空)</i>}
                  </span>
                </div>
                <div className="asr-row">
                  <span className="asr-label">Haas-ja</span>
                  <span className="asr-text">
                    {selected.haas_text || <i className="muted-sm">(認識なし)</i>}
                  </span>
                </div>
                <div className="asr-row">
                  <span className="asr-label">Sarashina3.2</span>
                  <span className="asr-text">
                    {selected.sarashina_text || <i className="muted-sm">(未実行/空)</i>}
                  </span>
                </div>
              </div>
              {selected.non_whitelist_diffs.length > 0 && (
                <div className="diff-chips">
                  {deduplicateDiffs(selected.non_whitelist_diffs).map((d, i) => (
                    <span
                      key={i}
                      className={`badge badge-${d.severity.toLowerCase()}`}
                      title={d.pairs.join(' / ')}
                    >
                      「{d.a}」⇄「{d.b}」{formatDiffFlags(d.flags)}
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Lane 2: Warning-flagged LLM Contextual Inference (BLIND LOCKED until first play!) */}
            {selected.has_llm_inference && (
              <div className={`card-block inference-block ${isBlindLocked ? 'blind-locked' : ''}`}>
                <div className="block-title">
                  <Sparkles size={14} /> AIからの修正候補（音声で確認してください）
                </div>

                {isBlindLocked ? (
                  <div className="blind-mask">
                    <EyeOff size={20} style={{ flexShrink: 0, color: 'var(--muted)' }} />
                    <div style={{ flex: 1 }}>
                      <b>まず音声を1回聴いてください</b>
                      <p className="muted-sm">
                        文字を先に見ると先入観で聞き間違えやすいため、この区間を再生し終えるとAIの修正候補が表示されます。
                      </p>
                    </div>
                    <button
                      className="btn btn-primary"
                      onClick={() => onPlaySegment(selected, false)}
                    >
                      <Volume2 size={15} /> 音声を聴く
                    </button>
                  </div>
                ) : (
                  selected.llm_inferences.map((inf, idx) => (
                    <div key={idx} className="inference-item">
                      <div className="warning-banner">
                        <AlertTriangle size={15} /> {inf.warning}
                      </div>
                      <div className="muted-sm" style={{ marginBottom: 6 }}>
                        元の認識箇所: {inf.asr_variants.join(' / ')}
                      </div>
                      <div className="candidates-grid">
                        {inf.candidates.map((cand, ci) => (
                          <div key={ci} className="candidate-card">
                            <div className="candidate-top">
                              <span className="badge badge-purple">
                                候補 {cand.confidence_rank}
                              </span>
                              <b>{cand.phrase || cand.text}</b>
                              <button
                                className="chip-btn"
                                onClick={() =>
                                  applyInferenceToTurn(
                                    inf.asr_variants,
                                    cand.phrase || cand.text
                                  )
                                }
                              >
                                この文で置き換え
                              </button>
                            </div>
                            {cand.phonetic_note && (
                              <div className="muted-sm">発音: {cand.phonetic_note}</div>
                            )}
                            {cand.context_reason && (
                              <div className="muted-sm">理由: {cand.context_reason}</div>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  ))
                )}
              </div>
            )}

            {/* Pass 2 3-condition drawer */}
            <div style={{ marginBottom: 12 }}>
              <button className="btn btn-ghost" onClick={() => setShowPass2((v) => !v)}>
                {showPass2
                  ? '▼ 音声切り出し再認識を閉じる'
                  : '▶ この区間だけ切り出して再認識する（詳細検証）'}
                {selected.pass2_runs.length > 0 ? `（履歴 ${selected.pass2_runs.length}件）` : ''}
              </button>
              {showPass2 && (
                <Pass2CompareDrawer segment={selected} onPass2Completed={onRefresh} />
              )}
            </div>

            {/* Multi-Speaker Human Verification Form */}
            <div className="card-block verify-form">
              <div className="verify-form-header">
                <div className="block-title" style={{ marginBottom: 0 }}>
                  <Users size={14} /> 確認・修正して確定
                </div>
                <button
                  type="button"
                  className="chip-btn"
                  onClick={() => addTurnAfter(turns.length - 1)}
                >
                  <Plus size={12} style={{ verticalAlign: 'middle', marginRight: 3 }} />
                  話者を追加
                </button>
              </div>
              <p className="muted-sm" style={{ marginBottom: 10 }}>
                2人以上の発言が混ざっている場合は、切り替わり位置にカーソルを置いて「カーソル位置で分割」を押してください。
              </p>

              <div className="turns-stack">
                {turns.map((turn, idx) => (
                  <div key={idx} className="turn-card">
                    <div className="turn-card-top">
                      {turns.length > 1 && <span className="badge badge-blue">発言 {idx + 1}</span>}
                      <select
                        value={turn.speaker_role}
                        onChange={(e) =>
                          updateTurn(idx, {
                            speaker_role: e.target.value as SpeakerTurn['speaker_role'],
                          })
                        }
                      >
                        {TURN_ROLE_OPTIONS.map((o) => (
                          <option key={o.value} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                      </select>
                      <input
                        type="text"
                        value={turn.speaker_name}
                        onChange={(e) => updateTurn(idx, { speaker_name: e.target.value })}
                        placeholder="話者名（例: 山川 / 吉川）"
                        style={{ flex: 1, minWidth: 150 }}
                      />
                      <button
                        type="button"
                        className="chip-btn"
                        onClick={() => splitTurnAtCursor(idx)}
                        title="テキスト欄のカーソル位置で前半・後半を別の話者に分けます"
                      >
                        <Scissors size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                        カーソル位置で分割
                      </button>
                      {turns.length > 1 && (
                        <button
                          type="button"
                          className="chip-btn danger-chip"
                          onClick={() => removeTurn(idx)}
                          title="この発言欄を削除"
                        >
                          <Trash2 size={12} />
                        </button>
                      )}
                    </div>

                    {knownSpeakers.length > 0 && (
                      <div className="speaker-presets">
                        <span className="muted-sm">話者を選択:</span>
                        {knownSpeakers.map((name) => (
                          <button
                            key={name}
                            type="button"
                            className={`chip-btn ${turn.speaker_name === name ? 'active' : ''}`}
                            onClick={() => updateTurn(idx, { speaker_name: name })}
                          >
                            {name}
                          </button>
                        ))}
                      </div>
                    )}

                    <textarea
                      ref={(el) => {
                        textareaRefs.current[idx] = el;
                      }}
                      rows={turns.length > 1 ? 2 : 3}
                      value={turn.text}
                      onChange={(e) => updateTurn(idx, { text: e.target.value })}
                      placeholder="発言内容を入力・修正..."
                    />
                  </div>
                ))}
              </div>

              {splitHint && <div className="warning-banner" style={{ marginTop: 8 }}>{splitHint}</div>}
              {error && <div className="error-banner">{error}</div>}

              <div className="verify-footer">
                <label className="inline-check">
                  <input
                    type="checkbox"
                    checked={speakerVerified}
                    onChange={(e) => setSpeakerVerified(e.target.checked)}
                  />
                  音声を聴いて、話者と内容を確認した
                </label>

                <div className="verify-actions">
                  <button
                    className="btn btn-success"
                    onClick={() => handleVerify('verified')}
                    disabled={saving || !canVerify}
                    title={
                      !canVerify
                        ? '要確認区間は音声を最後まで再生し、話者名入力と確認チェックを入れると確定できます'
                        : '確認済みとして確定します'
                    }
                  >
                    {!canVerify ? <Lock size={15} /> : <CheckCircle2 size={15} />}
                    確定する
                  </button>
                  <button
                    className="btn btn-danger-outline"
                    onClick={() => handleVerify('rejected')}
                    disabled={saving}
                  >
                    <XCircle size={15} /> 発言なし（除外）
                  </button>
                </div>
              </div>

              {!canVerify && (
                <p className="muted-sm" style={{ marginTop: 6 }}>
                  {selected.must_listen && !selected.first_play_completed
                    ? '※ 確定するには、この区間の音声を最後まで再生し、話者名と確認チェックを入れてください。'
                    : '※ 確定するには、話者名・発言内容の入力と確認チェックが必要です。'}
                </p>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
};
