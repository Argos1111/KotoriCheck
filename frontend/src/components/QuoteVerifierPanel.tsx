import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  Download,
  FileSearch,
  Play,
  RefreshCw,
  SearchCheck,
  ShieldAlert,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import type { QuoteVerdict, QuoteVerifyResult, Segment } from '../types';

interface QuoteVerifierPanelProps {
  projectId: string | null;
  segments: Segment[];
  onJumpToSegment: (segId: string) => void;
}

const VERDICT_META: Record<QuoteVerdict, { label: string; className: string }> = {
  verified_match: { label: '発言あり（一致候補）', className: 'badge-green' },
  partial_or_paraphrase: { label: '表現・ニュアンス差あり', className: 'badge-amber' },
  contradicted_or_inverted: { label: '🚨 逆・否定の発言の恐れ', className: 'badge-red' },
  not_found_hallucination_suspect: {
    label: '❌ 該当発言なし（捏造疑い）',
    className: 'badge-red',
  },
};

function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(1).padStart(4, '0')}`;
}

export const QuoteVerifierPanel: React.FC<QuoteVerifierPanelProps> = ({
  projectId,
  segments,
  onJumpToSegment,
}) => {
  const [queryText, setQueryText] = useState('');
  const [useLlm, setUseLlm] = useState(true);
  const [checking, setChecking] = useState(false);
  const [result, setResult] = useState<QuoteVerifyResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copyMessage, setCopyMessage] = useState<string | null>(null);

  const verifiedSegments = segments.filter((s) => s.human_status === 'verified');

  const handleCheckQuote = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!projectId || !queryText.trim()) return;
    setChecking(true);
    setError(null);
    try {
      const res = await api.verifyQuote(projectId, queryText.trim(), useLlm);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setChecking(false);
    }
  };

  const handleCopyMarkdown = async (verifiedOnly: boolean) => {
    if (!projectId) return;
    setCopyMessage(null);
    try {
      const exp = await api.exportTranscript(projectId, verifiedOnly);
      await navigator.clipboard.writeText(exp.markdown);
      setCopyMessage(
        verifiedOnly
          ? `確定済み ${exp.count} 件をMarkdownでコピーしました`
          : `全 ${exp.count} 件（未聴取警告付き）をコピーしました`
      );
      setTimeout(() => setCopyMessage(null), 3500);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleDownloadMarkdown = async (verifiedOnly: boolean) => {
    if (!projectId) return;
    try {
      const exp = await api.exportTranscript(projectId, verifiedOnly);
      const blob = new Blob([exp.markdown], { type: 'text/markdown;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `${exp.title}_${verifiedOnly ? 'verified' : 'all'}.md`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const verdictMeta = result ? VERDICT_META[result.verdict] : null;

  return (
    <aside className="claims-pane">
      {/* Section 1: Quote Existence Verifier */}
      <div className="pane-header">
        <h3>
          <SearchCheck size={16} /> 発言実在チェッカー
        </h3>
        <p className="muted-sm">
          記事ドラフトや他AIが抽出した引用文を入力し、「本当に元の音声でその発言をしたか」を3系統ASRと照合して該当秒数へジャンプします。
        </p>
      </div>

      <form onSubmit={handleCheckQuote} style={{ marginBottom: 12 }}>
        <textarea
          rows={3}
          value={queryText}
          onChange={(e) => setQueryText(e.target.value)}
          placeholder="例: 5090の価格は発売当初40万円台だった / 予算は2倍になっていない"
          disabled={!projectId || segments.length === 0}
        />
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 8,
            marginTop: 6,
          }}
        >
          <label className="inline-check" style={{ fontSize: 12 }}>
            <input
              type="checkbox"
              checked={useLlm}
              onChange={(e) => setUseLlm(e.target.checked)}
            />
            ローカルLLMで極性・言い換え照合
          </label>
          <button
            className="btn btn-primary"
            type="submit"
            disabled={!projectId || !queryText.trim() || checking || segments.length === 0}
          >
            {checking ? <RefreshCw size={14} className="spin" /> : <FileSearch size={14} />}
            {checking ? '照合中...' : '音声と照合'}
          </button>
        </div>
      </form>

      {error && <div className="error-banner">{error}</div>}

      {result && verdictMeta && (
        <div className="claim-card" style={{ marginBottom: 14 }}>
          <div className="badge-row" style={{ marginBottom: 6 }}>
            <span className={`badge ${verdictMeta.className}`}>
              {result.verdict === 'verified_match' ? (
                <CheckCircle2 size={12} />
              ) : result.verdict === 'contradicted_or_inverted' ? (
                <ShieldAlert size={12} />
              ) : result.verdict === 'not_found_hallucination_suspect' ? (
                <XCircle size={12} />
              ) : (
                <AlertTriangle size={12} />
              )}
              {verdictMeta.label}
            </span>
            <span className="badge badge-muted">
              読み類似最高: {result.best_lexical_score.toFixed(0)}%
            </span>
            {result.llm_used && <span className="badge badge-purple">LLM監査済</span>}
          </div>

          {!result.all_matched_segments_verified && result.matched_segments.length > 0 && (
            <div className="warning-banner">
              <AlertTriangle size={14} /> 該当区間は人間による音声聴取が未完了です。必ず下のボタンから音声を再生して確認してください。
            </div>
          )}

          {result.closest_transcript_excerpt && (
            <div className="anon-query" style={{ color: '#e2e8f0' }}>
              該当文字起こし: 「{result.closest_transcript_excerpt}」
            </div>
          )}

          <p className="muted-sm" style={{ marginBottom: 6 }}>
            {result.explanation}
          </p>
          <p className="muted-sm" style={{ color: '#fde68a', marginBottom: 8 }}>
            👂 聴取ポイント: {result.listen_focus}
          </p>

          {result.matched_segments.length > 0 ? (
            <div className="claim-seg-links">
              {result.matched_segments.map((m) => (
                <button
                  key={m.id}
                  className="btn btn-ghost"
                  style={{ padding: '4px 8px', fontSize: 12 }}
                  onClick={() => onJumpToSegment(m.id)}
                >
                  <Play size={12} /> #{m.seq_index} ({fmtTime(m.start_sec)}–{fmtTime(m.end_sec)})
                  {m.human_status === 'verified' ? ' ✅' : ' ⚠️未聴取'}
                </button>
              ))}
            </div>
          ) : (
            result.top_candidates.length > 0 && (
              <div>
                <div className="muted-sm" style={{ marginBottom: 4 }}>
                  念のため近い候補区間を確認:
                </div>
                <div className="claim-seg-links">
                  {result.top_candidates.slice(0, 3).map((c) => (
                    <button
                      key={c.segment_id}
                      className="chip-btn"
                      onClick={() => onJumpToSegment(c.segment_id)}
                    >
                      ▶ #{c.seq_index} ({fmtTime(c.start_sec)}) [{c.match_score.toFixed(0)}%]
                    </button>
                  ))}
                </div>
              </div>
            )
          )}
        </div>
      )}

      {/* Section 2: Verified Quotes List & Export */}
      <div
        className="pane-header"
        style={{ borderTop: '1px solid var(--border)', paddingTop: 12, marginTop: 8 }}
      >
        <h3>
          <CheckCircle2 size={16} /> 聴取確認済み発言 ({verifiedSegments.length} / {segments.length})
        </h3>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 8, marginBottom: 8 }}>
          <button
            className="btn btn-success"
            style={{ padding: '5px 9px', fontSize: 12 }}
            disabled={!projectId || verifiedSegments.length === 0}
            onClick={() => handleCopyMarkdown(true)}
          >
            <Copy size={13} /> 確認済のみコピー
          </button>
          <button
            className="btn btn-ghost"
            style={{ padding: '5px 9px', fontSize: 12 }}
            disabled={!projectId || segments.length === 0}
            onClick={() => handleCopyMarkdown(false)}
          >
            <Copy size={13} /> 全件コピー
          </button>
          <button
            className="btn btn-ghost"
            style={{ padding: '5px 9px', fontSize: 12 }}
            disabled={!projectId || segments.length === 0}
            onClick={() => handleDownloadMarkdown(verifiedSegments.length > 0)}
          >
            <Download size={13} /> .md出力
          </button>
        </div>
        {copyMessage && (
          <div className="muted-sm text-green" style={{ marginBottom: 6 }}>
            ✅ {copyMessage}
          </div>
        )}
      </div>

      {verifiedSegments.length === 0 ? (
        <div className="empty-state" style={{ padding: 14 }}>
          まだ Verified 確定された発言はありません。中央ペインで音声を聴取し、話者を確認して確定するとここに証拠付きで蓄積されます。
        </div>
      ) : (
        <div className="claims-list" style={{ maxHeight: '38vh' }}>
          {verifiedSegments.map((s) => (
            <div
              key={s.id}
              className="claim-card claim-final"
              style={{ cursor: 'pointer' }}
              onClick={() => onJumpToSegment(s.id)}
            >
              <div className="claim-meta" style={{ marginBottom: 4 }}>
                <span>
                  #{s.seq_index} [{fmtTime(s.start_sec)}–{fmtTime(s.end_sec)}]
                </span>
                <b>{s.speaker_name || s.speaker_role || '確認済'}</b>
              </div>
              <div className="claim-text" style={{ fontWeight: 500, marginBottom: 0 }}>
                「{s.final_verified_text || s.grounded_text}」
              </div>
            </div>
          ))}
        </div>
      )}
    </aside>
  );
};
