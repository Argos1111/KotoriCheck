import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Copy, Cpu, Download, PlayCircle, RefreshCw, Upload, Users } from 'lucide-react';
import { api } from './api';
import { SegmentVerifier } from './components/SegmentVerifier';
import { WaveformPlayer, type WaveformPlayerHandle } from './components/WaveformPlayer';
import type { MergeProgress, Project, Segment, SegmentsResponse, SensitivityProfile } from './types';

const PROFILE_LABEL: Record<SensitivityProfile, string> = {
  public_open: '公開・社内テスト',
  broadcast_copyrighted: '放送・著作物',
  confidential_domestic: '機密（国内完結）',
  local_only: '完全ローカル',
};

const ASR_MODE_LABEL: Record<Project['asr_mode'], string> = {
  '3-way': '3エンジン',
  '2-way': '2エンジン',
  '1-way': '1エンジン',
  none: '未設定',
};

export const App: React.FC = () => {
  const [projects, setProjects] = useState<Project[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string | null>(null);
  const [segData, setSegData] = useState<SegmentsResponse | null>(null);
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(null);
  const [playheadSegmentId, setPlayheadSegmentId] = useState<string | null>(null);
  const [isAudioPlaying, setIsAudioPlaying] = useState(false);

  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [mergeProgress, setMergeProgress] = useState<MergeProgress | null>(null);
  const [mergeElapsedSec, setMergeElapsedSec] = useState<number>(0);
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showSpeakerMap, setShowSpeakerMap] = useState(false);
  const [speakerRenameDrafts, setSpeakerRenameDrafts] = useState<Record<string, string>>({});
  const [selectedMergeLlm, setSelectedMergeLlm] = useState<string>('');

  // New upload form modal
  const [showUpload, setShowUpload] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadTitle, setUploadTitle] = useState('');
  const [uploadProfile, setUploadProfile] = useState<SensitivityProfile>('public_open');
  const [uploadDate, setUploadDate] = useState(new Date().toISOString().slice(0, 10));

  const playerRef = useRef<WaveformPlayerHandle | null>(null);

  const loadProjects = useCallback(async () => {
    try {
      const list = await api.listProjects();
      setProjects(list);
      if (!activeProjectId && list.length > 0) {
        setActiveProjectId(list[0].id);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, [activeProjectId]);

  const loadProjectDetails = useCallback(async (projectId: string) => {
    try {
      const sRes = await api.getSegments(projectId);
      setSegData(sRes);
      setSelectedSegmentId((prev) =>
        prev && sRes.segments.some((s) => s.id === prev)
          ? prev
          : sRes.segments[0]?.id ?? null
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    void loadProjects();
  }, [loadProjects]);

  useEffect(() => {
    if (activeProjectId) {
      void loadProjectDetails(activeProjectId);
    }
  }, [activeProjectId, loadProjectDetails]);

  const activeProject = projects.find((p) => p.id === activeProjectId) || null;
  const mergeLlmOptions = useMemo(() => activeProject?.allowed_merge_llms ?? [], [activeProject]);

  useEffect(() => {
    if (mergeLlmOptions.length === 0) {
      setSelectedMergeLlm('');
      return;
    }
    setSelectedMergeLlm((prev) =>
      prev && mergeLlmOptions.some((o) => o.id === prev) ? prev : mergeLlmOptions[0].id
    );
  }, [mergeLlmOptions]);

  const segments: Segment[] = segData?.segments ?? [];

  // Aggregate speaker labels (especially auto-diarized SPEAKER_00 / SPEAKER_01) for 1-click batch rename
  const speakerCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const s of segments) {
      const seenInSeg = new Set<string>();
      for (const t of s.verified_turns || []) {
        const nm = t.speaker_name?.trim();
        if (nm) seenInSeg.add(nm);
      }
      if (seenInSeg.size === 0 && s.speaker_name?.trim()) {
        for (const part of s.speaker_name.split('/')) {
          const nm = part.trim();
          if (nm) seenInSeg.add(nm);
        }
      }
      for (const nm of seenInSeg) {
        counts.set(nm, (counts.get(nm) ?? 0) + 1);
      }
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [segments]);

  const hasAutoSpeakerIds = speakerCounts.some(([name]) => /^SPEAKER_\d+$/i.test(name));

  const handleBatchRenameSpeaker = async (oldName: string) => {
    if (!activeProjectId) return;
    const newName = (speakerRenameDrafts[oldName] || '').trim();
    if (!newName || newName === oldName) return;
    setError(null);
    try {
      const res = await api.renameSpeaker(activeProjectId, oldName, newName);
      setSpeakerRenameDrafts((prev) => {
        const next = { ...prev };
        delete next[oldName];
        return next;
      });
      await loadProjectDetails(activeProjectId);
      setToastMessage(`「${oldName}」→「${newName}」を ${res.updated_segment_count} 区間へ一括反映しました`);
      setTimeout(() => setToastMessage(null), 3500);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile) return;
    setBusyMessage('音声ファイルをアップロード・正規化中...');
    setError(null);
    try {
      const proj = await api.createProject({
        file: uploadFile,
        title: uploadTitle.trim() || uploadFile.name,
        sensitivity_profile: uploadProfile,
        uttered_date: uploadDate || undefined,
      });
      setShowUpload(false);
      setUploadFile(null);
      setUploadTitle('');
      await loadProjects();
      setActiveProjectId(proj.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMessage(null);
    }
  };

  const handleRunPass1 = async () => {
    if (!activeProjectId) return;
    setBusyMessage('複数エンジンで文字起こしと話者分離を実行しています...');
    setError(null);
    try {
      await api.runPass1(activeProjectId, 'chunked_30s');
      await loadProjectDetails(activeProjectId);
      await loadProjects();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMessage(null);
    }
  };

  const handleRunMerge = async () => {
    if (!activeProjectId) return;
    const targetProjectId = activeProjectId;
    const chosenOpt = mergeLlmOptions.find((o) => o.id === selectedMergeLlm) ?? mergeLlmOptions[0];
    const llmLabel = chosenOpt ? chosenOpt.display_name : 'AI';
    setBusyMessage(
      `${llmLabel} で文字起こしの食い違いを照合・補完しています...`
    );
    setMergeElapsedSec(0);
    setMergeProgress({
      project_id: targetProjectId,
      phase: 'preparing',
      provider_id: chosenOpt?.id ?? null,
      provider_name: llmLabel,
      model_name: chosenOpt?.model ?? null,
      completed_batches: 0,
      total_batches: 0,
      in_flight_batches: 0,
      completed_segments: 0,
      total_segments: 0,
      inferred_count: 0,
      concurrency: 0,
      percent: 0,
      elapsed_sec: 0,
      message: 'AI照合を準備しています...',
    });
    setError(null);

    const startedAt = Date.now();
    const elapsedTimer = window.setInterval(() => {
      setMergeElapsedSec(Math.floor((Date.now() - startedAt) / 1000));
    }, 1000);
    const pollTimer = window.setInterval(() => {
      void api
        .getMergeProgress(targetProjectId)
        .then((prog) => {
          if (prog.phase !== 'idle') {
            setMergeProgress(prog);
          }
        })
        .catch(() => {
          // Non-blocking progress poll
        });
    }, 500);

    try {
      const res = await api.runMerge(targetProjectId, false, chosenOpt?.id);
      setMergeProgress((prev) =>
        prev
          ? {
              ...prev,
              phase: 'done',
              percent: 100,
              completed_batches: prev.total_batches,
              completed_segments: res.merged_count,
              inferred_count: res.inferred_count,
              message: '結果を反映しています...',
            }
          : prev
      );
      await loadProjectDetails(targetProjectId);
      await loadProjects();
      const totalSec = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
      setToastMessage(
        `AI照合が完了しました（${res.merged_count}件を照合 / 修正候補 ${res.inferred_count}件 / ${totalSec}秒）`
      );
      window.setTimeout(() => setToastMessage(null), 5000);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      window.clearInterval(pollTimer);
      window.clearInterval(elapsedTimer);
      setMergeProgress(null);
      setBusyMessage(null);
    }
  };

  const handlePlayheadSegmentChange = useCallback(
    (segId: string | null, playing: boolean) => {
      setPlayheadSegmentId(segId);
      setIsAudioPlaying(playing);
    },
    []
  );

  const handlePlaybackUpdated = (
    segId: string,
    coverage: number,
    firstPlayCompleted: boolean
  ) => {
    setSegData((prev) => {
      if (!prev) return prev;
      return {
        ...prev,
        segments: prev.segments.map((s) =>
          s.id === segId
            ? { ...s, playback_coverage: coverage, first_play_completed: firstPlayCompleted }
            : s
        ),
      };
    });
  };

  const handleJumpNextUnverifiedRed = () => {
    const candidates = segments.filter(
      (s) => s.must_listen && s.human_status !== 'verified'
    );
    if (candidates.length === 0) return;
    const curIdx = candidates.findIndex((s) => s.id === selectedSegmentId);
    const next = candidates[(curIdx + 1) % candidates.length];
    setSelectedSegmentId(next.id);
    playerRef.current?.playSegment(next, false);
  };

  const handleExport = async (download: boolean) => {
    if (!activeProjectId) return;
    try {
      const hasVerified = (segData?.summary.verified_count ?? 0) > 0;
      const exp = await api.exportTranscript(activeProjectId, hasVerified);
      if (download) {
        const blob = new Blob([exp.markdown], { type: 'text/markdown;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${exp.title}_${hasVerified ? 'verified' : 'all'}.md`;
        a.click();
        URL.revokeObjectURL(url);
      } else {
        await navigator.clipboard.writeText(exp.markdown);
        setToastMessage(
          hasVerified
            ? `確定済み ${exp.count} 件をコピーしました`
            : `全 ${exp.count} 件（未確認マーク付き）をコピーしました`
        );
        setTimeout(() => setToastMessage(null), 3000);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="app-shell">
      <header className="top-bar">
        <div className="brand">
          <img src="/logo.svg" alt="KotoriCheck" className="brand-logo" width={36} height={36} />
          <div>
            <h1>KotoriCheck</h1>
            <span className="muted-sm">国産AI×マルチエンジン 音声文字起こし・照合ツール</span>
          </div>
        </div>

        <div className="top-actions">
          <select
            className="project-select"
            style={{ maxWidth: 240 }}
            value={activeProjectId ?? ''}
            onChange={(e) => setActiveProjectId(e.target.value || null)}
            title="対象プロジェクトを切り替え"
          >
            {projects.length === 0 && <option value="">音声ファイル未登録</option>}
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.title}
              </option>
            ))}
          </select>

          <button className="btn btn-ghost" onClick={() => setShowUpload((v) => !v)}>
            <Upload size={15} /> 音声を追加
          </button>

          <div className="action-group">
            <button
              className="btn btn-primary"
              onClick={handleRunPass1}
              disabled={!activeProjectId || Boolean(busyMessage)}
              title="複数の音声認識エンジン（WhisperX・Haas・Sarashina）で文字起こしと話者分離を実行します"
            >
              <PlayCircle size={15} /> ① 文字起こし実行
            </button>
          </div>

          <div className="action-group">
            {mergeLlmOptions.length > 0 && (
              <select
                className="project-select"
                title="AIによる照合・補完に使うモデルを選択"
                value={selectedMergeLlm}
                onChange={(e) => setSelectedMergeLlm(e.target.value)}
                disabled={Boolean(busyMessage)}
              >
                {mergeLlmOptions.map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.display_name}
                  </option>
                ))}
              </select>
            )}
            <button
              className="btn btn-accent"
              onClick={handleRunMerge}
              disabled={!activeProjectId || segments.length === 0 || Boolean(busyMessage)}
              title="複数エンジンの認識結果の食い違いをAIで照合し、誤変換や修正候補を提案します"
            >
              <Cpu size={15} /> ② AIで照合・補完
            </button>
          </div>
        </div>
      </header>

      {showUpload && (
        <form className="upload-panel" onSubmit={handleUpload}>
          <input
            type="file"
            accept="audio/*,video/*"
            required
            onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
          />
          <input
            type="text"
            placeholder="タイトル（省略時はファイル名）"
            value={uploadTitle}
            onChange={(e) => setUploadTitle(e.target.value)}
          />
          <select
            value={uploadProfile}
            onChange={(e) => setUploadProfile(e.target.value as SensitivityProfile)}
            title="素材の機密区分に応じて使用する認識エンジン・AIを自動制限します"
          >
            <option value="public_open">公開・社内テスト素材（3エンジン＋クラウドAI）</option>
            <option value="broadcast_copyrighted">
              放送・著作物素材（ローカル2エンジン＋ローカルAI）
            </option>
            <option value="confidential_domestic">
              機密素材（外部送信なし・ローカル完結）
            </option>
            <option value="local_only">完全ローカルのみ（WhisperX・Haas・LLM-jp）</option>
          </select>
          <input
            type="date"
            value={uploadDate}
            onChange={(e) => setUploadDate(e.target.value)}
          />
          <button className="btn btn-primary" type="submit" disabled={!uploadFile || Boolean(busyMessage)}>
            アップロード
          </button>
        </form>
      )}

      {mergeProgress ? (
        <div className="busy-banner busy-banner-progress" role="status" aria-live="polite">
          <div className="busy-progress-header">
            <div className="busy-progress-title">
              <RefreshCw size={15} className="spin" />
              <span>
                {mergeProgress.phase === 'preparing' ? (
                  <>
                    <b>{mergeProgress.provider_name || 'AI'}</b> — 差分スロットを確認しています...
                  </>
                ) : mergeProgress.phase === 'done' ? (
                  <>
                    <b>{mergeProgress.provider_name || 'AI'}</b> — 完了・画面へ反映しています...
                  </>
                ) : mergeProgress.completed_batches === 0 ? (
                  <>
                    <b>{mergeProgress.provider_name || 'AI'}</b> で照合中 — 全{' '}
                    <b>{mergeProgress.total_segments}</b> 件（{mergeProgress.total_batches}バッチ
                    {mergeProgress.concurrency > 1 ? `・最大${mergeProgress.concurrency}並列` : ''}）を処理中...
                  </>
                ) : (
                  <>
                    <b>{mergeProgress.provider_name || 'AI'}</b> で照合中 —{' '}
                    <b>
                      {mergeProgress.completed_batches} / {mergeProgress.total_batches}
                    </b>{' '}
                    バッチ完了（{mergeProgress.completed_segments} / {mergeProgress.total_segments}件
                    {mergeProgress.inferred_count > 0 ? `・AI候補 ${mergeProgress.inferred_count}件` : ''}）
                  </>
                )}
              </span>
            </div>
            <span className="busy-progress-meta">
              {mergeProgress.completed_batches > 0 || mergeProgress.phase === 'done'
                ? `${mergeProgress.percent}%`
                : '応答待ち'}
              {' ・ '}経過 {mergeElapsedSec}秒
            </span>
          </div>
          <div className="merge-progress-track">
            <div
              className={`merge-progress-fill ${
                mergeProgress.completed_batches === 0 && mergeProgress.phase !== 'done'
                  ? 'indeterminate'
                  : ''
              }`}
              style={
                mergeProgress.completed_batches > 0 || mergeProgress.phase === 'done'
                  ? { width: `${Math.min(100, Math.max(2, mergeProgress.percent))}%` }
                  : undefined
              }
            />
          </div>
        </div>
      ) : (
        busyMessage && (
          <div className="busy-banner">
            <RefreshCw size={15} className="spin" /> {busyMessage}
          </div>
        )
      )}
      {error && <div className="error-banner">{error}</div>}

      {activeProject && segData && (
        <div className="summary-strip" style={{ justifyContent: 'space-between', alignItems: 'center' }}>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'center' }}>
            <span className="badge badge-muted">
              {ASR_MODE_LABEL[activeProject.asr_mode]} / {PROFILE_LABEL[activeProject.sensitivity_profile]}
            </span>
            <span>
              全 <b>{segData.summary.total_segments}</b> 件
            </span>
            <span className="text-red">要確認: <b>{segData.summary.risk_counts.RED}</b></span>
            <span className="text-amber">表現差: <b>{segData.summary.risk_counts.YELLOW}</b></span>
            <span className="text-green">一致: <b>{segData.summary.risk_counts.GREEN}</b></span>
            <span>
              確定済: <b>{segData.summary.verified_count}</b> / {segData.summary.total_segments}
            </span>
          </div>
          <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
            {toastMessage && <span className="text-green" style={{ fontSize: 12 }}>{toastMessage}</span>}
            {speakerCounts.length > 0 && (
              <button
                className={`chip-btn ${showSpeakerMap || hasAutoSpeakerIds ? 'active' : ''}`}
                onClick={() => setShowSpeakerMap((v) => !v)}
              >
                <Users size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                話者名をまとめて変更 ({speakerCounts.length})
              </button>
            )}
            <button
              className="chip-btn"
              disabled={segments.length === 0}
              onClick={() => handleExport(false)}
              title="確定済みの文字起こし（未確定のみの場合は全件）をMarkdown形式でコピー"
            >
              <Copy size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
              テキストをコピー
            </button>
            <button
              className="chip-btn"
              disabled={segments.length === 0}
              onClick={() => handleExport(true)}
            >
              <Download size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
              Markdown保存
            </button>
          </div>
        </div>
      )}

      {activeProject && speakerCounts.length > 0 && (showSpeakerMap || hasAutoSpeakerIds) && (
        <div className="speaker-map-bar">
          <span className="muted-sm" style={{ fontWeight: 700 }}>
            <Users size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
            話者名の一括変更:
          </span>
          {speakerCounts.map(([spk, cnt]) => (
            <div key={spk} className="speaker-map-item">
              <span className="badge badge-blue">
                {spk} ({cnt}件)
              </span>
              <span>→</span>
              <input
                type="text"
                value={speakerRenameDrafts[spk] ?? ''}
                onChange={(e) =>
                  setSpeakerRenameDrafts((prev) => ({ ...prev, [spk]: e.target.value }))
                }
                placeholder="名前を入力..."
                style={{ width: 120, padding: '3px 8px' }}
              />
              <button
                className="chip-btn active"
                disabled={!(speakerRenameDrafts[spk] || '').trim()}
                onClick={() => handleBatchRenameSpeaker(spk)}
              >
                変更する
              </button>
            </div>
          ))}
        </div>
      )}

      <main className="workspace">
        <WaveformPlayer
          ref={playerRef}
          projectId={activeProjectId}
          segments={segments}
          selectedSegmentId={selectedSegmentId}
          onSelectSegment={setSelectedSegmentId}
          onPlaybackUpdated={handlePlaybackUpdated}
          onPlayheadSegmentChange={handlePlayheadSegmentChange}
          onJumpNextUnverifiedRed={handleJumpNextUnverifiedRed}
        />

        <SegmentVerifier
          segments={segments}
          selectedSegmentId={selectedSegmentId}
          playheadSegmentId={playheadSegmentId}
          isAudioPlaying={isAudioPlaying}
          onSelectSegment={setSelectedSegmentId}
          onPlaySegment={(seg, loop) => {
            setSelectedSegmentId(seg.id);
            playerRef.current?.playSegment(seg, loop);
          }}
          onRefresh={() => activeProjectId && void loadProjectDetails(activeProjectId)}
        />
      </main>
    </div>
  );
};

export default App;
