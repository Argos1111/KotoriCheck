import React, { useEffect, useState } from 'react';
import { FlaskConical, RefreshCw, ShieldAlert, CheckCircle2, HelpCircle } from 'lucide-react';
import { api } from '../api';
import type { Pass2Run, Segment } from '../types';

interface Pass2CompareDrawerProps {
  segment: Segment;
  onPass2Completed: () => void;
}

const PROVIDER_NAME: Record<string, string> = {
  whisperx: 'WhisperX',
  haas: 'Haas-ja',
  sarashina_asr: 'Sarashina3.2',
};

const EVAL_STATUS_META: Record<
  Pass2Run['eval_status'],
  { label: string; className: string; desc: string }
> = {
  unassisted_match: {
    label: 'ヒントなし再認識で一致',
    className: 'badge-green',
    desc: '前後の余白を含めて切り出し直しただけで、候補語が自然に認識されました。',
  },
  hint_selective_match: {
    label: '候補語ヒントで一致（似た語には誘導されず）',
    className: 'badge-blue',
    desc: '候補語を与えた場合のみ一致し、似た別の語には釣られませんでした（※最終確認は音声で行ってください）。',
  },
  hint_biased: {
    label: 'ヒントに誘導された疑いあり',
    className: 'badge-red',
    desc: '似た別の語を与えた場合にも出力が引っ張られたため、ヒントによる誤誘導の恐れがあります。必ず音声を確認してください。',
  },
  no_match: {
    label: '再認識でも一致せず',
    className: 'badge-muted',
    desc: 'ヒントあり・なしのいずれでも候補語とは一致しませんでした。',
  },
};

export const Pass2CompareDrawer: React.FC<Pass2CompareDrawerProps> = ({
  segment,
  onPass2Completed,
}) => {
  const defaultTargets = segment.llm_inferences
    .flatMap((inf) => inf.candidates.map((c) => c.phrase || c.text))
    .filter((v, i, arr) => v && arr.indexOf(v) === i)
    .join(', ');
  const defaultDistractor =
    segment.llm_inferences.find((inf) => inf.phonetic_distractor)?.phonetic_distractor || '';

  const [targetsInput, setTargetsInput] = useState(defaultTargets);
  const [distractorInput, setDistractorInput] = useState(defaultDistractor);
  const [paddingSec, setPaddingSec] = useState(2.0);
  const [denoise, setDenoise] = useState(false);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setTargetsInput(defaultTargets);
    setDistractorInput(defaultDistractor);
    setError(null);
  }, [segment.id, defaultTargets, defaultDistractor]);

  const handleRunPass2 = async () => {
    setRunning(true);
    setError(null);
    try {
      const targets = targetsInput
        .split(/[,、\n]/)
        .map((s) => s.trim())
        .filter(Boolean);
      await api.runPass2Recheck(segment.id, {
        padding_sec: paddingSec,
        denoise,
        target_candidates: targets,
        distractor_term: distractorInput.trim() || undefined,
      });
      onPass2Completed();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="pass2-box">
      <div className="pass2-header">
        <h4>
          <FlaskConical size={15} /> この区間だけ切り出して再認識（詳細検証）
        </h4>
      </div>

      <div className="pass2-form">
        <label>
          確認したい候補語（カンマ区切り）
          <input
            type="text"
            value={targetsInput}
            onChange={(e) => setTargetsInput(e.target.value)}
            placeholder="例: VRAM, 中古の軽"
          />
        </label>
        <label>
          誤誘導チェック用の似た言葉（任意）
          <input
            type="text"
            value={distractorInput}
            onChange={(e) => setDistractorInput(e.target.value)}
            placeholder="例: DRAM, 中古の計"
          />
        </label>
        <div className="pass2-options-row">
          <label className="inline-label">
            前後の余白（秒）:
            <input
              type="number"
              min={0.5}
              max={10}
              step={0.5}
              value={paddingSec}
              onChange={(e) => setPaddingSec(Number(e.target.value))}
              style={{ width: 64 }}
            />
          </label>
          <label className="inline-check">
            <input
              type="checkbox"
              checked={denoise}
              onChange={(e) => setDenoise(e.target.checked)}
            />
            ノイズを減らして再認識する
          </label>
          <button className="btn btn-primary" onClick={handleRunPass2} disabled={running}>
            <RefreshCw size={14} className={running ? 'spin' : ''} />
            {running ? '再認識を実行中...' : '再認識を実行'}
          </button>
        </div>
        {error && <div className="error-banner">{error}</div>}
      </div>

      {segment.pass2_runs.length > 0 && (
        <div className="pass2-runs">
          {segment.pass2_runs.map((run) => {
            const meta = EVAL_STATUS_META[run.eval_status];
            return (
              <div key={run.id} className="pass2-run-card">
                <div className="pass2-run-top">
                  <span className={`badge ${meta.className}`}>
                    {run.eval_status === 'hint_biased' ? (
                      <ShieldAlert size={13} />
                    ) : run.eval_status === 'unassisted_match' ? (
                      <CheckCircle2 size={13} />
                    ) : (
                      <HelpCircle size={13} />
                    )}
                    {meta.label}
                  </span>
                  <span className="muted-sm">
                    切り出し範囲: {run.padded_start_sec.toFixed(1)}s – {run.padded_end_sec.toFixed(1)}s
                    {run.denoise_applied ? ' / ノイズ除去あり' : ''}
                  </span>
                </div>
                <p className="muted-sm">{meta.desc}</p>

                <audio
                  controls
                  preload="none"
                  src={`/api/pass2/${run.id}/clip`}
                  className="clip-audio"
                />

                <div className="pass2-grid">
                  <div className="pass2-col">
                    <div className="pass2-col-title">ヒントなし</div>
                    {Object.entries(run.baseline_results).map(([pid, txt]) => (
                      <div key={pid} className="pass2-line">
                        <b>{PROVIDER_NAME[pid] || pid}:</b> {txt || <span className="muted-sm">(空)</span>}
                      </div>
                    ))}
                  </div>
                  <div className="pass2-col">
                    <div className="pass2-col-title">
                      候補語ヒントあり（{run.target_candidates.join(', ') || 'なし'}）
                    </div>
                    {Object.keys(run.hinted_results).length === 0 ? (
                      <span className="muted-sm">(未実行)</span>
                    ) : (
                      Object.entries(run.hinted_results).map(([pid, txt]) => (
                        <div key={pid} className="pass2-line">
                          <b>{PROVIDER_NAME[pid] || pid}:</b> {txt || <span className="muted-sm">(空)</span>}
                        </div>
                      ))
                    )}
                  </div>
                  <div className="pass2-col">
                    <div className="pass2-col-title">
                      似た言葉ヒントあり（{run.distractor_term || 'なし'}）
                    </div>
                    {Object.keys(run.distractor_results).length === 0 ? (
                      <span className="muted-sm">(未実行)</span>
                    ) : (
                      Object.entries(run.distractor_results).map(([pid, txt]) => (
                        <div key={pid} className="pass2-line">
                          <b>{PROVIDER_NAME[pid] || pid}:</b> {txt || <span className="muted-sm">(空)</span>}
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
