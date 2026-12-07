import React, { useEffect, useImperativeHandle, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js';
import { FastForward, Pause, Play, Repeat, SkipForward } from 'lucide-react';
import { api } from '../api';
import type { Segment } from '../types';

export interface WaveformPlayerHandle {
  playSegment: (seg: Segment, loop?: boolean) => void;
  pause: () => void;
}

interface WaveformPlayerProps {
  projectId: string | null;
  segments: Segment[];
  selectedSegmentId: string | null;
  onSelectSegment: (segId: string) => void;
  onPlaybackUpdated: (segId: string, coverage: number, firstPlayCompleted: boolean) => void;
  onPlayheadSegmentChange?: (segId: string | null, isPlaying: boolean) => void;
  onJumpNextUnverifiedRed: () => void;
}

function findSegmentAtTime(segments: Segment[], t: number): Segment | null {
  let exact: Segment | null = null;
  let recentPrev: Segment | null = null;
  for (const seg of segments) {
    if (t >= seg.start_sec && t <= seg.end_sec) {
      exact = seg;
    } else if (seg.end_sec < t && t - seg.end_sec <= 0.35) {
      recentPrev = seg;
    }
  }
  return exact ?? recentPrev;
}

function formatSec(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`;
}

function regionColor(seg: Segment, isSelected: boolean): string | null {
  if (isSelected) return 'rgba(59, 130, 246, 0.36)';
  if (seg.human_status === 'verified') return null;
  if (seg.post_merge_risk === 'RED' || seg.has_llm_inference) return 'rgba(239, 68, 68, 0.14)';
  if (seg.post_merge_risk === 'YELLOW') return 'rgba(234, 179, 8, 0.08)';
  return null;
}

export const WaveformPlayer = React.forwardRef<WaveformPlayerHandle, WaveformPlayerProps>(
  function WaveformPlayer(
    {
      projectId,
      segments,
      selectedSegmentId,
      onSelectSegment,
      onPlaybackUpdated,
      onPlayheadSegmentChange,
      onJumpNextUnverifiedRed,
    },
    ref
  ) {
    const containerRef = useRef<HTMLDivElement | null>(null);
    const wsRef = useRef<WaveSurfer | null>(null);
    const regionsRef = useRef<RegionsPlugin | null>(null);

    const [isReady, setIsReady] = useState(false);
    const [isPlaying, setIsPlaying] = useState(false);
    const [currentTime, setCurrentTime] = useState(0);
    const [duration, setDuration] = useState(0);
    const [playbackRate, setPlaybackRate] = useState(1.0);
    const [loopSelected, setLoopSelected] = useState(false);

    // Track continuous listening spans for server-side playback evidence
    const activeSegRef = useRef<Segment | null>(null);
    const playingSegRef = useRef<Segment | null>(null);
    const playbackModeRef = useRef<'continuous' | 'segment'>('continuous');
    const spanStartRef = useRef<number | null>(null);
    const spanLastRef = useRef<number | null>(null);
    const loopRef = useRef<boolean>(false);
    const rateRef = useRef<number>(1.0);
    const segmentsRef = useRef<Segment[]>(segments);
    const onSelectRef = useRef(onSelectSegment);
    const onPlaybackUpdatedRef = useRef(onPlaybackUpdated);
    const onPlayheadChangeRef = useRef(onPlayheadSegmentChange);

    useEffect(() => {
      onSelectRef.current = onSelectSegment;
      onPlaybackUpdatedRef.current = onPlaybackUpdated;
      onPlayheadChangeRef.current = onPlayheadSegmentChange;
    }, [onSelectSegment, onPlaybackUpdated, onPlayheadSegmentChange]);

    useEffect(() => {
      loopRef.current = loopSelected;
    }, [loopSelected]);

    useEffect(() => {
      rateRef.current = playbackRate;
      if (wsRef.current) {
        wsRef.current.setPlaybackRate(playbackRate);
      }
    }, [playbackRate]);

    useEffect(() => {
      segmentsRef.current = segments;
      const found = segments.find((s) => s.id === selectedSegmentId) || null;
      activeSegRef.current = found;
    }, [segments, selectedSegmentId]);

    const flushPlaybackSpan = async (seg: Segment | null, startS: number | null, endS: number | null) => {
      if (!seg || startS === null || endS === null) return;
      const lo = Math.min(startS, endS);
      const hi = Math.max(startS, endS);
      if (hi - lo < 0.05) return;
      // Only record if span overlaps the target segment
      if (hi < seg.start_sec - 0.1 || lo > seg.end_sec + 0.1) return;
      try {
        const res = await api.recordPlayback(seg.id, lo, hi, rateRef.current);
        onPlaybackUpdatedRef.current(seg.id, res.coverage, res.first_play_completed);
      } catch {
        // Non-blocking UI feedback
      }
    };

    // Initialize WaveSurfer when projectId changes
    useEffect(() => {
      if (!containerRef.current || !projectId) {
        wsRef.current?.destroy();
        wsRef.current = null;
        setIsReady(false);
        return;
      }

      const regions = RegionsPlugin.create();
      regionsRef.current = regions;

      const ws = WaveSurfer.create({
        container: containerRef.current,
        waveColor: '#64748b',
        progressColor: '#3b82f6',
        cursorColor: '#f8fafc',
        height: 74,
        normalize: false,
        plugins: [regions],
        url: `/api/projects/${projectId}/audio`,
      });
      wsRef.current = ws;

      ws.on('ready', () => {
        setIsReady(true);
        setDuration(ws.getDuration());
        ws.setPlaybackRate(rateRef.current);
      });

      ws.on('play', () => {
        setIsPlaying(true);
        const t = ws.getCurrentTime();
        spanStartRef.current = t;
        spanLastRef.current = t;
        const currentSeg =
          playbackModeRef.current === 'segment'
            ? activeSegRef.current
            : findSegmentAtTime(segmentsRef.current, t);
        playingSegRef.current = currentSeg;
        onPlayheadChangeRef.current?.(currentSeg?.id ?? null, true);
      });

      ws.on('pause', () => {
        setIsPlaying(false);
        const targetSeg =
          playbackModeRef.current === 'segment' ? activeSegRef.current : playingSegRef.current;
        void flushPlaybackSpan(targetSeg, spanStartRef.current, spanLastRef.current);
        spanStartRef.current = null;
        spanLastRef.current = null;
        onPlayheadChangeRef.current?.(playingSegRef.current?.id ?? null, false);
      });

      ws.on('finish', () => {
        setIsPlaying(false);
        const targetSeg =
          playbackModeRef.current === 'segment' ? activeSegRef.current : playingSegRef.current;
        void flushPlaybackSpan(targetSeg, spanStartRef.current, ws.getDuration());
        spanStartRef.current = null;
        spanLastRef.current = null;
        playingSegRef.current = null;
        onPlayheadChangeRef.current?.(null, false);
      });

      ws.on('seeking', (t: number) => {
        setCurrentTime(t);
        if (!ws.isPlaying()) {
          const segAtT = findSegmentAtTime(segmentsRef.current, t);
          playingSegRef.current = segAtT;
          onPlayheadChangeRef.current?.(segAtT?.id ?? null, false);
        }
      });

      ws.on('timeupdate', (t: number) => {
        setCurrentTime(t);
        if (!ws.isPlaying()) return;

        // Detect manual seek jump vs continuous playback
        if (spanLastRef.current !== null && Math.abs(t - spanLastRef.current) > 0.75) {
          const prevTarget =
            playbackModeRef.current === 'segment' ? activeSegRef.current : playingSegRef.current;
          void flushPlaybackSpan(prevTarget, spanStartRef.current, spanLastRef.current);
          spanStartRef.current = t;
          if (playbackModeRef.current === 'continuous') {
            const jumpedSeg = findSegmentAtTime(segmentsRef.current, t);
            playingSegRef.current = jumpedSeg;
            onPlayheadChangeRef.current?.(jumpedSeg?.id ?? null, true);
          }
        }
        if (spanStartRef.current === null) {
          spanStartRef.current = t;
        }
        const prevT = spanLastRef.current ?? t;
        spanLastRef.current = t;

        if (playbackModeRef.current === 'segment') {
          const active = activeSegRef.current;
          if (active) {
            const clipEnd = active.end_sec + 0.15;
            if (t >= clipEnd && spanStartRef.current <= active.start_sec + 0.25) {
              // Completed full segment playback -> flush evidence immediately!
              const startSnap = Math.min(spanStartRef.current, active.start_sec);
              const endSnap = Math.max(t, active.end_sec);
              void flushPlaybackSpan(active, startSnap, endSnap);
              if (loopRef.current) {
                const restart = Math.max(0, active.start_sec - 0.15);
                spanStartRef.current = restart;
                spanLastRef.current = restart;
                ws.setTime(restart);
              } else {
                spanStartRef.current = t;
                ws.pause();
              }
            }
          }
        } else {
          // Continuous playback mode: follow audio playhead like live subtitles & flush evidence per segment
          const segAtT = findSegmentAtTime(segmentsRef.current, t);
          const prevSeg = playingSegRef.current;
          if (segAtT?.id !== prevSeg?.id) {
            if (prevSeg) {
              void flushPlaybackSpan(prevSeg, spanStartRef.current, Math.max(prevT, prevSeg.end_sec));
            }
            playingSegRef.current = segAtT;
            spanStartRef.current = t;
            onPlayheadChangeRef.current?.(segAtT?.id ?? null, true);
          }
        }
      });

      regions.on('region-clicked', (region, e) => {
        e.stopPropagation();
        const seg = segmentsRef.current.find((s) => s.id === region.id);
        if (seg) {
          playbackModeRef.current = 'segment';
          activeSegRef.current = seg;
          playingSegRef.current = seg;
          onSelectRef.current(seg.id);
          const startPos = Math.max(0, seg.start_sec - 0.15);
          spanStartRef.current = startPos;
          spanLastRef.current = startPos;
          ws.setTime(startPos);
          void ws.play();
        }
      });

      return () => {
        ws.destroy();
        wsRef.current = null;
        regionsRef.current = null;
        playingSegRef.current = null;
        setIsReady(false);
        setIsPlaying(false);
        onPlayheadChangeRef.current?.(null, false);
      };
    }, [projectId]);

    // Sync colored risk regions whenever segments or selection update
    useEffect(() => {
      const regions = regionsRef.current;
      if (!regions || !isReady) return;
      regions.clearRegions();
      for (const seg of segments) {
        const color = regionColor(seg, seg.id === selectedSegmentId);
        if (!color) continue;
        const end = Math.max(seg.end_sec, seg.start_sec + 0.15);
        regions.addRegion({
          id: seg.id,
          start: seg.start_sec,
          end,
          color,
          drag: false,
          resize: false,
        });
      }
    }, [segments, selectedSegmentId, isReady]);

    useImperativeHandle(ref, () => ({
      playSegment: (seg: Segment, loop?: boolean) => {
        if (typeof loop === 'boolean') setLoopSelected(loop);
        playbackModeRef.current = 'segment';
        activeSegRef.current = seg;
        playingSegRef.current = seg;
        const ws = wsRef.current;
        if (!ws || !isReady) return;
        const startPos = Math.max(0, seg.start_sec - 0.15);
        spanStartRef.current = startPos;
        spanLastRef.current = startPos;
        ws.setTime(startPos);
        void ws.play();
      },
      pause: () => {
        wsRef.current?.pause();
      },
    }));

    const togglePlay = () => {
      const ws = wsRef.current;
      if (!ws || !isReady) return;
      if (!ws.isPlaying()) {
        if (loopRef.current && activeSegRef.current) {
          playbackModeRef.current = 'segment';
          const seg = activeSegRef.current;
          const t = ws.getCurrentTime();
          if (t < seg.start_sec - 0.2 || t > seg.end_sec + 0.15) {
            const startPos = Math.max(0, seg.start_sec - 0.15);
            spanStartRef.current = startPos;
            spanLastRef.current = startPos;
            ws.setTime(startPos);
          }
        } else {
          playbackModeRef.current = 'continuous';
        }
      }
      ws.playPause();
    };

    return (
      <section className="waveform-card">
        <div className="waveform-controls">
          <div className="control-group">
            <button className="btn btn-primary" onClick={togglePlay} disabled={!isReady}>
              {isPlaying ? <Pause size={15} /> : <Play size={15} />}
              {isPlaying ? '一時停止' : '再生'}
            </button>
            <button
              className={`btn ${loopSelected ? 'btn-primary' : 'btn-ghost'}`}
              onClick={() => setLoopSelected((v) => !v)}
              title="選択中の発言区間を繰り返し再生します"
            >
              <Repeat size={15} />
              ループ再生: {loopSelected ? 'ON' : 'OFF'}
            </button>
            <div className="speed-group">
              <FastForward size={14} />
              {[0.75, 1.0, 1.25].map((r) => (
                <button
                  key={r}
                  className={`chip-btn ${playbackRate === r ? 'active' : ''}`}
                  onClick={() => setPlaybackRate(r)}
                >
                  {r}x
                </button>
              ))}
            </div>
          </div>

          <div className="control-group">
            <span className="time-readout">
              {formatSec(currentTime)} / {formatSec(duration)}
            </span>
            <button className="btn btn-danger-outline" onClick={onJumpNextUnverifiedRed}>
              <SkipForward size={15} />
              次の要確認へ
            </button>
          </div>
        </div>

        <div className="waveform-container" ref={containerRef} />

        <div className="waveform-legend">
          <span>
            <i className="dot blue" /> 選択中
          </span>
          <span>
            <i className="dot red" /> 要確認（未確定）
          </span>
          <span>
            <i className="dot yellow" /> 表現差あり（未確定）
          </span>
        </div>
      </section>
    );
  }
);
