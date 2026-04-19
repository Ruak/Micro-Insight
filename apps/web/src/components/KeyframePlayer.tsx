import { useEffect, useMemo, useRef, useState } from "react";
import type { Segment } from "../types";

interface KeyframePlayerProps {
  videoSrc: string | null;
  segments: Segment[];
  activeSegment: Segment | null;
  seekToken?: number;
  onSeekSegment?: (segment: Segment) => void;
}

const SPEED_OPTIONS = [0.25, 0.5, 0.75, 1, 1.5];
const FRAME_STEP_MS = 100;
const PRE_ROLL_MS = 400;

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "00:00.000";
  const total = Math.max(0, seconds);
  const minutes = Math.floor(total / 60);
  const secs = Math.floor(total % 60);
  const ms = Math.floor((total - Math.floor(total)) * 1000);
  return `${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

export function KeyframePlayer({
  videoSrc,
  segments,
  activeSegment,
  seekToken = 0,
  onSeekSegment,
}: KeyframePlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState(0.5);
  const [loopSegment, setLoopSegment] = useState(true);
  const [pinSegment, setPinSegment] = useState(true);
  const [hasError, setHasError] = useState(false);
  const lastJumpedSegmentId = useRef<string | null>(null);
  const lastSeekToken = useRef<number>(0);

  const segmentStartSec = activeSegment ? activeSegment.t_start_ms / 1000 : 0;
  const segmentEndSec = activeSegment ? activeSegment.t_end_ms / 1000 : 0;

  const markers = useMemo(() => {
    if (!duration) return [] as Array<{ id: string; left: number; width: number; active: boolean }>;
    return segments.map((segment) => {
      const left = Math.max(0, Math.min(1, segment.t_start_ms / 1000 / duration));
      const right = Math.max(0, Math.min(1, segment.t_end_ms / 1000 / duration));
      return {
        id: segment.segment_id,
        left,
        width: Math.max(0.005, right - left),
        active: activeSegment?.segment_id === segment.segment_id,
      };
    });
  }, [segments, duration, activeSegment?.segment_id]);

  useEffect(() => {
    setHasError(false);
    setCurrentTime(0);
    setDuration(0);
    setIsPlaying(false);
    lastJumpedSegmentId.current = null;
    lastSeekToken.current = 0;
  }, [videoSrc]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    video.playbackRate = speed;
  }, [speed]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !activeSegment || !duration) return;
    const tokenChanged = seekToken !== lastSeekToken.current;
    const segmentChanged = lastJumpedSegmentId.current !== activeSegment.segment_id;
    if (!tokenChanged && !segmentChanged) return;
    if (!pinSegment && !tokenChanged) return;

    const target = Math.max(0, segmentStartSec - PRE_ROLL_MS / 1000);
    try {
      video.currentTime = target;
      lastJumpedSegmentId.current = activeSegment.segment_id;
      lastSeekToken.current = seekToken;
      if (tokenChanged) {
        void video.play().catch(() => undefined);
      }
    } catch {
      /* ignore */
    }
  }, [activeSegment?.segment_id, pinSegment, duration, segmentStartSec, activeSegment, seekToken]);

  function togglePlay() {
    const video = videoRef.current;
    if (!video) return;
    if (video.paused) {
      void video.play();
    } else {
      video.pause();
    }
  }

  function stepFrame(deltaMs: number) {
    const video = videoRef.current;
    if (!video) return;
    video.pause();
    const next = Math.min(Math.max(0, video.currentTime + deltaMs / 1000), duration || video.duration || 0);
    video.currentTime = next;
  }

  function jumpToSegmentEdge(edge: "start" | "end") {
    const video = videoRef.current;
    if (!video || !activeSegment) return;
    const target = edge === "start" ? segmentStartSec : segmentEndSec;
    video.currentTime = Math.max(0, target);
  }

  function handleScrub(event: React.ChangeEvent<HTMLInputElement>) {
    const video = videoRef.current;
    if (!video || !duration) return;
    const ratio = Number(event.target.value) / 1000;
    video.currentTime = ratio * duration;
  }

  function handleTimeUpdate() {
    const video = videoRef.current;
    if (!video) return;
    setCurrentTime(video.currentTime);
    if (loopSegment && activeSegment && video.currentTime >= segmentEndSec - 0.02) {
      video.currentTime = Math.max(0, segmentStartSec - PRE_ROLL_MS / 1000);
    }
  }

  function handleSegmentClick(id: string) {
    const segment = segments.find((item) => item.segment_id === id);
    if (segment && onSeekSegment) {
      onSeekSegment(segment);
    }
  }

  const scrubValue = duration ? Math.min(1000, Math.round((currentTime / duration) * 1000)) : 0;
  const segmentBadge = activeSegment
    ? `${activeSegment.segment_id} · ${activeSegment.time_range}`
    : "尚未选定关键帧";

  return (
    <div className="keyframe-player">
      <div className="keyframe-player__stage">
        {videoSrc ? (
          <video
            key={videoSrc}
            ref={videoRef}
            src={videoSrc}
            className="keyframe-player__video"
            controls={false}
            preload="metadata"
            playsInline
            onLoadedMetadata={(event) => {
              const target = event.currentTarget;
              setDuration(target.duration || 0);
              target.playbackRate = speed;
            }}
            onPlay={() => setIsPlaying(true)}
            onPause={() => setIsPlaying(false)}
            onTimeUpdate={handleTimeUpdate}
            onError={() => setHasError(true)}
          />
        ) : (
          <div className="keyframe-player__placeholder">
            <span className="keyframe-player__placeholder-eyebrow">复看舱</span>
            <strong>等待任务输出可回放视频</strong>
            <p>离线任务上传或在线录制结束并完成分析后，这里会自动加载源视频，便于围绕关键帧反复确认。</p>
          </div>
        )}

        {videoSrc && hasError && (
          <div className="keyframe-player__overlay keyframe-player__overlay--error">
            浏览器无法解码该视频。可尝试上传 mp4 / mov 源文件，或确认 ffmpeg 已成功转码。
          </div>
        )}

        {videoSrc && activeSegment && (
          <div className="keyframe-player__badge">
            <span>当前关键帧</span>
            <strong>{segmentBadge}</strong>
          </div>
        )}
      </div>

      <div className="keyframe-player__controls">
        <div className="keyframe-player__primary">
          <button
            type="button"
            className="keyframe-player__pill keyframe-player__pill--primary"
            onClick={togglePlay}
            disabled={!videoSrc}
          >
            {isPlaying ? "暂停" : "播放"}
          </button>
          <button
            type="button"
            className="keyframe-player__pill"
            onClick={() => stepFrame(-FRAME_STEP_MS)}
            disabled={!videoSrc}
          >
            ⟵ 退 100ms
          </button>
          <button
            type="button"
            className="keyframe-player__pill"
            onClick={() => stepFrame(FRAME_STEP_MS)}
            disabled={!videoSrc}
          >
            进 100ms ⟶
          </button>
          <button
            type="button"
            className="keyframe-player__pill"
            onClick={() => jumpToSegmentEdge("start")}
            disabled={!videoSrc || !activeSegment}
          >
            跳到关键帧起点
          </button>
          <button
            type="button"
            className="keyframe-player__pill"
            onClick={() => jumpToSegmentEdge("end")}
            disabled={!videoSrc || !activeSegment}
          >
            跳到关键帧终点
          </button>
        </div>

        <div className="keyframe-player__secondary">
          <div className="keyframe-player__speeds" role="tablist" aria-label="慢放速度">
            {SPEED_OPTIONS.map((value) => (
              <button
                key={value}
                type="button"
                className={value === speed ? "keyframe-player__speed is-active" : "keyframe-player__speed"}
                onClick={() => setSpeed(value)}
                disabled={!videoSrc}
              >
                {value}×
              </button>
            ))}
          </div>
          <label className="keyframe-player__toggle">
            <input type="checkbox" checked={loopSegment} onChange={(event) => setLoopSegment(event.target.checked)} />
            <span>关键帧循环</span>
          </label>
          <label className="keyframe-player__toggle">
            <input type="checkbox" checked={pinSegment} onChange={(event) => setPinSegment(event.target.checked)} />
            <span>切换证据时自动定位</span>
          </label>
        </div>

        <div className="keyframe-player__scrub">
          <span className="keyframe-player__time">{formatTime(currentTime)}</span>
          <div className="keyframe-player__rail">
            <div className="keyframe-player__rail-track">
              {markers.map((marker) => (
                <button
                  key={marker.id}
                  type="button"
                  className={
                    marker.active
                      ? "keyframe-player__marker keyframe-player__marker--active"
                      : "keyframe-player__marker"
                  }
                  style={{ left: `${marker.left * 100}%`, width: `${marker.width * 100}%` }}
                  onClick={() => handleSegmentClick(marker.id)}
                  title={marker.id}
                />
              ))}
            </div>
            <input
              type="range"
              min={0}
              max={1000}
              value={scrubValue}
              onChange={handleScrub}
              disabled={!videoSrc || !duration}
              aria-label="视频进度"
            />
          </div>
          <span className="keyframe-player__time keyframe-player__time--total">{formatTime(duration)}</span>
        </div>
      </div>
    </div>
  );
}
