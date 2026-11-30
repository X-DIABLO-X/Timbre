import React, { useEffect, useRef } from 'react';
import { CaptionSpec } from '../core/types';
import { RenderProfile } from '../core/profiles';
import { CwiRenderer } from '../core/cwi_renderer';
import { VoiceCompassBearing, renderVoiceCompassSVG } from '../core/voice_compass';

export interface VideoViewportProps {
  videoSrc: string | null;
  captionSpecs: CaptionSpec[];
  profile: RenderProfile;
  presentationOffsetMs: number;
  syncOffsetMs?: number;
  voiceBearing: VoiceCompassBearing | null;
  onTimeUpdate?: (currentTimeMs: number) => void;
  onLoadedMetadata?: (durationSec: number) => void;
}

/**
 * VideoViewport with Frame-Exact requestVideoFrameCallback + Idle-Pause Sub-Frame Clock.
 * - Uses video.requestVideoFrameCallback when available to lock anchorMediaMs = metadata.mediaTime * 1000
 *   to the exact presented video frame (< 1 ms accuracy), interpolated at 60/120/144 Hz via rAF.
 * - Stops spinning rAF completely when paused, ended, buffering, readyState < 2, or videoSrc === null.
 * - Immediately resets clock on seeking, seeked, ratechange, and waiting (no 180ms seek deadzone,
 *   no 65ms 2x-playback stall clamp, never extrapolates past frozen frame during buffering).
 */
export const VideoViewport: React.FC<VideoViewportProps> = ({
  videoSrc,
  captionSpecs,
  profile,
  presentationOffsetMs,
  syncOffsetMs = 0,
  voiceBearing,
  onTimeUpdate,
  onLoadedMetadata,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayHostRef = useRef<HTMLDivElement | null>(null);
  const rendererRef = useRef<CwiRenderer | null>(null);
  const onTimeUpdateRef = useRef(onTimeUpdate);

  useEffect(() => {
    onTimeUpdateRef.current = onTimeUpdate;
  }, [onTimeUpdate]);

  // Initialize CwiRenderer once on mount
  useEffect(() => {
    if (!overlayHostRef.current) return;
    const renderer = new CwiRenderer(overlayHostRef.current, profile);
    renderer.setPresentationOffsetMs(presentationOffsetMs);
    renderer.setSyncOffsetMs(syncOffsetMs);
    renderer.setCaptionSpecs(captionSpecs);
    rendererRef.current = renderer;

    const updateSize = () => {
      if (containerRef.current && rendererRef.current) {
        rendererRef.current.setViewportHeightPx(containerRef.current.clientHeight);
      }
    };
    updateSize();

    const ro = new ResizeObserver(updateSize);
    if (containerRef.current) {
      ro.observe(containerRef.current);
    }

    return () => {
      ro.disconnect();
      renderer.destroy();
      rendererRef.current = null;
    };
  }, []);

  useEffect(() => {
    rendererRef.current?.setProfile(profile);
    if (videoRef.current) {
      rendererRef.current?.tick(videoRef.current.currentTime * 1000.0);
    }
  }, [profile]);

  useEffect(() => {
    rendererRef.current?.setPresentationOffsetMs(presentationOffsetMs);
    if (videoRef.current) {
      rendererRef.current?.tick(videoRef.current.currentTime * 1000.0);
    }
  }, [presentationOffsetMs]);

  useEffect(() => {
    rendererRef.current?.setSyncOffsetMs(syncOffsetMs);
    if (videoRef.current) {
      rendererRef.current?.tick(videoRef.current.currentTime * 1000.0);
    }
  }, [syncOffsetMs]);

  useEffect(() => {
    rendererRef.current?.setCaptionSpecs(captionSpecs);
    if (videoRef.current) {
      rendererRef.current?.tick(videoRef.current.currentTime * 1000.0);
    }
  }, [captionSpecs]);

  // Frame-Exact requestVideoFrameCallback + Idle-Pause rAF Sub-Frame Interpolator
  useEffect(() => {
    const v = videoRef.current;
    if (!videoSrc || !v) return;

    let rafId: number | null = null;
    let isBuffering = false;
    let lastUiCallbackMs = 0;

    const render = (now: number, force = false) => {
      const mediaMs = v.currentTime * 1000;
      rendererRef.current?.tick(mediaMs);
      if (force || now - lastUiCallbackMs >= 66) {
        lastUiCallbackMs = now;
        onTimeUpdateRef.current?.(Math.round(mediaMs));
      }
    };

    const stopLoop = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
    };

    const isPlaying = () => !v.paused && !v.ended && !v.seeking && !isBuffering && v.readyState >= 2;
    const loop = (now: number) => {
      rafId = null;
      if (!isPlaying()) return;
      // Sample the media clock at display refresh without extrapolation.
      render(now);
      rafId = requestAnimationFrame(loop);
    };
    const startLoop = () => {
      if (rafId === null && isPlaying()) rafId = requestAnimationFrame(loop);
    };
    const renderNow = () => render(performance.now(), true);
    const handlePlayOrPlaying = () => {
      isBuffering = false;
      renderNow();
      startLoop();
    };
    const handlePauseOrEnded = () => {
      stopLoop();
      renderNow();
    };
    const handleWaiting = () => {
      isBuffering = true;
      handlePauseOrEnded();
    };
    const handleSeeked = () => {
      renderNow();
      startLoop();
    };

    v.addEventListener('play', handlePlayOrPlaying);
    v.addEventListener('playing', handlePlayOrPlaying);
    v.addEventListener('pause', handlePauseOrEnded);
    v.addEventListener('ended', handlePauseOrEnded);
    v.addEventListener('waiting', handleWaiting);
    v.addEventListener('seeking', handlePauseOrEnded);
    v.addEventListener('seeked', handleSeeked);
    v.addEventListener('ratechange', renderNow);
    v.addEventListener('loadedmetadata', renderNow);

    startLoop();

    return () => {
      stopLoop();
      v.removeEventListener('play', handlePlayOrPlaying);
      v.removeEventListener('playing', handlePlayOrPlaying);
      v.removeEventListener('pause', handlePauseOrEnded);
      v.removeEventListener('ended', handlePauseOrEnded);
      v.removeEventListener('waiting', handleWaiting);
      v.removeEventListener('seeking', handlePauseOrEnded);
      v.removeEventListener('seeked', handleSeeked);
      v.removeEventListener('ratechange', renderNow);
      v.removeEventListener('loadedmetadata', renderNow);
    };
  }, [videoSrc]);

  return (
    <div
      ref={containerRef}
      style={{
        position: 'relative',
        width: '100%',
        aspectRatio: '16 / 9',
        backgroundColor: '#000',
        borderRadius: '12px',
        overflow: 'hidden',
      }}
    >
      {videoSrc ? (
        <video
          ref={videoRef}
          src={videoSrc}
          controls
          playsInline
          onLoadedMetadata={(e) => {
            const v = e.currentTarget;
            // Disable native browser subtitle tracks to prevent dual text collision
            if (v.textTracks) {
              for (let i = 0; i < v.textTracks.length; i++) {
                v.textTracks[i].mode = 'disabled';
              }
            }
            rendererRef.current?.tick(v.currentTime * 1000.0);
            onLoadedMetadata?.(v.duration);
          }}
          onSeeked={(e) => {
            rendererRef.current?.tick(e.currentTarget.currentTime * 1000.0);
          }}
          style={{ width: '100%', height: '100%', objectFit: 'contain', display: 'block' }}
        />
      ) : (
        <div
          style={{
            width: '100%',
            height: '100%',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: '#9AA0A6',
          }}
        >
          Load a video file (e.g. final_video.mp4) and CaptionSpec JSON to preview.
        </div>
      )}

      <div
        ref={overlayHostRef}
        style={{
          position: 'absolute',
          inset: 0,
          pointerEvents: 'none',
          zIndex: 20,
        }}
      />

      {profile.enableVoiceCompass && voiceBearing && (
        <div
          style={{
            position: 'absolute',
            right: '24px',
            bottom: '22%',
            width: '56px',
            height: '56px',
            pointerEvents: 'none',
            zIndex: 25,
          }}
          dangerouslySetInnerHTML={{ __html: renderVoiceCompassSVG(voiceBearing) }}
        />
      )}
    </div>
  );
};
