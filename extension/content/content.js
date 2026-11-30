// Chrome Extension Content Script: Synchronizes Shadow DOM CwiRenderer overlay
// at 60-120 FPS to the active <video>.currentTime with zero CSS keyframe conflict.

let hostOverlay = null;
let shadowRoot = null;
let captionBoxEl = null;
let activeVideo = null;
let wordNodes = new Map();
let inkNodes = new Map();
let wordSpecs = new Map();
let wordPhases = new Map();
let lockedWordIds = new Set();
let userIntensity = 1.0;
let rafRunning = false;

// Match shared_schemas/caption_motion.json in this unbundled content script.
const TINT_MS = 70;
const RAMP_MS = 100;
const MINIMUM_MS = 170;
const NEUTRAL = 'var(--cwi-readahead-color)';
const SPEAKER = 'var(--cwi-speaker-color)';

function ensureVideoOverlay() {
  const videos = Array.from(document.querySelectorAll('video'));
  if (videos.length === 0) return null;

  activeVideo = videos.sort(
    (a, b) => b.clientWidth * b.clientHeight - a.clientWidth * a.clientHeight
  )[0];
  const parent = activeVideo.parentElement;
  if (!parent) return null;

  if (getComputedStyle(parent).position === 'static') {
    parent.style.position = 'relative';
  }

  if (!hostOverlay || !parent.contains(hostOverlay)) {
    wordNodes.clear();
    inkNodes.clear();
    wordSpecs.clear();
    wordPhases.clear();
    lockedWordIds.clear();
    hostOverlay = document.createElement('div');
    hostOverlay.id = 'cwi-shadow-host';
    hostOverlay.style.cssText = 'position:absolute;inset:0;pointer-events:none;z-index:2147483647;';
    parent.appendChild(hostOverlay);

    shadowRoot = hostOverlay.attachShadow({ mode: 'open' });
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = chrome.runtime.getURL('content/overlay.css');
    shadowRoot.appendChild(link);

    const workArea = document.createElement('div');
    workArea.className = 'cwi-work-area';
    captionBoxEl = document.createElement('div');
    captionBoxEl.className = 'cwi-caption-box';
    workArea.appendChild(captionBoxEl);
    shadowRoot.appendChild(workArea);
  }

  if (!rafRunning) {
    rafRunning = true;
    requestAnimationFrame(tickOverlay);
  }
  return activeVideo;
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.type === 'RENDER_CAPTION_SPEC' && msg.payload) {
    ingestSpec(msg.payload);
  } else if (msg.type === 'APPLY_USER_PROFILE' && msg.profile) {
    const intensity = Number(msg.profile.intensity ?? 1);
    if (!Number.isFinite(intensity)) return;
    userIntensity = Math.max(0, Math.min(1, intensity));
    for (const [wordId, word] of wordSpecs) {
      setWordWeight(wordNodes.get(wordId), word.typography);
    }
  }
});

function setWordWeight(span, typography) {
  span.style.setProperty('--cwi-wght', String(Math.round(400 + userIntensity * (typography.wght - 400))));
  span.style.setProperty('--cwi-wdth', String(Math.round(100 + userIntensity * (typography.wdth - 100))));
  span.style.setProperty('--cwi-grad', String(Math.round(userIntensity * typography.grad)));
}

function ingestSpec(spec) {
  const video = ensureVideoOverlay();
  if (!video || !captionBoxEl) return;

  const vhPx = video.clientHeight / 100.0;
  hostOverlay.style.setProperty('--cwi-vh', `${vhPx.toFixed(3)}px`);

  const words = spec.words || [];
  const whisper = words.length > 0 &&
    words.reduce((sum, word) => sum + word.typography.crest_scale, 0) / words.length < 0.88;
  for (const w of words) {
    if (lockedWordIds.has(w.word_id)) continue;

    let span = wordNodes.get(w.word_id);
    if (!span) {
      span = document.createElement('span');
      span.className = 'cwi-word';
      span.dataset.locale = spec.locale || 'en';
      const ink = document.createElement('span');
      ink.className = 'cwi-word-ink';
      ink.style.color = NEUTRAL;
      span.appendChild(ink);
      captionBoxEl.appendChild(span);
      wordNodes.set(w.word_id, span);
      inkNodes.set(w.word_id, ink);
    }

    inkNodes.get(w.word_id).textContent = w.text;
    span.classList.toggle('cwi-word--whisper', whisper);
    span.style.setProperty('--cwi-speaker-color', w.speaker.color_hex);
    setWordWeight(span, w.typography);
    wordSpecs.set(w.word_id, w);
    wordPhases.delete(w.word_id);
  }
}

function tickOverlay() {
  if (activeVideo && captionBoxEl) {
    const currentMs = activeVideo.currentTime * 1000;
    for (const [wordId, w] of wordSpecs) {
      const el = wordNodes.get(wordId);
      if (currentMs > w.end_ms + 4000) {
        el.remove();
        wordNodes.delete(wordId);
        inkNodes.delete(wordId);
        wordSpecs.delete(wordId);
        wordPhases.delete(wordId);
        lockedWordIds.delete(wordId);
        continue;
      }

      const ink = inkNodes.get(wordId);
      const elapsed = currentMs - w.start_ms;
      const duration = Math.max(MINIMUM_MS, w.end_ms - w.start_ms);
      const phase = elapsed < 0 ? 'pre' : elapsed >= duration ? 'post' : 'active';
      if (wordPhases.get(wordId) !== phase) {
        wordPhases.set(wordId, phase);
        ink.style.willChange = phase === 'active' ? 'transform' : 'auto';
        if (phase === 'pre') lockedWordIds.delete(wordId);
        else lockedWordIds.add(wordId);
        if (phase !== 'active') {
          ink.style.color = phase === 'pre' ? NEUTRAL : SPEAKER;
          ink.style.transform = '';
        }
      }
      if (phase !== 'active') continue;

      const t = w.typography;
      const whisper = el.classList.contains('cwi-word--whisper');
      const peak = t.crest_scale * (t.crest_scale >= 1 ? t.pop_scale : 1);
      const target = whisper ? Math.min(1.05, Math.max(0.96, peak))
        : Math.min(1.72, Math.max(0.76, peak));
      const ramp = Math.min(RAMP_MS, duration / 2);
      const progress = Math.min(elapsed / ramp, (duration - elapsed) / ramp, 1);
      const envelope = progress * progress * (3 - 2 * progress);
      const scale = 1 + userIntensity * (target - 1) * envelope;
      const lift = whisper ? 0 : userIntensity * (t.hold_lift_em ?? 0) * envelope;
      ink.style.transform = 'translateY(' + lift.toFixed(4) + 'em) scale(' + scale.toFixed(4) + ')';
      const tint = Math.min(1, elapsed / TINT_MS);
      ink.style.color = tint === 0 ? NEUTRAL : tint === 1 ? SPEAKER
        : 'color-mix(in srgb, ' + NEUTRAL + ', ' + SPEAKER + ' ' + (tint * 100).toFixed(2) + '%)';
    }
  }
  requestAnimationFrame(tickOverlay);
}
