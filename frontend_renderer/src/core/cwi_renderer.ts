import { CaptionSpec, WordToken } from './types';
import { RenderProfile, DEFAULT_CWI_PROFILE, detectSafari } from './profiles';
import { bindWordCSSVariables } from './css_scheduler';
import { PRESENTATION_OFFSET_MS } from './dual_clock';
import motion from '../../../shared_schemas/caption_motion.json';

type WordRenderPhase = 'unmounted' | 'pre' | 'active' | 'post';

interface IndexedSpecWindow {
  spec: CaptionSpec;
  firstStart: number;
  lastEnd: number;
  readAheadStart: number;
  holdEnd: number;
}

/** Renders the film examples' whole-word tint and emphasis against media time. */
export class CwiRenderer {
  private shadowRoot: ShadowRoot;
  private styleEl: HTMLStyleElement;
  private workAreaEl: HTMLDivElement;
  private sfxBoxEl: HTMLDivElement;
  private captionBoxEl: HTMLDivElement;

  private specs: CaptionSpec[] = [];
  private specWindows: IndexedSpecWindow[] = [];
  private activeSpecIndex: number = -1;
  private activeSegmentId: string | null = null;
  private wordNodes: Map<string, HTMLSpanElement> = new Map();
  private inkNodes: Map<string, HTMLSpanElement> = new Map();
  private wordSpecs: Map<string, WordToken> = new Map();
  private wordPhases: Map<string, WordRenderPhase> = new Map();
  private lockedWordIds: Set<string> = new Set();

  private profile: RenderProfile;
  private presentationOffsetMs: number = PRESENTATION_OFFSET_MS;
  private syncOffsetMs: number = 0;

  constructor(hostContainer: HTMLElement, initialProfile?: Partial<RenderProfile>) {
    this.profile = {
      ...DEFAULT_CWI_PROFILE,
      isSafari: detectSafari(),
      ...initialProfile,
    };

    this.shadowRoot =
      hostContainer.shadowRoot ?? hostContainer.attachShadow({ mode: 'open' });
    this.shadowRoot.innerHTML = '';

    this.styleEl = document.createElement('style');
    this.styleEl.textContent = CwiRenderer.getDefaultStylesheet();
    this.shadowRoot.appendChild(this.styleEl);

    this.workAreaEl = document.createElement('div');
    this.workAreaEl.className = 'cwi-work-area';

    this.sfxBoxEl = document.createElement('div');
    this.sfxBoxEl.className = 'cwi-sfx-box';
    this.sfxBoxEl.style.display = 'none';

    this.captionBoxEl = document.createElement('div');
    this.captionBoxEl.className = 'cwi-caption-box';
    this.captionBoxEl.style.display = 'none';

    this.workAreaEl.appendChild(this.sfxBoxEl);
    this.workAreaEl.appendChild(this.captionBoxEl);
    this.shadowRoot.appendChild(this.workAreaEl);
  }

  public static getDefaultStylesheet(): string {
    return `
      @import url('https://fonts.googleapis.com/css2?family=Roboto+Flex:opsz,slnt,wdth,wght,GRAD,XOPQ,XTRA,YOPQ,YTAS,YTDE,YTFI,YTLC,YTUC@8..144,-10..0,25..151,100..1000,-200..150,27..175,323..603,25..135,649..854,-305..-98,560..788,416..570,528..760&display=swap');

      :host {
        all: initial;
        position: absolute;
        inset: 0;
        pointer-events: none;
        z-index: 2147483647;
        overflow: hidden;
        --cwi-vh: 1vh;
        --cwi-readahead-color: #FFFFFF;
      }

      .cwi-work-area {
        position: absolute;
        left: 0;
        right: 0;
        bottom: 0;
        top: 80%;
        height: 20%;
        max-height: 20%;
        display: flex;
        flex-direction: column;
        justify-content: flex-end;
        align-items: center;
        gap: 0.35em;
        padding: 0 4% 2.8% 4%;
        box-sizing: border-box;
        pointer-events: none;
      }

      .cwi-sfx-box {
        background-color: rgba(0, 0, 0, 0.92);
        border-radius: 0px;
        padding: 0.14em 0.42em;
        font-family: 'Roboto Flex', system-ui, -apple-system, sans-serif;
        font-size: calc(3.2 * var(--cwi-vh, 1vh));
        font-weight: 500;
        color: #FFFFFF;
        line-height: 1.15;
        text-shadow: 0 1px 4px rgba(0, 0, 0, 0.9);
      }

      .cwi-caption-box {
        --cwi-readahead-color: #FFFFFF;
        background-color: rgba(0, 0, 0, 0.92);
        border-radius: 0px;
        padding: 0.18em 0.48em;
        max-width: 90%;
        max-height: 96%;
        display: inline-flex;
        flex-wrap: wrap;
        align-items: baseline;
        justify-content: center;
        gap: 0.12em 0.28em;
        box-sizing: border-box;
        text-shadow: 0 2px 6px rgba(0, 0, 0, 0.90);
        contain: layout style;
      }

      .cwi-caption-box.cwi-caption-box--whisper {
        padding: 0.12em 0.34em;
        gap: 0.10em 0.22em;
      }

      .cwi-caption-box.cwi-caption-box--whisper .cwi-word {
        font-size: calc(3.0 * var(--cwi-vh, 1vh));
      }

      .cwi-word {
        position: relative;
        display: inline-block;
        white-space: pre;
        font-family: 'Roboto Flex', system-ui, -apple-system, sans-serif;
        font-size: calc(4.2 * var(--cwi-vh, 1vh));
        line-height: 1.14;
        vertical-align: baseline;
        font-optical-sizing: none;
        transform-origin: center bottom;
        font-variation-settings:
          'wght' var(--cwi-wght, 400),
          'wdth' var(--cwi-wdth, 100),
          'GRAD' var(--cwi-grad, 0),
          'opsz' var(--cwi-opsz, 14),
          'slnt' var(--cwi-slnt, 0),
          'XTRA' var(--cwi-xtra, 468),
          'XOPQ' var(--cwi-xopq, 96),
          'YOPQ' var(--cwi-yopq, 79),
          'YTAS' var(--cwi-ytas, 750),
          'YTDE' var(--cwi-ytde, -203),
          'YTUC' 712,
          'YTLC' 514,
          'YTFI' 738;
      }

      .cwi-word-ink {
        display: inline-block;
        transform-origin: center calc(50% + 0.34em);
      }

      .cwi-sfx-badge {
        font-family: 'Roboto Flex', sans-serif;
        font-size: calc(3.6 * var(--cwi-vh, 1vh));
        color: #E8EAED;
        font-variation-settings: 'wght' 520, 'wdth' 96, 'slnt' -10;
        padding: 0.1em 0.45em;
        border: 1px solid rgba(255, 255, 255, 0.32);
        border-radius: 5px;
        margin-right: 0.32em;
      }
    `;
  }

  private static getSpecBounds(spec: CaptionSpec): { firstStart: number; lastEnd: number } | null {
    const hasWords = Array.isArray(spec.words) && spec.words.length > 0;
    const hasSfx = Array.isArray(spec.non_speech_events) && spec.non_speech_events.length > 0;
    if (!hasWords && !hasSfx) return null;

    let firstStart = Number.POSITIVE_INFINITY;
    let lastEnd = Number.NEGATIVE_INFINITY;

    if (hasWords) {
      firstStart = Math.min(firstStart, spec.words[0].start_ms);
      lastEnd = Math.max(lastEnd, spec.words[spec.words.length - 1].end_ms);
    }
    if (hasSfx) {
      for (let i = 0; i < spec.non_speech_events.length; i++) {
        const ev = spec.non_speech_events[i];
        if (ev.start_ms < firstStart) firstStart = ev.start_ms;
        if (ev.end_ms > lastEnd) lastEnd = ev.end_ms;
      }
    }
    if (!Number.isFinite(firstStart) || !Number.isFinite(lastEnd)) return null;
    return { firstStart, lastEnd };
  }

  private rebuildSpecWindows(): void {
    const valid: Array<{ spec: CaptionSpec; firstStart: number; lastEnd: number }> = [];
    for (let i = 0; i < this.specs.length; i++) {
      const bounds = CwiRenderer.getSpecBounds(this.specs[i]);
      if (bounds) {
        valid.push({
          spec: this.specs[i],
          firstStart: bounds.firstStart,
          lastEnd: bounds.lastEnd,
        });
      }
    }

    const m = valid.length;
    const windows: IndexedSpecWindow[] = new Array(m);
    for (let i = 0; i < m; i++) {
      const curr = valid[i];
      const prevEnd = i > 0 ? valid[i - 1].lastEnd + 120 : 0;
      const readAheadStart = Math.min(
        curr.firstStart,
        Math.max(prevEnd, curr.firstStart - this.presentationOffsetMs)
      );
      const nextFirstStart = i + 1 < m ? valid[i + 1].firstStart : Number.POSITIVE_INFINITY;
      const holdEnd = Math.min(curr.lastEnd + 360, nextFirstStart);

      windows[i] = {
        spec: curr.spec,
        firstStart: curr.firstStart,
        lastEnd: curr.lastEnd,
        readAheadStart,
        holdEnd,
      };
    }

    this.specWindows = windows;
    this.activeSpecIndex = -1;
  }

  public getPresentationTimeMs(acousticTimeMs: number): number {
    return acousticTimeMs - this.presentationOffsetMs;
  }

  public getPresentationOffsetMs(): number {
    return this.presentationOffsetMs;
  }

  public setPresentationOffsetMs(offsetMs: number): void {
    this.presentationOffsetMs = Math.max(0, offsetMs);
    this.rebuildSpecWindows();
  }

  public getSyncOffsetMs(): number {
    return this.syncOffsetMs;
  }

  /**
   * Optional A/V latency calibration offset in milliseconds (default 0).
   * Positive values advance captions earlier; negative values delay captions.
   */
  public setSyncOffsetMs(ms: number): void {
    this.syncOffsetMs = Number.isFinite(ms) ? ms : 0;
  }

  public getProfile(): RenderProfile {
    return { ...this.profile };
  }

  public setProfile(updatedProfile: Partial<RenderProfile>): void {
    this.profile = { ...this.profile, ...updatedProfile };
    // Re-bind CSS variables on currently mounted words without rebuilding DOM
    for (const [wordId, word] of this.wordSpecs.entries()) {
      const el = this.wordNodes.get(wordId);
      if (el) {
        bindWordCSSVariables(el, word, word.start_ms, this.profile);
        this.wordPhases.set(wordId, 'unmounted');
      }
    }
  }

  public setViewportHeightPx(heightPx: number): void {
    if (heightPx > 0) {
      const vhPx = heightPx / 100.0;
      this.workAreaEl.style.setProperty('--cwi-vh', `${vhPx.toFixed(3)}px`);
    }
  }

  public setCaptionSpecs(specs: CaptionSpec[]): void {
    this.specs = [...specs].sort((a, b) => {
      const aStart = CwiRenderer.getSpecBounds(a)?.firstStart ?? 0;
      const bStart = CwiRenderer.getSpecBounds(b)?.firstStart ?? 0;
      return aStart - bStart;
    });
    this.rebuildSpecWindows();
    this.clearActiveSegment();
  }

  public ingestCaptionSpec(spec: CaptionSpec, currentAcousticTimeMs?: number): void {
    const existingIdx = this.specs.findIndex((s) => s.segment_id === spec.segment_id);
    if (existingIdx >= 0) {
      this.specs[existingIdx] = spec;
    } else {
      this.specs.push(spec);
      this.specs.sort((a, b) => {
        const aStart = CwiRenderer.getSpecBounds(a)?.firstStart ?? 0;
        const bStart = CwiRenderer.getSpecBounds(b)?.firstStart ?? 0;
        return aStart - bStart;
      });
    }
    this.rebuildSpecWindows();

    // If this spec is currently mounted or no spec is mounted yet, reconcile live nodes
    if (this.activeSegmentId === spec.segment_id || this.specs.length === 1) {
      const bounds = CwiRenderer.getSpecBounds(spec);
      const refTimeMs =
        currentAcousticTimeMs !== undefined
          ? currentAcousticTimeMs + this.syncOffsetMs
          : (bounds?.firstStart ?? 0) - this.presentationOffsetMs;
      this.mountOrUpdateSegment(spec, refTimeMs);
    }
  }

  /**
   * Finds the single active CaptionSpec for currentTimeMs using:
   * 1. O(1) active-index cache (current segment, next segment, or silence gap).
   * 2. O(log N) binary search fallback for random seeks across 1,300+ segments.
   * Handles both dialogue segments and wordless SFX-only segments.
   */
  private findActiveSpecForTime(currentTimeMs: number): CaptionSpec | null {
    const windows = this.specWindows;
    const n = windows.length;
    if (n === 0) return null;

    // 1. O(1) fast path: check cached active index & immediate successor
    const cached = this.activeSpecIndex;
    if (cached >= 0 && cached < n) {
      const curr = windows[cached];
      if (currentTimeMs >= curr.readAheadStart && currentTimeMs <= curr.holdEnd) {
        // At exact boundary where next segment starts, prefer the newly starting segment
        if (cached + 1 < n && currentTimeMs >= windows[cached + 1].firstStart) {
          this.activeSpecIndex = cached + 1;
          return windows[cached + 1].spec;
        }
        return curr.spec;
      }

      if (cached + 1 < n) {
        const next = windows[cached + 1];
        if (currentTimeMs >= next.readAheadStart && currentTimeMs <= next.holdEnd) {
          this.activeSpecIndex = cached + 1;
          return next.spec;
        }
        // O(1) silence gap fast-path between cached and cached + 1
        if (currentTimeMs > curr.holdEnd && currentTimeMs < next.readAheadStart) {
          return null;
        }
      } else if (currentTimeMs > curr.holdEnd) {
        return null;
      }
    }

    // 2. O(log N) binary search: find largest index `lo` with firstStart <= currentTimeMs
    let lo = 0;
    let hi = n - 1;
    let idx = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >>> 1;
      if (windows[mid].firstStart <= currentTimeMs) {
        idx = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }

    // Check `idx` (segment whose speech/SFX has already started)
    if (idx >= 0) {
      const w = windows[idx];
      if (currentTimeMs >= w.readAheadStart && currentTimeMs <= w.holdEnd) {
        this.activeSpecIndex = idx;
        return w.spec;
      }
    }

    // Check `idx + 1` (upcoming segment in its Read-Ahead window)
    if (idx + 1 < n) {
      const next = windows[idx + 1];
      if (currentTimeMs >= next.readAheadStart && currentTimeMs <= next.holdEnd) {
        this.activeSpecIndex = idx + 1;
        return next.spec;
      }
    }

    // Check `idx - 1` for safety in case of slightly overlapping segments
    if (idx - 1 >= 0) {
      const prev = windows[idx - 1];
      if (currentTimeMs >= prev.readAheadStart && currentTimeMs <= prev.holdEnd) {
        this.activeSpecIndex = idx - 1;
        return prev.spec;
      }
    }

    // Cache `idx` (even in silence) so subsequent ticks in the same silence gap stay O(1)
    this.activeSpecIndex = idx;
    return null;
  }

  private setWordInk(ink: HTMLSpanElement, word: WordToken): void {
    ink.textContent = word.text;
    if (!word.letter_offsets_ms || word.letter_offsets_ms.length !== word.text.length) return;
    ink.textContent = '';
    for (const ch of word.text) {
      const letter = document.createElement('span');
      letter.textContent = ch;
      letter.style.display = 'inline-block';
      letter.style.transformOrigin = 'center 82%';
      ink.appendChild(letter);
    }
  }

  private mountOrUpdateSegment(spec: CaptionSpec, currentTimeMs: number): void {
    if (this.activeSegmentId !== spec.segment_id) {
      this.clearActiveSegment();
      this.activeSegmentId = spec.segment_id;
    }

    const words = spec.words || [];
    const sfxEvents = spec.non_speech_events || [];

    this.captionBoxEl.style.display = words.length > 0 ? 'flex' : 'none';

    // Whole-line whisper detection (matches Buzz's "Why don't they answer?" reference)
    const avgCrest =
      words.length > 0
        ? words.reduce((acc, w) => acc + (w.typography?.crest_scale ?? 1.0), 0) / words.length
        : 1.0;
    this.captionBoxEl.classList.toggle('cwi-caption-box--whisper', words.length > 0 && avgCrest < 0.88);

    // Render environmental / vocal SFX stacked above dialogue (including wordless SFX-only segments)
    if (sfxEvents.length > 0) {
      this.sfxBoxEl.textContent = sfxEvents.map((e) => e.label).join(' ');
      this.sfxBoxEl.style.display = 'inline-block';
    } else {
      this.sfxBoxEl.style.display = 'none';
      this.sfxBoxEl.textContent = '';
    }

    for (const word of words) {
      if (currentTimeMs >= word.start_ms) {
        this.lockedWordIds.add(word.word_id);
      }

      const existingEl = this.wordNodes.get(word.word_id);
      if (existingEl) {
        // Immutable post-onset text rule: never mutate text after vocal onset
        if (this.lockedWordIds.has(word.word_id)) {
          continue;
        }
        const ink = this.inkNodes.get(word.word_id)!;
        this.setWordInk(ink, word);
        this.wordPhases.set(word.word_id, 'unmounted');
        bindWordCSSVariables(existingEl, word, currentTimeMs, this.profile);
        this.wordSpecs.set(word.word_id, word);
        continue;
      }

      const span = document.createElement('span');
      span.className = 'cwi-word';
      span.dataset.wordId = word.word_id;
      span.dataset.locale = spec.locale || 'en';

      const ink = document.createElement('span');
      ink.className = 'cwi-word-ink';
      this.setWordInk(ink, word);
      ink.style.color = 'var(--cwi-readahead-color)';
      span.appendChild(ink);
      this.inkNodes.set(word.word_id, ink);
      bindWordCSSVariables(span, word, currentTimeMs, this.profile);
      this.captionBoxEl.appendChild(span);
      this.wordNodes.set(word.word_id, span);
      this.wordSpecs.set(word.word_id, word);
      this.wordPhases.set(word.word_id, 'unmounted');
    }
  }

  /** Samples the animation from media time so pausing or seeking introduces no transition lag. */
  public tick(currentTimeMs: number): void {
    const effectiveTimeMs = currentTimeMs + this.syncOffsetMs;
    const targetSpec = this.findActiveSpecForTime(effectiveTimeMs);
    if (!targetSpec) {
      if (this.activeSegmentId !== null) {
        this.clearActiveSegment();
      }
      return;
    }

    if (this.activeSegmentId !== targetSpec.segment_id) {
      this.mountOrUpdateSegment(targetSpec, effectiveTimeMs);
    }

    const audibleEvents = targetSpec.non_speech_events.filter(ev =>
      effectiveTimeMs >= ev.start_ms && effectiveTimeMs < ev.end_ms);
    const gasp = audibleEvents.find(ev => /gasp/i.test(ev.label));
    this.sfxBoxEl.textContent = audibleEvents.map(ev => ev.label).join(' ');
    this.sfxBoxEl.style.display = audibleEvents.length ? 'inline-block' : 'none';
    const growth = gasp ? Math.min(1, (effectiveTimeMs - gasp.start_ms) /
      Math.max(1, Math.min(170, (gasp.end_ms - gasp.start_ms) * .4))) : 0;
    this.sfxBoxEl.style.transform = gasp ? 'scale(' + (1 + .54 * growth) + ')' : '';
    this.sfxBoxEl.style.color = gasp ? 'color-mix(in srgb, white, #e840df ' + growth*100 + '%)' : '';
    const { enableColorTurn, enableCrest, enablePop, enableHold } = this.profile;
    const intensity = Math.max(0, Math.min(1, this.profile.intensity));
    const whisper = this.captionBoxEl.classList.contains('cwi-caption-box--whisper');
    const neutral = 'var(--cwi-readahead-color)';
    const speaker = 'var(--cwi-speaker-color)';

    for (const [wordId, word] of this.wordSpecs) {
      const el = this.wordNodes.get(wordId)!;
      const ink = this.inkNodes.get(wordId)!;
      const elapsed = effectiveTimeMs - word.start_ms;
      const duration = Math.max(motion.minimum_ms, word.end_ms - word.start_ms);
      const lastGlyph = Math.max(0, ...(word.letter_offsets_ms || []));
      const waveEnd = word.wave_keys?.[word.wave_keys.length - 1]?.[0] ??
        (word.letter_offsets_ms ? lastGlyph + motion.glyph_jump[motion.glyph_jump.length - 1][0] : 0);
      const phase = elapsed < 0 ? 'pre' : elapsed >= Math.max(duration, waveEnd) ? 'post' : 'active';
      const previousPhase = this.wordPhases.get(wordId);

      if (phase !== previousPhase) {
        this.wordPhases.set(wordId, phase);
        ink.style.willChange = phase === 'active' ? 'transform' : 'auto';
        if (phase === 'pre') {
          this.lockedWordIds.delete(wordId);
          delete el.dataset.cwiLocked;
        } else {
          this.lockedWordIds.add(wordId);
          el.dataset.cwiLocked = 'true';
        }
        if (phase !== 'active') {
          ink.style.transform = '';
          for (const letter of Array.from(ink.children) as HTMLElement[]) {
            letter.style.color = '';
            letter.style.transform = '';
          }
          ink.style.color = phase === 'post' && enableColorTurn ? speaker : neutral;
        }
      }

      if (word.delivery_scale && word.delivery_scale !== 1) {
        const attack = Math.min(1, Math.max(0, elapsed / Math.min(240, duration * .4)));
        const release = Math.min(1, Math.max(0, (duration - elapsed) / Math.min(180, duration * .3)));
        const t = Math.min(attack, release);
        const scale = 1 + (word.delivery_scale - 1) * t*t*(3-2*t);
        ink.style.fontSize = scale + 'em';
        if (word.delivery_scale > 1) {
          const emphasis = Math.max(0, Math.min(1, (scale - 1) * 4));
          ink.style.setProperty('--cwi-wght', String(500 + (word.typography.wght - 500) * emphasis));
        }
      }
      const preparing = phase === 'pre' && word.letter_offsets_ms && !word.wave_keys?.length &&
        elapsed >= motion.glyph_jump[0][0];
      if (phase !== 'active' && !preparing) {
        if (phase === 'pre' && word.letter_offsets_ms) {
          for (const letter of Array.from(ink.children) as HTMLElement[]) letter.style.transform = '';
        }
        continue;
      }

      if (word.letter_offsets_ms && ink.children.length) {
        ink.style.transform = '';
        ink.style.color = neutral;
        for (let i = 0; i < ink.children.length; i++) {
          const compact = word.text.replace(/[^\p{L}\p{N}]/gu, '').length <= 3;
          const age = elapsed - (compact ? 0 : word.letter_offsets_ms[i]);
          const letter = ink.children[i] as HTMLElement;
          const jump = motion.glyph_jump;
          const nextJump = jump.findIndex(key => key[0] > age);
          const leftJump = jump[nextJump < 0 ? jump.length - 1 : Math.max(0, nextJump - 1)];
          const rightJump = nextJump < 0 ? leftJump : jump[nextJump];
          const progress = Math.max(0, (age - leftJump[0]) / Math.max(1, rightJump[0] - leftJump[0]));
          const deliveryAccent = word.delivery_scale !== undefined && word.delivery_scale !== 1;
          let shift = deliveryAccent ? 0 : leftJump[1] + progress * (rightJump[1] - leftJump[1]);
          const stretch = deliveryAccent || word.wave_keys?.length ? 1 : leftJump[2] + progress * (rightJump[2] - leftJump[2]);
          let mix = age < 0 ? 0 : Math.min(1, .45 + age / 84);
          if (word.wave_keys?.length) {
            const keys = word.wave_keys;
            const next = keys.findIndex(key => key[0] > elapsed);
            const left = keys[next < 0 ? keys.length - 1 : Math.max(0, next - 1)];
            const right = next < 0 ? left : keys[next];
            const u = Math.max(0, (elapsed - left[0]) / Math.max(1, right[0] - left[0]));
            shift = left[1] + u * (right[1] - left[1]);
            mix = left[2] + u * (right[2] - left[2]);
          }
          const motionStrength = (enableHold || enableCrest || enablePop) ? intensity : 0;
          letter.style.transformOrigin = 'center bottom';
          letter.style.transform = 'translateY(' + motionStrength * shift + 'em)' +
            (stretch === 1 ? '' : ' scaleY(' + (1 + motionStrength * (stretch - 1)) + ')');
          letter.style.color = !enableColorTurn || mix === 0 ? neutral : mix === 1 ? speaker
            : 'color-mix(in srgb, ' + neutral + ', ' + speaker + ' ' + mix * 100 + '%)';
        }
        continue;
      }

      const t = word.typography;
      const crest = enableCrest ? t.crest_scale : 1;
      const pop = enablePop && crest >= 1 ? t.pop_scale : 1;
      const peak = whisper ? Math.min(1.05, Math.max(0.96, crest * pop))
        : Math.min(1.72, Math.max(0.76, crest * pop));
      const ramp = Math.min(motion.ramp_ms, duration / 2);
      const progress = Math.min(elapsed / ramp, (duration - elapsed) / ramp, 1);
      const envelope = progress * progress * (3 - 2 * progress);
      const scale = 1 + intensity * (peak - 1) * envelope;
      const lift = enableHold && !whisper ? intensity * t.hold_lift_em * envelope : 0;
      ink.style.transform = 'translateY(' + lift.toFixed(4) + 'em) scale(' + scale.toFixed(4) + ')';
      const tint = Math.min(1, elapsed / motion.tint_ms);
      ink.style.color = !enableColorTurn || tint === 0 ? neutral : tint === 1 ? speaker
        : 'color-mix(in srgb, ' + neutral + ', ' + speaker + ' ' + (tint * 100).toFixed(2) + '%)';
    }
  }

  private clearActiveSegment(): void {
    this.captionBoxEl.innerHTML = '';
    this.captionBoxEl.style.display = 'none';
    this.captionBoxEl.classList.remove('cwi-caption-box--whisper');
    this.sfxBoxEl.style.display = 'none';
    this.sfxBoxEl.textContent = '';
    this.activeSegmentId = null;
    this.inkNodes.clear();
    this.wordNodes.clear();
    this.wordSpecs.clear();
    this.wordPhases.clear();
  }

  public clear(): void {
    this.specs = [];
    this.specWindows = [];
    this.activeSpecIndex = -1;
    this.lockedWordIds.clear();
    this.clearActiveSegment();
  }

  public destroy(): void {
    this.clear();
    this.shadowRoot.innerHTML = '';
  }

  public isWordLocked(wordId: string): boolean {
    return this.lockedWordIds.has(wordId);
  }

  public getWordCount(): number {
    return this.wordNodes.size;
  }

  public getActiveSegmentId(): string | null {
    return this.activeSegmentId;
  }
}
