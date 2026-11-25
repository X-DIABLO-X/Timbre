import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import { CwiRenderer } from './cwi_renderer';
import { CaptionSpec, WordToken } from './types';

// Minimal DOM & ShadowRoot harness so CwiRenderer runs directly in Vitest's Node environment
class MockStyle {
  private props = new Map<string, string>();
  public display = '';
  public color = '';
  public transform = '';
  public willChange = '';

  public setProperty(name: string, value: string): void {
    this.props.set(name, value);
  }

  public getPropertyValue(name: string): string {
    return this.props.get(name) ?? '';
  }
}

class MockClassList {
  private classes = new Set<string>();

  public add(cls: string): void {
    this.classes.add(cls);
  }

  public remove(cls: string): void {
    this.classes.delete(cls);
  }

  public contains(cls: string): boolean {
    return this.classes.has(cls);
  }

  public toggle(cls: string, force?: boolean): boolean {
    if (force === undefined) {
      if (this.classes.has(cls)) {
        this.classes.delete(cls);
        return false;
      }
      this.classes.add(cls);
      return true;
    }
    if (force) {
      this.classes.add(cls);
      return true;
    }
    this.classes.delete(cls);
    return false;
  }
}

class MockElement {
  public tagName: string;
  public className = '';
  public style = new MockStyle();
  public classList = new MockClassList();
  public dataset: Record<string, string> = {};
  public children: MockElement[] = [];
  public shadowRoot: MockShadowRoot | null = null;
  private _textContent = '';

  constructor(tagName: string) {
    this.tagName = tagName.toUpperCase();
  }

  public get textContent(): string {
    if (this.children.length === 0) {
      return this._textContent;
    }
    return this.children.map((c) => c.textContent).join('');
  }

  public set textContent(val: string) {
    this.children = [];
    this._textContent = val;
  }

  public get innerHTML(): string {
    return this.children.map((c) => c.textContent).join('');
  }

  public set innerHTML(val: string) {
    this.children = [];
    this._textContent = val;
  }

  public appendChild(child: MockElement): MockElement {
    this.children.push(child);
    return child;
  }

  public attachShadow(): MockShadowRoot {
    this.shadowRoot = new MockShadowRoot();
    return this.shadowRoot;
  }

  public findByClass(cls: string): MockElement | null {
    if (this.className.split(/\s+/).includes(cls)) return this;
    for (const child of this.children) {
      const found = child.findByClass(cls);
      if (found) return found;
    }
    return null;
  }

  public findAllByClass(cls: string): MockElement[] {
    const out: MockElement[] = [];
    if (this.className.split(/\s+/).includes(cls)) out.push(this);
    for (const child of this.children) {
      out.push(...child.findAllByClass(cls));
    }
    return out;
  }
}

class MockShadowRoot extends MockElement {
  constructor() {
    super('#shadow-root');
  }
}

function makeWord(overrides: Partial<WordToken> & { word_id: string; text: string; start_ms: number; end_ms: number }): WordToken {
  return {
    duration_ms: overrides.end_ms - overrides.start_ms,
    speaker: { id: 'SPK_00', state: 'stable', color_hex: '#4FC3F7' },
    prosody: {
      rms_db: -18,
      f0_word_hz: 135,
      f0_speaker_median_hz: 130,
      prominence_score: 0.5,
      isolated_silence_hold: false,
    },
    typography: {
      crest_scale: 1.12,
      crest_sustain_scale: 0.784,
      pop_scale: 1.15,
      wght: 600,
      wdth: 100,
      grad: 40,
      hold_lift_em: 0,
      opsz: 14,
      slnt: 0,
      xtra: 468,
      xopq: 96,
      yopq: 79,
      ytas: 750,
      ytde: -203,
    },
    ...overrides,
  };
}

function makeSpec(
  segment_id: string,
  words: WordToken[],
  non_speech_events: CaptionSpec['non_speech_events'] = []
): CaptionSpec {
  return {
    schema_version: '2.0-cwi',
    segment_id,
    presentation_offset_ms: 1750,
    work_area_box: { bottom_pct: 20, bg_opacity: 0.9 },
    non_speech_events,
    words,
  };
}

function extractScaleX(transform: string): number {
  const m = transform.match(/scale\(([0-9.+-]+)\)/);
  return m ? parseFloat(m[1]) : 1.0;
}

describe('CwiRenderer Real Engine Tests', () => {
  const originalDocument = (globalThis as Record<string, unknown>).document;

  beforeAll(() => {
    (globalThis as Record<string, unknown>).document = {
      createElement: (tag: string) => new MockElement(tag),
    };
  });

  afterAll(() => {
    if (originalDocument === undefined) {
      delete (globalThis as Record<string, unknown>).document;
    } else {
      (globalThis as Record<string, unknown>).document = originalDocument;
    }
  });

  function createRenderer() {
    const host = new MockElement('div');
    const renderer = new CwiRenderer(host as unknown as HTMLElement);
    const shadow = host.shadowRoot!;
    const getCaptionBox = () => shadow.findByClass('cwi-caption-box')!;
    const getSfxBox = () => shadow.findByClass('cwi-sfx-box')!;
    const getWords = () => shadow.findAllByClass('cwi-word');
    const getInk = (wordEl: MockElement) => wordEl.findByClass('cwi-word-ink')!;
    return { host, renderer, shadow, getCaptionBox, getSfxBox, getWords, getInk };
  }

  describe('Windowing, Binary Search & Active-Index Cache', () => {
    const sampleSpecs: CaptionSpec[] = [
      makeSpec('seg_0014', [
        makeWord({ word_id: 'w_0014_01', text: 'Richer', start_ms: 120866, end_ms: 121500 }),
      ]),
      makeSpec('seg_0015', [
        makeWord({ word_id: 'w_0015_01', text: 'Our', start_ms: 165198, end_ms: 165417 }),
        makeWord({ word_id: 'w_0015_02', text: 'warriors', start_ms: 165417, end_ms: 166001 }),
        makeWord({ word_id: 'w_0015_03', text: "couldn't", start_ms: 166001, end_ms: 166585 }),
      ]),
    ];

    it('hides captions during long silence (140,000ms)', () => {
      const { renderer, getCaptionBox } = createRenderer();
      renderer.setCaptionSpecs(sampleSpecs);

      renderer.tick(140000);
      expect(renderer.getActiveSegmentId()).toBeNull();
      expect(getCaptionBox().style.display).toBe('none');
    });

    it('enters read-ahead 1.75s before segment 15 onset (163,448ms)', () => {
      const { renderer, getCaptionBox } = createRenderer();
      renderer.setCaptionSpecs(sampleSpecs);

      renderer.tick(165198 - 1750);
      expect(renderer.getActiveSegmentId()).toBe('seg_0015');
      expect(getCaptionBox().style.display).toBe('flex');
      expect(renderer.getWordCount()).toBe(3);
    });

    it('selects segment 15 at 166,000ms without leakage of seg_0014', () => {
      const { renderer } = createRenderer();
      renderer.setCaptionSpecs(sampleSpecs);

      renderer.tick(121000);
      expect(renderer.getActiveSegmentId()).toBe('seg_0014');

      renderer.tick(166000);
      expect(renderer.getActiveSegmentId()).toBe('seg_0015');
      expect(renderer.getWordCount()).toBe(3);
    });

    it('scales accurately across 1,500 segments for forward playback, random seeks, and backward seeks', () => {
      const { renderer } = createRenderer();
      const manySpecs: CaptionSpec[] = [];
      // 1,500 segments spaced 5,000ms apart (1,200ms duration each -> clean silence gap between holdEnd and next readAhead)
      for (let i = 0; i < 1500; i++) {
        const start = i * 5000 + 500;
        const end = start + 1200;
        manySpecs.push(
          makeSpec(`seg_${i}`, [
            makeWord({ word_id: `w_${i}_0`, text: `word${i}`, start_ms: start, end_ms: end }),
          ])
        );
      }
      renderer.setCaptionSpecs(manySpecs);

      // Sequential forward playback (hits O(1) cache)
      for (let i = 0; i < 1500; i += 25) {
        renderer.tick(i * 5000 + 800);
        expect(renderer.getActiveSegmentId()).toBe(`seg_${i}`);
      }

      // Random & backward seeks (hits O(log N) binary search)
      renderer.tick(1499 * 5000 + 600);
      expect(renderer.getActiveSegmentId()).toBe('seg_1499');

      renderer.tick(42 * 5000 + 600);
      expect(renderer.getActiveSegmentId()).toBe('seg_42');

      renderer.tick(0);
      expect(renderer.getActiveSegmentId()).toBe('seg_0'); // inside read-ahead of seg_0 (500 - 1750 < 0)

      // Silence gap between seg_10 (holdEnd = 52,060) and seg_11 (readAheadStart = 53,750)
      renderer.tick(10 * 5000 + 2500);
      expect(renderer.getActiveSegmentId()).toBeNull();
    });
  });

  describe('Whole-word film animation', () => {
    const spec = makeSpec('seg_motion', [
      makeWord({ word_id: 'w_1', text: 'Hello!', start_ms: 1000, end_ms: 1500 }),
      makeWord({ word_id: 'w_2', text: 'Again.', start_ms: 1700, end_ms: 2000 }),
    ]);

    it('advances only the timed letters and restores read-ahead on a backward seek', () => {
      const { renderer, getWords, getInk } = createRenderer();
      const word = makeWord({ word_id: 'w_sync', text: 'Sync', start_ms: 1000, end_ms: 1175 });
      word.letter_offsets_ms = [0, 42, 83, 125];
      renderer.setCaptionSpecs([makeSpec('seg_sync', [word])]);
      renderer.tick(958);
      const ink = getInk(getWords()[0]);
      expect(ink.children[0].style.transform).toBe('translateY(0.073em) scaleY(0.99)');
      renderer.tick(1083);
      expect(ink.children[0].style.color).toBe('var(--cwi-speaker-color)');
      expect(ink.children[0].style.transform).toBe('translateY(-0.104em) scaleY(1.018)');
      expect(ink.children[3].style.color).toBe('var(--cwi-readahead-color)');
      renderer.tick(1208);
      expect(ink.children[3].style.transform).toBe('translateY(-0.104em) scaleY(1.018)');
      renderer.tick(820);
      expect(ink.children[0].style.transform).toBe('');
      expect(ink.style.color).toBe('var(--cwi-readahead-color)');
    });

    it('keeps upcoming words neutral, tints the full word and settles without moving its wrapper', () => {
      const { renderer, getWords, getInk } = createRenderer();
      renderer.setCaptionSpecs([spec]);
      renderer.tick(999);
      const [first, next] = getWords();
      const ink = getInk(first);
      expect(ink.textContent).toBe('Hello!');
      expect(ink.style.color).toBe('var(--cwi-readahead-color)');
      expect(ink.style.willChange).toBe('auto');

      renderer.tick(1000);
      expect(ink.style.color).toBe('var(--cwi-readahead-color)');
      expect(extractScaleX(ink.style.transform)).toBe(1);
      expect(renderer.isWordLocked('w_1')).toBe(true);

      renderer.tick(1035);
      expect(ink.style.color).toContain('var(--cwi-speaker-color) 50.00%');
      expect(extractScaleX(ink.style.transform)).toBeGreaterThan(1.06);

      renderer.tick(1100);
      expect(ink.style.color).toBe('var(--cwi-speaker-color)');
      expect(extractScaleX(ink.style.transform)).toBeCloseTo(1.288);
      expect(first.style.transform).toBe('');
      expect(getInk(next).style.color).toBe('var(--cwi-readahead-color)');

      renderer.tick(1450);
      expect(extractScaleX(ink.style.transform)).toBeCloseTo(1.144);
      renderer.tick(1500);
      expect(ink.style.transform).toBe('');
      expect(ink.style.willChange).toBe('auto');
      expect(ink.style.color).toBe('var(--cwi-speaker-color)');

      renderer.tick(990);
      expect(ink.style.color).toBe('var(--cwi-readahead-color)');
      expect(renderer.isWordLocked('w_1')).toBe(false);
      expect(first.dataset.cwiLocked).toBeUndefined();
    });
  });

  describe('syncOffsetMs Calibration', () => {
    const spec = makeSpec('seg_sync', [
      makeWord({ word_id: 'w_sync', text: 'Sync', start_ms: 2000, end_ms: 2500 }),
    ]);

    it('defaults to 0 and shifts word evaluation timing when configured', () => {
      const { renderer, getWords, getInk } = createRenderer();
      expect(renderer.getSyncOffsetMs()).toBe(0);
      renderer.setCaptionSpecs([spec]);

      // Without offset, t = 1900ms is pre-onset
      renderer.tick(1900);
      const ink = getInk(getWords()[0]);
      expect(ink.style.color).toContain('--cwi-readahead-color');

      // With +100ms offset, t = 1900ms evaluates as 2000ms (exact onset!)
      renderer.setSyncOffsetMs(100);
      expect(renderer.getSyncOffsetMs()).toBe(100);
      renderer.tick(1900);
      expect(ink.style.color).toContain('--cwi-readahead-color');
      renderer.tick(1935);
      expect(ink.style.color).toContain('var(--cwi-speaker-color) 50.00%');
    });
  });

  describe('Wordless SFX-only segments and Unicode', () => {
    it('mounts and displays wordless SFX-only segments while hiding empty captionBox', () => {
      const { renderer, getCaptionBox, getSfxBox } = createRenderer();
      const sfxOnlySpec = makeSpec(
        'seg_sfx_only',
        [],
        [{ type: 'LAUGHTER', label: '[laughter]', start_ms: 5000, end_ms: 7000, confidence: 0.95 }]
      );
      renderer.setCaptionSpecs([sfxOnlySpec]);

      renderer.tick(5500);
      expect(renderer.getActiveSegmentId()).toBe('seg_sfx_only');
      expect(getSfxBox().style.display).toBe('inline-block');
      expect(getSfxBox().textContent).toBe('[laughter]');
      expect(getCaptionBox().style.display).toBe('none');
    });

    it('preserves text shaping within a single word span', () => {
      const { renderer, getWords, getInk } = createRenderer();
      // 'cafe\u0301' (4 graphemes, 5 code units) and family emoji '👨‍👩‍👧‍👦' (1 grapheme, 11 code units)
      const unicodeSpec = makeSpec('seg_unicode', [
        makeWord({ word_id: 'w_u1', text: 'cafe\u0301', start_ms: 1000, end_ms: 1500 }),
        makeWord({ word_id: 'w_u2', text: '👨‍👩‍👧‍👦!', start_ms: 1500, end_ms: 2000 }),
      ]);
      renderer.setCaptionSpecs([unicodeSpec]);

      renderer.tick(1000);
      const words = getWords();
      expect(getInk(words[0]).textContent).toBe(unicodeSpec.words[0].text);
      expect(getInk(words[1]).textContent).toBe(unicodeSpec.words[1].text);
    });
  });
});
