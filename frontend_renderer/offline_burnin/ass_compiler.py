"""Compile timed CWI film captions for FFmpeg's libass renderer."""

import json
from pathlib import Path
from typing import List

try:
    from backend.schemas.caption_spec import CaptionSpec
except ImportError:
    from typing import Any
    CaptionSpec = Any  # type: ignore


_MOTION = json.loads(
    (Path(__file__).resolve().parents[2] / "shared_schemas" / "caption_motion.json")
    .read_text(encoding="utf-8")
)


def hex_rgb_to_ass_bgr(hex_color: str, alpha_hex: str = "00") -> str:
    """Converts '#RRGGBB' to ASS '&HAABBGGRR&' format."""
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        return f"&H{alpha_hex}F7C34F&"
    r, g, b = clean[0:2], clean[2:4], clean[4:6]
    return f"&H{alpha_hex}{b.upper()}{g.upper()}{r.upper()}&"


def cs_to_ass_timestamp(total_cs: int) -> str:
    """Formats centiseconds as H:MM:SS.cc."""
    total_cs = max(0, int(total_cs))
    cs = total_cs % 100
    total_sec = total_cs // 100
    s = total_sec % 60
    total_min = total_sec // 60
    m = total_min % 60
    h = total_min // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ms_to_ass_timestamp(ms: int) -> str:
    """Formats milliseconds as H:MM:SS.cc (rounded to nearest centisecond)."""
    return cs_to_ass_timestamp(int(round(max(0, ms) / 10.0)))


def _wave_line(words, start_cs, end_cs, width, height, font_size, margin):
    """Position glyphs independently so a vertical wave preserves their size and advance."""
    from PIL import ImageFont

    font_path = Path(__file__).resolve().parents[1] / "assets/fonts/RobotoFlex.ttf"
    font = ImageFont.truetype(str(font_path), font_size)
    # libass normalizes ASS font size by the face's Windows ascent + descent.
    # Roboto Flex has 2048 units/em and Windows metrics of 2461 + 600.
    ass_size = sum(font.getmetrics())
    advance_scale = ass_size * 2048 / (3061 * font_size)
    # Shape letters with the same motion as a single run in libass.
    from itertools import groupby
    runs = []
    advances = []
    for word in words:
        offsets = word.letter_offsets_ms or [0] * len(word.text)
        if word.wave_keys or sum(c.isalnum() for c in word.text) <= 3:
            offsets = [0] * len(word.text)
        groups = [(offset, "".join(ch for _, ch in chars))
                  for offset, chars in groupby(zip(offsets, word.text), key=lambda item: item[0])]
        runs.append(groups)
        widths = []
        prefix = ""
        previous = 0
        for _, chars in groups:
            prefix += chars
            advance = font.getlength(prefix)
            widths.append((advance - previous) * advance_scale)
            previous = advance
        advances.append(widths)
    space = font.getlength(" ") * advance_scale
    total = sum(map(sum, advances)) + space * (len(words) - 1)
    fit = min(1, width * 0.92 / max(1, total))
    x = (width - total * fit) / 2
    size = font_size * fit
    y = height - margin - size * 1.2
    top = round(y - size * 0.32)
    bottom = round(height - margin + size * 0.12)
    box_width = round(total * fit + size * 0.5)
    box_left = round(x-size*.25)
    if any(w.delivery_scale > 1 for w in words):
        # Reserve the largest active word's extra width and ascent before playback.
        extra_width = max(sum(row)*fit*(w.delivery_scale-1) for w,row in zip(words, advances))
        extra_height = size*(max(w.delivery_scale for w in words)-1)
        y += min(extra_height*.45, margin*.55)
        bottom = round(y + size*1.32)
        top = round(y-size*.32-extra_height)
        box_left -= round(extra_width/2)
        box_width += round(extra_width)
    begin, end = cs_to_ass_timestamp(start_cs), cs_to_ass_timestamp(end_cs)
    box = (f"{{\\an7\\pos({box_left},{top})\\1c&H000000&\\1a&H14&\\p1}}"
           f"m 0 0 l {box_width} 0 {box_width} {bottom-top} 0 {bottom-top}")
    events = [f"Dialogue: 0,{begin},{end},CWI_Ink,,0,0,0,,{box}"]
    for word, widths, groups in zip(words, advances, runs):
        rgb = bytes.fromhex(word.speaker.color_hex[1:])

        def color(mix):
            bgr = [round(255 + mix * (channel - 255)) for channel in reversed(rgb)]
            return "&H" + bytes(bgr).hex() + "&"

        for (offset, ch), advance in zip(groups, widths):
            onset = word.start_ms + offset
            keys = {start_cs: (0, 0, 1), end_cs: (0, 1, 1)}
            if word.wave_keys:
                samples = [(word.start_ms + t, dy, mix, 1) for t, dy, mix in word.wave_keys]
            else:
                scale_accent = word.delivery_scale != 1
                samples = [
                    (onset + age, 0 if scale_accent else dy, (0 if age < 0 else min(1, .45 + age / 84)),
                     1 if scale_accent else stretch)
                    for age, dy, stretch in _MOTION["glyph_jump"]
                ]
            for t, dy, mix, stretch in samples:
                cs = (onset + 9) // 10 if t == onset else int(t // 10)
                if start_cs <= cs <= end_cs:
                    keys[cs] = dy, mix, stretch
            # Keep the incoming segment neutral right up to the acoustic onset.
            turn_cs = (onset + 9) // 10
            if not word.wave_keys and start_cs <= turn_cs <= end_cs:
                for cs in keys:
                    if cs < turn_cs:
                        dy, _, stretch = keys[cs]
                        keys[cs] = dy, 0, stretch
            ordered = sorted(keys.items())
            for (a, (ya, ca, sa)), (b, (yb, cb, sb)) in zip(ordered, ordered[1:]):
                tags = (rf"\an7\fs{sum(font.getmetrics())*fit:.2f}\b{word.typography.wght}"
                        rf"\move({x:.2f},{y+size*(ya+1-sa):.2f},{x:.2f},{y+size*(yb+1-sb):.2f})"
                        rf"\fscy{sa*100:.2f}\1c{color(ca)}"
                        rf"\t(0,{(b-a)*10},\fscy{sb*100:.2f}\1c{color(ca if b == turn_cs and not word.wave_keys else cb)})")
                events.append(f"Dialogue: 1,{cs_to_ass_timestamp(a)},{cs_to_ass_timestamp(b)},"
                              f"CWI_Ink,,0,0,0,,{{{tags}}}{ch}")
            x += advance * fit
        x += space * fit
    if any(w.delivery_scale != 1 for w in words):
        # Sample layout on the ASS clock. Word advances change together as the voice swells.
        spans = [sum(row) * fit for row in advances]
        owners = [i for i, groups in enumerate(runs) for _ in groups]
        origins = [(width-total*fit)/2 + sum(spans[:i]) + i*space*fit for i in range(len(words))]
        import re
        from functools import lru_cache

        @lru_cache(None)
        def layout(cs):
            scales = []
            for w in words:
                d = max(1, w.end_ms-w.start_ms)
                age = cs*10-w.start_ms
                u = max(0, min(1, age/min(240,d*.4), (d-age)/min(180,d*.3)))
                scales.append(1+(w.delivery_scale-1)*u*u*(3-2*u))
            extra = [(s-1)*span for s, span in zip(scales, spans)]
            return scales, extra

        output = [events[0]]
        glyph = -1
        for line in events[1:]:
            fields = line.split(",", 9)
            def clock(stamp):
                h,m,s = stamp.split(":")
                return round((int(h)*3600+int(m)*60+float(s))*100)
            a,b = map(clock, fields[1:3])
            if a == start_cs:
                glyph += 1
            owner = owners[glyph]
            move = re.search(r"\\move\(([^)]+)\)", fields[9])
            x0,y0,_,y1 = map(float, move[1].split(","))
            color_tags = re.findall(r"\\1c&H([0-9a-fA-F]{6})&",fields[9])
            for cs in range(a,b,2):
                scales,extra = layout(cs)
                scale = scales[owner]
                x1 = x0 + sum(extra[:owner])-sum(extra)/2 + (x0-origins[owner])*(scale-1)
                u = (cs-a)/(b-a)
                ypos = y0+(y1-y0)*u-size*(scale-1)
                tint = bytes(round(l+(r-l)*u) for l,r in zip(bytes.fromhex(color_tags[0]),bytes.fromhex(color_tags[1]))).hex()
                fields[1:3] = [cs_to_ass_timestamp(cs),cs_to_ass_timestamp(min(b,cs+2))]
                weight = round(500+(words[owner].typography.wght-500)*max(0, min(1, (scale-1)*4))) if words[owner].delivery_scale > 1 else words[owner].typography.wght
                face = r"\fnCWI Speech Semibold\b0" if words[owner].delivery_scale > 1 and weight >= 590 else f"\\b{weight}"
                stretch = re.findall(r"\\fscy([0-9.]+)",fields[9])
                stretch_pct = float(stretch[0]) + (float(stretch[1])-float(stretch[0]))*u
                tags = (f"\\an7\\pos({x1:.2f},{ypos:.2f})\\fs{sum(font.getmetrics())*fit*scale:.2f}"
                        f"{face}\\fscy{stretch_pct:.2f}\\1c&H{tint}&")
                output.append(",".join(fields[:9])+f",{{{tags}}}"+line.rsplit("}",1)[1])
        return output
    return events


def compile_captionspec_to_ass(
    specs: List[CaptionSpec],
    video_width: int = 1920,
    video_height: int = 1080,
) -> str:
    """
    Compiles CaptionSpec v2.0-cwi segments into an Advanced SubStation Alpha (.ass) script
    matching the official Caption with Intention visual specification.
    """
    baseline_font_px = int(round(video_height * 0.050))  # Cinema scale (~54px @ 1080p, matches reference)
    whisper_font_px = int(round(video_height * 0.036))   # 0.72x whisper scale (~39px @ 1080p)
    sfx_font_px = int(round(video_height * 0.038))       # Compact SFX label (~41px @ 1080p)

    margin_v_px = int(round(video_height * 0.055))       # Lower 20% cinema safe zone
    sfx_margin_v_px = int(round(video_height * 0.125))   # Stacked directly above dialogue

    # Crisp #FFFFFF read-ahead color (matching Forrest Gump & Toy Story reference)
    read_ahead_ass = "&H00FFFFFF&"
    # Transparent glyph outline (&HFF000000&) so libass BorderStyle 4 renders zero halo
    transparent_outline_ass = "&HFF000000&"
    # 92% opaque sharp black seamless cinema strip box (&H14000000&)
    box_bg_ass = "&H14000000&"

    header = f"""[Script Info]
; Script generated by Automated Caption with Intention (CwiRenderer v2.0-cwi)
Title: Caption with Intention Expressive Subtitles
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709
PlayResX: {video_width}
PlayResY: {video_height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: CWI_Default,Roboto Flex,{baseline_font_px},&H00F7C34F&,{read_ahead_ass},{transparent_outline_ass},{box_bg_ass},500,0,0,0,100,100,0,0,4,12,0,2,80,80,{margin_v_px},1
Style: CWI_Whisper,Roboto Flex,{whisper_font_px},&H00F7C34F&,{read_ahead_ass},{transparent_outline_ass},{box_bg_ass},340,0,0,0,100,100,0,0,4,8,0,2,80,80,{margin_v_px},1
Style: CWI_Ink,Roboto Flex,{baseline_font_px},&H00FFFFFF,&H00FFFFFF,&HFF000000,&HFF000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: CWI_SFX,Roboto Flex,{sfx_font_px},&H00FFFFFF&,&H00FFFFFF&,{transparent_outline_ass},{box_bg_ass},500,0,0,0,100,100,0,0,4,8,0,2,80,80,{sfx_margin_v_px},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    event_lines: List[str] = []
    prev_line_end_ms = 0
    prev_line_end_cs = 0

    for spec_idx, spec in enumerate(specs):
        # Render non-speech events (<|BGM|>, [Beep], [laughter], [sighs]) on Layer 1 above speech
        for ev in spec.non_speech_events:
            s_ts = ms_to_ass_timestamp(ev.start_ms)
            e_ts = ms_to_ass_timestamp(ev.end_ms)
            ev_dur = max(120, ev.end_ms - ev.start_ms)
            is_vocal = any(
                k in ev.label.lower()
                for k in ("gasp", "laugh", "sigh", "cry", "scream", "cough", "groan")
            )
            if "gasp" in ev.label.lower():
                attack = min(170, round(ev_dur * .4))
                event_lines.append(
                    f"Dialogue: 1,{s_ts},{e_ts},CWI_SFX,SFX,0,0,{sfx_margin_v_px},,"
                    f"{{\\b800\\1c&HFFFFFF&\\fscx100\\fscy100"
                    f"\\t(0,{attack},\\1c&HDF40E8&\\fscx154\\fscy154)}}{ev.label}"
                )
            elif is_vocal and spec.words:
                spk_bgr = hex_rgb_to_ass_bgr(spec.words[0].speaker.color_hex, "00")
                peak_t = max(30, min(120, int(round(ev_dur * 0.22))))
                event_lines.append(
                    f"Dialogue: 1,{s_ts},{e_ts},CWI_SFX,SFX,0,0,{sfx_margin_v_px},,"
                    f"{{\\b800\\1c{spk_bgr}\\t(0,{peak_t},0.45,\\fscx145\\fscy145)"
                    f"\\t({peak_t},{ev_dur},1.35,\\fscx110\\fscy110)}}{ev.label}"
                )
            else:
                event_lines.append(
                    f"Dialogue: 1,{s_ts},{e_ts},CWI_SFX,SFX,0,0,{sfx_margin_v_px},,"
                    f"{{\\b500\\1c&H00FFFFFF&}}{ev.label}"
                )

        if not spec.words:
            continue

        # Clamp both line_start_ms (>= prev_line_end_ms) AND last_offset_ms (<= next_first_onset_ms)
        # so consecutive subtitle cards NEVER overlap on screen.
        first_onset_ms = spec.words[0].start_ms
        next_first_onset_ms = None
        for nxt in specs[spec_idx + 1 :]:
            if nxt.words:
                next_first_onset_ms = nxt.words[0].start_ms
                break

        raw_end_ms = spec.words[-1].end_ms + 280
        last_offset_ms = (
            min(raw_end_ms, next_first_onset_ms)
            if next_first_onset_ms is not None
            else raw_end_ms
        )
        last_offset_ms = max(first_onset_ms + 100, last_offset_ms)

        offset_ms = getattr(spec, "presentation_offset_ms", 1750)
        line_start_ms = max(prev_line_end_ms, first_onset_ms - offset_ms)
        line_start_ms = max(0, min(first_onset_ms, line_start_ms))
        if line_start_ms < prev_line_end_ms:
            line_start_ms = prev_line_end_ms
        if last_offset_ms <= line_start_ms:
            last_offset_ms = line_start_ms + 120

        # Exact centisecond line bounds (zero overlap at centisecond granularity)
        line_start_cs = max(prev_line_end_cs, int(round(line_start_ms / 10.0)))
        line_end_cs = max(line_start_cs + 1, int(round(last_offset_ms / 10.0)))
        prev_line_end_cs = line_end_cs
        prev_line_end_ms = line_end_cs * 10

        # Whole-line whisper detection (matches Buzz's "Why don't they answer?" reference)
        avg_crest = sum(w.typography.crest_scale for w in spec.words) / max(1, len(spec.words))
        is_whisper_line = avg_crest < 0.88
        style_name = "CWI_Whisper" if is_whisper_line else "CWI_Default"

        s_line_ts = cs_to_ass_timestamp(line_start_cs)
        e_line_ts = cs_to_ass_timestamp(line_end_cs)

        if any(getattr(w, "letter_offsets_ms", None) for w in spec.words):
            event_lines.extend(_wave_line(spec.words, line_start_cs, line_end_cs,
                                          video_width, video_height,
                                          whisper_font_px if is_whisper_line else baseline_font_px,
                                          margin_v_px))
            continue

        line_start_origin_ms = line_start_cs * 10
        tokens_ass: List[str] = []

        for w in spec.words:
            spk_bgr = hex_rgb_to_ass_bgr(w.speaker.color_hex)
            onset = max(0, w.start_ms - line_start_origin_ms)
            duration = max(_MOTION["minimum_ms"], w.end_ms - w.start_ms)
            ramp = min(_MOTION["ramp_ms"], duration // 2)
            crest = w.typography.crest_scale
            peak = crest * (w.typography.pop_scale if crest >= 1 else 1)
            if is_whisper_line:
                peak = min(1.05, max(0.96, peak))
            else:
                peak = min(1.72, max(0.76, peak))

            # ASS scales inline text in its layout. Keep horizontal advances
            # fixed and animate height so adjacent words stay put.
            scale = []
            for start, initial, target in [
                (onset, 1.0, peak),
                (onset + duration - ramp, peak, 1.0),
            ]:
                for i in range(1, 5):
                    u = i / 4
                    eased = u * u * (3 - 2 * u)
                    value = 100 * (initial + (target - initial) * eased)
                    lo = start + round(ramp * (i - 1) / 4)
                    hi = start + round(ramp * u)
                    scale.append(f"\\t({lo},{hi},\\fscy{value:.2f})")

            overrides = (
                f"\\fscy100\\b{w.typography.wght}\\1c{read_ahead_ass}"
                f"\\t({onset},{onset + _MOTION['tint_ms']},\\1c{spk_bgr})"
                + "".join(scale)
            )
            tokens_ass.append(f"{{{overrides}}}{w.text}{{\\fscy100}}")

        joined_text = " ".join(tokens_ass)
        event_lines.append(
            f"Dialogue: 0,{s_line_ts},{e_line_ts},{style_name},{spec.words[0].speaker.id},0,0,{margin_v_px},,{joined_text}"
        )

    return header + "\n".join(event_lines) + "\n"
