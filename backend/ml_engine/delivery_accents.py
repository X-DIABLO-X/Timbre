"""Infer whole-word delivery accents from sustained energy in timed English dialogue."""
from bisect import bisect_left, bisect_right
from itertools import groupby

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt


def apply_delivery(audio_path, segments):
    words = [word for segment in segments for word in segment["words"]]
    if not words:
        return 0
    starts = [w["start_ms"] for w in words]
    levels = np.full(len(words), -90.0)
    sustained = levels.copy()
    with sf.SoundFile(audio_path) as audio:
        rate = audio.samplerate
        band = butter(3, (300, 3500), btype="bandpass", fs=rate, output="sos")
        hop = round(rate * .02)
        for i, word in enumerate(words):
            start = min(len(audio), round(starts[i]*rate/1000))
            audio.seek(start)
            samples = audio.read(round(word["duration_ms"]*rate/1000), always_2d=True)
            frames = len(samples)//hop
            if frames:
                speech = sosfilt(band, samples.mean(axis=1))[:frames*hop].reshape(frames, hop)
                db = 10*np.log10(1e-10 + np.mean(speech**2, axis=1))
                sustained[i], levels[i] = np.percentile(db, [35, 70])

    # Exclude an entire repeated call from its own conversational baseline.
    repeated = np.zeros(len(words), dtype=bool)
    for _, indices in groupby(range(len(words)), key=lambda i: words[i]["text"].casefold().strip(".,!?")):
        run = []
        for i in indices:
            if run and starts[i] - words[run[-1]]["end_ms"] > 2200:
                if len(run) >= 3:
                    repeated[run] = True
                run = []
            run.append(i)
        if len(run) >= 3:
            repeated[run] = True

    count = 0
    for i, word in enumerate(words):
        if word.get("delivery_scale", 1) != 1 or word["duration_ms"] < 160:
            continue
        lo = bisect_left(starts, starts[i]-45000)
        hi = bisect_right(starts, starts[i]+45000)
        context = levels[lo:hi][~repeated[lo:hi]]
        if context.size < 5:
            continue
        gain = levels[i] - np.median(context)
        chant = repeated[i] and gain >= 4 and sustained[i] >= -30
        shout = gain >= 8 and sustained[i] >= -24 and (
            word["text"].endswith("!") or (gain >= 12 and word["duration_ms"] >= 300))
        if chant or shout:
            word["delivery_scale"] = round(float(np.clip(1.22 + gain*.018, 1.30, 1.58)), 3)
            word["typography"]["wght"] = max(760, word["typography"]["wght"])
            word["letter_offsets_ms"] = [0]*len(word["text"])
            count += 1
    return count
