"""Time English caption groups from audio using letter CTC or dictionary phone alignment."""
import argparse
import json
import re
from pathlib import Path

import pyphen
import soundfile as sf
import torch
import torchaudio


def align_groups(audio, rate, captions, backend="letter"):
    if rate != 16000 or audio.ndim != 1:
        raise ValueError("Expected mono 16 kHz speech audio")
    dictionary = pyphen.Pyphen(lang="en_US")
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    labels = bundle.get_labels()
    model = bundle.get_model().eval() if backend == "letter" else None
    if backend == "phone":
        from backend.ml_engine.phone_alignment import PhoneAligner
        phone_aligner = PhoneAligner()
    for segment in captions:
        for word in segment["words"]:
            text = word["text"]
            match = re.fullmatch(r"([A-Za-z]+)([.,?!]*)", text)
            if not match or word.get("wave_keys") or word.get("delivery_scale", 1) != 1:
                continue
            spelling = match[1].lower()
            family = spelling in {"caption", "captions", "captioning", "captioned"}
            # Keep authored simultaneous and paired cues; repair isolated initial letters.
            previous = word.get("letter_offsets_ms") or []
            if previous and not family and (len(previous)<2 or previous[1]==0):
                continue
            groups = dictionary.inserted(spelling).split("-")
            if min(map(len, groups)) < 2 or len(groups)==1:
                word["letter_offsets_ms"] = [0]*len(text)
                continue
            start,end = word["start_ms"],word["end_ms"]
            lo = max(0,start-120)
            clip = torch.from_numpy(audio[lo*16:(end+120)*16])
            if backend == "phone":
                word["letter_offsets_ms"] = [0]*len(text)
                if phone_aligner.decoder.lookup_word(spelling):
                    pcm = (clip.clamp(-1, 1)*32767).short().numpy().tobytes()
                    try:
                        rows = phone_aligner.align([spelling], pcm, lo)
                    except RuntimeError:
                        continue
                    if len(rows) == 1 and rows[0][0] == spelling:
                        offsets = phone_aligner.offsets(text, rows[0][3], start)
                        word["letter_offsets_ms"] = [min(t, end-start-1) for t in offsets]
                continue
            targets = torch.tensor([[labels.index(c) for c in spelling.upper()]])
            if len(clip) < 400 + 320*(len(spelling)+sum(a==b for a,b in zip(spelling,spelling[1:]))):
                word["letter_offsets_ms"] = [0]*len(text)
                continue
            with torch.inference_mode():
                scores = model(clip[None])[0].log_softmax(-1)
                path, confidence = torchaudio.functional.forced_align(scores,targets)
                spans = torchaudio.functional.merge_tokens(path[0],confidence[0])
            offsets = []
            for group in groups:
                i = len(offsets)
                # The transition lies between consecutive token evidence peaks.
                boundary = (spans[i-1].end + spans[i].start)*10+lo-start+12 if i else 0
                offsets.extend([min(max(0,boundary),end-start-1)]*len(group))
            word["letter_offsets_ms"] = offsets+[offsets[-1]]*len(match[2])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("audio","captions","output"):
        parser.add_argument(arg,type=Path)
    parser.add_argument("--backend", choices=("letter", "phone"), default="letter")
    args=parser.parse_args()
    captions=json.loads(args.captions.read_bytes())
    audio,rate=sf.read(args.audio,dtype="float32")
    torch.set_num_threads(3)
    align_groups(audio,rate,captions,args.backend)
    args.output.write_text(json.dumps(captions,indent=2),encoding="utf8")
