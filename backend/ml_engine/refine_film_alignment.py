"""Refine an English film caption track against its matching 16 kHz mono WAV."""
import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

from backend.ml_engine.delivery_accents import apply_delivery
from backend.ml_engine.phone_alignment import PhoneAligner


def refine(audio_path, segments, device):
    bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
    model = bundle.get_model().to(device).eval()
    labels = bundle.get_labels()
    aligner = PhoneAligner()
    stats = Counter()
    prev_end = 0
    with sf.SoundFile(audio_path) as audio, torch.inference_mode():
        if audio.samplerate != 16000 or audio.channels != 1:
            raise ValueError("Expected a mono 16 kHz WAV")
        for segment in segments:
            words = segment["words"]
            if not words:
                continue
            names = [re.sub("[^a-z']", "", w["text"].lower()) for w in words]
            tokens = [c for c in "|".join(names).upper()]
            lo = max(0, words[0]["start_ms"]-450)
            hi = min(len(audio)//16, words[-1]["end_ms"]+550)
            audio.seek(lo*16)
            signal = audio.read((hi-lo)*16, dtype="float32")
            starts = [w["start_ms"] for w in words]
            ends = [w["end_ms"] for w in words]
            for w in words:
                w["letter_offsets_ms"] = [0]*len(w["text"])
            if all(names) and len(signal)>=400:
                t = time.perf_counter()
                emission = model(torch.from_numpy(signal).to(device)[None])[0].log_softmax(-1).cpu()
                ids = [labels.index(c) for c in tokens]
                if len(emission[0]) >= len(ids)+sum(a==b for a,b in zip(ids,ids[1:])):
                    path, scores = torchaudio.functional.forced_align(emission,torch.tensor([ids]))
                    spans = torchaudio.functional.merge_tokens(path[0],scores[0])
                    i = 0
                    for k,name in enumerate(names):
                        span = spans[i:i+len(name)]
                        first = lo+span[0].start*20+10
                        last = lo+span[-1].end*20+30
                        # Very weak lexical evidence in a film mix can belong to music.
                        if sum(p.score for p in span)/len(span)>-2.3:
                            starts[k] = first
                            ends[k] = last
                            stats["ctc_words"] += 1
                        i += len(name)+1
                stats["ctc_seconds"] += time.perf_counter()-t
            t=time.perf_counter()
            rows=[]
            if all(n and aligner.decoder.lookup_word(n) for n in names):
                try:
                    rows=aligner.align(names,(signal.clip(-1,1)*32767).astype("<i2").tobytes(),lo)
                except RuntimeError:
                    pass
            stats["phone_seconds"] += time.perf_counter()-t
            matched = [r[0] for r in rows]==names
            for i,w in enumerate(words):
                start = max(prev_end, starts[i])
                end = max(start+1,min(ends[i],starts[i+1]) if i+1<len(words) else ends[i])
                if matched:
                    _,phone_start,_,phones = rows[i]
                    # A local phone onset can refine the CTC evidence within two video frames.
                    if abs(phone_start-start)<=80:
                        start=max(prev_end,phone_start)
                        end=max(start+1,end)
                    if end-start>=170 and abs(phone_start-start)<180:
                        offsets=aligner.offsets(w["text"],phones,start)
                        if len(offsets)==len(w["text"]):
                            w["letter_offsets_ms"]=[min(x,end-start-1) for x in offsets]
                if len(set(w["letter_offsets_ms"]))>1:
                    stats["multi_group_words"]+=1
                w.update(start_ms=start,end_ms=end,duration_ms=end-start)
                prev_end=end
                stats["words"]+=1
    return stats


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("audio","captions","output"):
        parser.add_argument(arg,type=Path)
    args=parser.parse_args()
    start=time.perf_counter()
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    segments=json.loads(args.captions.read_bytes())
    stats=refine(args.audio,segments,device)
    stats['delivery_accents'] = apply_delivery(args.audio, segments)
    args.output.write_text(json.dumps(segments,indent=2),encoding="utf8")
    print(dict(stats),device,"elapsed",time.perf_counter()-start,"GPU MiB",torch.cuda.max_memory_allocated()/2**20)
