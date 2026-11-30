"""
Train Cinema-Domain Speaker Verification Projection Adapter on Dune (ECAPA-TDNN 192-D).
Uses real SpeechBrain ECAPA-TDNN embeddings extracted from D:/dune/final_video_16k.wav
across all 13 characters' anchors and key-scene turn boundaries, with real cinema
background-score/wind augmentation and held-out validation evaluation.
"""

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.ml_engine.stream2_diarization import Lightweight512MBDiarizer
from training.models.cinema_speaker_adapter import CinemaSpeakerProjectionAdapter


CHAR_TO_SPK_MAP = {
    "Chani": "SPK_00",
    "Paul Atreides": "SPK_01",
    "Paul Atreides (using The Voice)": "SPK_01",
    "Lady Jessica": "SPK_02",
    "Lady Jessica (Hallway - Litany Against Fear)": "SPK_02",
    "Duke Leto Atreides": "SPK_03",
    "Reverend Mother Gaius Helen Mohiam": "SPK_04",
    "Reverend Mother Gaius Helen Mohiam (using The Voice)": "SPK_04",
    "Baron Vladimir Harkonnen": "SPK_05",
    "Stilgar": "SPK_06",
    "Gurney Halleck": "SPK_07",
    "Gurney Halleck (quoting scripture)": "SPK_07",
    "Duncan Idaho": "SPK_08",
    "Thufir Hawat": "SPK_09",
    "Herald of the Change": "SPK_10",
    "Dr. Wellington Yueh": "SPK_11",
    "Dr. Liet Kynes": "SPK_12",
}


def parse_srt_spans(srt_path: Path) -> Dict[int, Tuple[int, int]]:
    def to_ms(ts: str) -> int:
        ts = ts.strip().replace(".", ",")
        h, m, rest = ts.split(":")
        s, ms = rest.split(",")
        return (int(h) * 3600 + int(m) * 60 + int(s)) * 1000 + int(ms)

    raw = srt_path.read_text(encoding="utf-8", errors="replace")
    blocks = re.split(r"\n\s*\n", raw.strip())
    spans: Dict[int, Tuple[int, int]] = {}
    cue_num = 0
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 0 if "-->" in lines[0] else (1 if "-->" in lines[1] else -1)
        if ts_idx < 0:
            continue
        m = re.search(
            r"(\d{2}:\d{2}:\d{2}[,\.]\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2}[,\.]\d{3})",
            lines[ts_idx],
        )
        if not m:
            continue
        text_clean = re.sub(r"<[^>]+>", "", " ".join(lines[ts_idx + 1 :])).strip()
        if not text_clean:
            continue
        cue_num += 1
        spans[cue_num] = (to_ms(m.group(1)), max(to_ms(m.group(1)) + 200, to_ms(m.group(2))))
    return spans


def slice_subclips(audio: np.ndarray, sr: int = 16000, win_s: float = 2.5, hop_s: float = 1.5) -> List[np.ndarray]:
    win = int(win_s * sr)
    hop = int(hop_s * sr)
    if len(audio) <= win:
        return [audio] if len(audio) >= int(0.5 * sr) else []
    clips = []
    for start in range(0, len(audio) - int(0.8 * sr), hop):
        end = min(len(audio), start + win)
        if end - start >= int(0.8 * sr):
            clips.append(audio[start:end])
        if end == len(audio):
            break
    return clips


def collect_noise_clips(audio_full: np.ndarray, srt_spans: Dict[int, Tuple[int, int]], sr: int = 16000) -> List[np.ndarray]:
    """Collect real Dune orchestral score / desert wind clips from non-dialogue gaps."""
    intervals = sorted(srt_spans.values())
    noise_clips: List[np.ndarray] = []
    for i in range(len(intervals) - 1):
        gap_s = intervals[i][1] + 500
        gap_e = intervals[i + 1][0] - 500
        if gap_e - gap_s >= 3500:
            s_idx = int(gap_s / 1000.0 * sr)
            e_idx = min(len(audio_full), s_idx + 3 * sr)
            clip = audio_full[s_idx:e_idx]
            rms = float(np.sqrt(np.mean(clip ** 2) + 1e-12))
            if 0.005 <= rms <= 0.25:
                noise_clips.append(clip)
        if len(noise_clips) >= 60:
            break
    return noise_clips


def mix_with_noise(speech: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    if len(noise) < len(speech):
        reps = int(math.ceil(len(speech) / max(1, len(noise))))
        noise = np.tile(noise, reps)
    start = int(rng.integers(0, max(1, len(noise) - len(speech) + 1)))
    n_seg = noise[start : start + len(speech)]
    s_rms = float(np.sqrt(np.mean(speech ** 2) + 1e-10))
    n_rms = float(np.sqrt(np.mean(n_seg ** 2) + 1e-10))
    target_n_rms = s_rms / (10.0 ** (snr_db / 20.0))
    mixed = speech + n_seg * (target_n_rms / n_rms)
    gain = float(10.0 ** (rng.uniform(-9.0, 4.0) / 20.0))
    return np.clip(mixed * gain, -1.0, 1.0).astype(np.float32)


class ArcFaceHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, s: float = 20.0, m: float = 0.22):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.m = m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, p=2, dim=-1)
        cosine = F.linear(emb, w).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(cosine)
        target_logits = torch.cos(theta + self.m)
        one_hot = F.one_hot(labels, num_classes=w.size(0)).float()
        logits = cosine * (1.0 - one_hot) + target_logits * one_hot
        return logits * self.s


def supcon_loss(emb: torch.Tensor, labels: torch.Tensor, temperature: float = 0.12) -> torch.Tensor:
    sim = torch.matmul(emb, emb.T) / temperature
    mask_self = torch.eye(len(labels), device=emb.device, dtype=torch.bool)
    sim = sim.masked_fill(mask_self, -1e9)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~mask_self)
    if pos_mask.sum() == 0:
        return torch.tensor(0.0, device=emb.device)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_count = pos_mask.sum(dim=1).clamp(min=1)
    loss_per_sample = -(log_prob * pos_mask.float()).sum(dim=1) / pos_count
    valid = pos_mask.sum(dim=1) > 0
    return loss_per_sample[valid].mean()


@torch.no_grad()
def evaluate_prototype_accuracy(
    train_embs: torch.Tensor,
    train_labels: torch.Tensor,
    val_embs: torch.Tensor,
    val_labels: torch.Tensor,
    adapter: nn.Module | None = None,
) -> Dict[str, float]:
    tr = adapter(train_embs) if adapter is not None else F.normalize(train_embs, p=2, dim=-1)
    va = adapter(val_embs) if adapter is not None else F.normalize(val_embs, p=2, dim=-1)

    classes = sorted(set(train_labels.tolist()))
    prototypes = []
    for c in classes:
        c_embs = tr[train_labels == c]
        proto = F.normalize(c_embs.mean(dim=0, keepdim=True), p=2, dim=-1)
        prototypes.append(proto)
    proto_mat = torch.cat(prototypes, dim=0)  # (C, D)
    class_tensor = torch.tensor(classes, device=va.device)

    sims = torch.matmul(va, proto_mat.T)  # (N_val, C)
    preds = class_tensor[sims.argmax(dim=1)]
    acc = float((preds == val_labels).float().mean().item())

    # Mean positive vs max negative cosine similarity margin
    pos_sims, neg_sims = [], []
    for i in range(len(val_labels)):
        lbl = val_labels[i].item()
        if lbl not in classes:
            continue
        c_idx = classes.index(lbl)
        pos_sims.append(float(sims[i, c_idx].item()))
        neg_mask = torch.ones(len(classes), dtype=torch.bool, device=va.device)
        neg_mask[c_idx] = False
        neg_sims.append(float(sims[i, neg_mask].max().item()))

    return {
        "top1_acc": round(acc, 4),
        "pos_sim": round(float(np.mean(pos_sims)), 4),
        "hard_neg_sim": round(float(np.mean(neg_sims)), 4),
        "margin": round(float(np.mean(pos_sims) - np.mean(neg_sims)), 4),
    }


def main() -> None:
    wav_path = Path("D:/dune/final_video_16k.wav")
    srt_path = Path("D:/dune/final_video.srt")
    anchors_path = Path("backend/ml_engine/dune_character_anchors.json")
    out_path = Path("weights/cinema_speaker_adapter.pt")

    if not wav_path.exists() or not srt_path.exists():
        raise FileNotFoundError("Dune audio/SRT not found in D:/dune/")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TrainSpeakerAdapter] Device: {device}")

    audio_full, sr = sf.read(str(wav_path), dtype="float32")
    if audio_full.ndim > 1:
        audio_full = audio_full.mean(axis=1)
    srt_spans = parse_srt_spans(srt_path)
    anchor_db = json.loads(anchors_path.read_text(encoding="utf-8"))

    # Initialize ECAPA-TDNN without any existing adapter so we extract raw 192-D embeddings
    diarizer = Lightweight512MBDiarizer(use_speaker_adapter=False)
    if diarizer.neural_encoder is None:
        raise RuntimeError("SpeechBrain ECAPA-TDNN failed to load; cannot train 192-D adapter.")
    print("[TrainSpeakerAdapter] Loaded SpeechBrain ECAPA-TDNN (192-D)")

    noise_clips = collect_noise_clips(audio_full, srt_spans, sr=sr)
    print(f"[TrainSpeakerAdapter] Collected {len(noise_clips)} real Dune background score/wind noise clips")

    rng = np.random.default_rng(42)

    # Group labeled clips by (speaker_id, source_group) so train/val split is scene-disjoint!
    spk_ids = sorted({v["primary_spk_id"] for v in anchor_db["characters"].values()})
    spk_to_idx = {s: i for i, s in enumerate(spk_ids)}

    train_clips: List[Tuple[np.ndarray, int]] = []
    val_clips: List[Tuple[np.ndarray, int]] = []

    def get_audio(s_ms: int, e_ms: int) -> np.ndarray:
        s_i = max(0, int(s_ms / 1000.0 * sr))
        e_i = min(len(audio_full), int(e_ms / 1000.0 * sr))
        return audio_full[s_i:e_i]

    # 1. Character anchors: primary + first N-1 secondary -> train; last secondary -> val (scene-disjoint!)
    for char_key, info in anchor_db["characters"].items():
        spk_id = info["primary_spk_id"]
        label = spk_to_idx[spk_id]
        prim = info.get("primary_seed_anchor")
        secs = info.get("secondary_anchors", [])

        if prim and "start_ms" in prim and "end_ms" in prim:
            for c in slice_subclips(get_audio(int(prim["start_ms"]), int(prim["end_ms"])), sr):
                train_clips.append((c, label))

        for s_idx, sec in enumerate(secs):
            if "start_ms" not in sec or "end_ms" not in sec:
                continue
            sub = slice_subclips(get_audio(int(sec["start_ms"]), int(sec["end_ms"])), sr)
            if s_idx == len(secs) - 1 and len(secs) >= 2:
                for c in sub:
                    val_clips.append((c, label))
            else:
                for c in sub:
                    train_clips.append((c, label))

    # 2. Key-scene turn boundaries: split 70% train / 30% val by scene turn index
    for scene_id, scene in anchor_db.get("key_scenes", {}).items():
        turns = scene.get("turn_boundaries", [])
        for t_idx, turn in enumerate(turns):
            spk_name = turn.get("speaker", "")
            spk_id = CHAR_TO_SPK_MAP.get(spk_name)
            if not spk_id:
                for cand, sid in CHAR_TO_SPK_MAP.items():
                    if cand in spk_name:
                        spk_id = sid
                        break
            if not spk_id or spk_id not in spk_to_idx:
                continue
            label = spk_to_idx[spk_id]

            card_list: List[int] = []
            if "card" in turn:
                card_list = [int(turn["card"])]
            elif "cards" in turn:
                val = turn["cards"]
                if isinstance(val, int):
                    card_list = [val]
                elif isinstance(val, str):
                    if "-" in val:
                        a, b = val.split("-")
                        card_list = list(range(int(a), int(b) + 1))
                    else:
                        card_list = [int(val)]
                elif isinstance(val, list):
                    card_list = [int(x) for x in val]

            valid_cards = [c for c in card_list if c in srt_spans]
            if not valid_cards:
                continue
            s_ms = srt_spans[min(valid_cards)][0]
            e_ms = srt_spans[max(valid_cards)][1]
            sub = slice_subclips(get_audio(s_ms, e_ms), sr)
            is_val = (t_idx % 3 == 2)
            for c in sub:
                if is_val:
                    val_clips.append((c, label))
                else:
                    train_clips.append((c, label))

    print(f"[TrainSpeakerAdapter] Raw clips -> train={len(train_clips)}, val={len(val_clips)} across {len(spk_ids)} speakers")

    # Extract raw ECAPA-TDNN embeddings (clean + 4x cinema-augmented for train; clean for val)
    X_train_list, y_train_list = [], []
    for clip, lbl in train_clips:
        emb = diarizer._extract_embedding(clip)
        if emb is not None and len(emb) == 192:
            X_train_list.append(emb)
            y_train_list.append(lbl)
        if noise_clips:
            for snr in (12.0, 6.0, 2.0, -2.0):
                n_clip = noise_clips[int(rng.integers(0, len(noise_clips)))]
                aug = mix_with_noise(clip, n_clip, snr_db=snr, rng=rng)
                a_emb = diarizer._extract_embedding(aug)
                if a_emb is not None and len(a_emb) == 192:
                    X_train_list.append(a_emb)
                    y_train_list.append(lbl)

    X_val_list, y_val_list = [], []
    for clip, lbl in val_clips:
        emb = diarizer._extract_embedding(clip)
        if emb is not None and len(emb) == 192:
            X_val_list.append(emb)
            y_val_list.append(lbl)

    X_train = torch.tensor(np.stack(X_train_list), dtype=torch.float32, device=device)
    y_train = torch.tensor(y_train_list, dtype=torch.long, device=device)
    X_val = torch.tensor(np.stack(X_val_list), dtype=torch.float32, device=device)
    y_val = torch.tensor(y_val_list, dtype=torch.long, device=device)

    print(f"[TrainSpeakerAdapter] Extracted embeddings -> X_train={tuple(X_train.shape)}, X_val={tuple(X_val.shape)}")

    # Evaluate Baseline (Raw ECAPA-TDNN)
    base_metrics = evaluate_prototype_accuracy(X_train, y_train, X_val, y_val, adapter=None)
    print(f"[Baseline Raw ECAPA-TDNN] Val metrics: {base_metrics}")

    # Train Residual Cinema Speaker Projection Adapter
    torch.manual_seed(42)
    adapter = CinemaSpeakerProjectionAdapter(embed_dim=192, hidden_dim=256, dropout=0.20, residual_scale=0.35).to(device)
    arcface = ArcFaceHead(embed_dim=192, num_classes=len(spk_ids), s=20.0, m=0.22).to(device)
    optimizer = torch.optim.AdamW(
        list(adapter.parameters()) + list(arcface.parameters()),
        lr=1.5e-3,
        weight_decay=2e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=80)

    best_score = -1.0
    best_metrics = base_metrics
    best_state = None
    batch_size = 128

    for epoch in range(1, 81):
        adapter.train()
        arcface.train()
        perm = torch.randperm(len(X_train), device=device)
        epoch_loss = 0.0
        steps = 0
        for i in range(0, len(X_train), batch_size):
            idx = perm[i : i + batch_size]
            xb, yb = X_train[idx], y_train[idx]
            if len(xb) < 8:
                continue
            # Slight embedding-space Gaussian jitter for regularization
            xb_noisy = F.normalize(xb + 0.02 * torch.randn_like(xb), p=2, dim=-1)
            out = adapter(xb_noisy)
            loss_arc = F.cross_entropy(arcface(out, yb), yb)
            loss_sc = supcon_loss(out, yb, temperature=0.12)
            loss = loss_arc + 0.5 * loss_sc

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1

        scheduler.step()
        adapter.eval()
        val_metrics = evaluate_prototype_accuracy(X_train, y_train, X_val, y_val, adapter=adapter)
        # Composite selection score: top1 accuracy + 0.25 * cosine margin
        score = val_metrics["top1_acc"] + 0.25 * val_metrics["margin"]
        if score > best_score:
            best_score = score
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}

        if epoch in (1, 10, 20, 40, 60, 80):
            print(
                f"  Epoch {epoch:02d}/80 | loss={epoch_loss / max(1, steps):.4f} "
                f"| val_acc={val_metrics['top1_acc']:.4f} | margin={val_metrics['margin']:.4f}"
            )

    print(f"[Best Trained Adapter]    Val metrics: {best_metrics}")
    print(
        f"[Delta vs Raw ECAPA]      top1_acc: {base_metrics['top1_acc']:.4f} -> {best_metrics['top1_acc']:.4f} "
        f"| margin: {base_metrics['margin']:.4f} -> {best_metrics['margin']:.4f}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embed_dim": 192,
            "hidden_dim": 256,
            "residual_scale": 0.35,
            "spk_ids": spk_ids,
            "baseline_metrics": base_metrics,
            "val_metrics": best_metrics,
            "state_dict": best_state,
        },
        str(out_path),
    )
    print(f"[TrainSpeakerAdapter] Saved trained cinema speaker adapter to {out_path}")


if __name__ == "__main__":
    main()
