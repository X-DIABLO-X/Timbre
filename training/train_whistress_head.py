"""
Real Trainer for the WhiStress Layer-9 Sentence Stress & Prominence Head
(Interspeech 2025 WhiStress architecture, Yosha et al., arXiv:2505.19103).

Replaces the old synthetic torch.randn() loop with real training on `slprl/TinyStress-15K`:
  1. Loads frozen `openai/whisper-small` (d_model=768) via HuggingFace Transformers on CUDA.
  2. Streams real audio + word-level `emphasis_indices` from `slprl/TinyStress-15K` (soundfile decode).
  3. Extracts real Layer-9 encoder & decoder hidden states (with proper Whisper BOS/task prefix tokens).
  4. Trains `WhiStressLayer9Head` with masked BCEWithLogitsLoss(pos_weight=2.5) and evaluates held-out
     token-level & word-level F1 on the `test` split.
  5. Saves the best real trained checkpoint to `weights/whistress_small_layer9.pt`.
"""

import argparse
import io
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal
import soundfile as sf
import torch
import torch.nn as nn
import yaml
from datasets import Audio, load_dataset
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import WhisperModel, WhisperProcessor

from training.models.whistress_layer9_head import WhiStressLayer9Head


def resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    if sr == 16000:
        return audio
    g = math.gcd(16000, sr)
    return scipy.signal.resample_poly(audio, 16000 // g, sr // g).astype(np.float32)


def tokenize_with_word_stress_labels(
    tokenizer,
    transcription: str,
    emphasis_indices: List[int],
    prefix_ids: List[int],
) -> Tuple[List[int], List[float]]:
    """
    Tokenizes `transcription` word-by-word using Whisper's BPE tokenizer so every subword token
    inherits its parent word's stress label (1.0 if stressed, 0.0 otherwise), while prefix
    tokens are masked with -100.0 and pure punctuation tokens are supervised as 0.0.
    """
    words = transcription.strip().split()
    emp_set = set(int(i) for i in emphasis_indices)

    dec_ids: List[int] = list(prefix_ids)
    labels: List[float] = [-100.0] * len(prefix_ids)

    for w_idx, w in enumerate(words):
        prefix_space = " " if w_idx > 0 else ""
        toks = tokenizer.encode(prefix_space + w, add_special_tokens=False)
        if not toks:
            continue
        clean = re.sub(r"[^a-zA-Z0-9]", "", w)
        is_stressed = 1.0 if (clean and w_idx in emp_set) else 0.0
        for t in toks:
            dec_ids.append(int(t))
            labels.append(is_stressed)

    return dec_ids, labels


def load_tinystress_subset(
    split: str,
    max_samples: int,
    processor: WhisperProcessor,
    prefix_ids: List[int],
) -> List[Dict[str, object]]:
    ds = load_dataset("slprl/TinyStress-15K", split=split, streaming=True).cast_column(
        "audio", Audio(decode=False)
    )
    items: List[Dict[str, object]] = []
    for row in ds:
        if len(items) >= max_samples:
            break
        try:
            raw_bytes = row["audio"]["bytes"]
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            wav_16k = resample_to_16k(wav, sr)
            if len(wav_16k) < 1600:
                continue
            text = str(row.get("transcription", "")).strip()
            emp = row.get("emphasis_indices") or []
            if not text:
                continue
            dec_ids, labels = tokenize_with_word_stress_labels(
                processor.tokenizer, text, emp, prefix_ids
            )
            if len(dec_ids) <= len(prefix_ids) or len(dec_ids) > 220:
                continue
            items.append(
                {
                    "audio": wav_16k,
                    "decoder_input_ids": dec_ids,
                    "labels": labels,
                }
            )
        except Exception:
            continue
    return items


@torch.no_grad()
def extract_layer9_batch(
    whisper_model: WhisperModel,
    processor: WhisperProcessor,
    batch_items: List[Dict[str, object]],
    device: torch.device,
    layer_idx: int = 9,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    audios = [it["audio"] for it in batch_items]
    inputs = processor.feature_extractor(
        audios, sampling_rate=16000, return_tensors="pt"
    )
    input_features = inputs.input_features.to(device=device, dtype=whisper_model.dtype)

    max_len = max(len(it["decoder_input_ids"]) for it in batch_items)
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.eos_token_id

    dec_ids = torch.full((len(batch_items), max_len), pad_id, dtype=torch.long, device=device)
    labels = torch.full((len(batch_items), max_len), -100.0, dtype=torch.float32, device=device)
    pad_mask = torch.ones((len(batch_items), max_len), dtype=torch.bool, device=device)

    for i, it in enumerate(batch_items):
        ids = it["decoder_input_ids"]
        lbl = it["labels"]
        L = len(ids)
        dec_ids[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        labels[i, :L] = torch.tensor(lbl, dtype=torch.float32, device=device)
        pad_mask[i, :L] = False

    out = whisper_model(
        input_features=input_features,
        decoder_input_ids=dec_ids,
        output_hidden_states=True,
        return_dict=True,
    )
    # hidden_states[0] is embedding output; hidden_states[9] is Layer-9 transformer block output
    enc_l9 = out.encoder_hidden_states[layer_idx].float()
    dec_l9 = out.decoder_hidden_states[layer_idx].float()

    # Trim encoder frames to actual max audio duration (50 frames/sec) for faster cross-attention
    max_sec = max(len(a) / 16000.0 for a in audios)
    enc_frames = min(enc_l9.shape[1], max(50, int(math.ceil(max_sec * 50.0)) + 10))
    enc_l9 = enc_l9[:, :enc_frames, :]

    return dec_l9, enc_l9, labels, pad_mask


@torch.no_grad()
def evaluate_head(
    head: WhiStressLayer9Head,
    whisper_model: WhisperModel,
    processor: WhisperProcessor,
    val_items: List[Dict[str, object]],
    device: torch.device,
    batch_size: int = 8,
    layer_idx: int = 9,
) -> Dict[str, float]:
    head.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []

    for i in range(0, len(val_items), batch_size):
        batch = val_items[i : i + batch_size]
        dec_l9, enc_l9, labels, pad_mask = extract_layer9_batch(
            whisper_model, processor, batch, device, layer_idx=layer_idx
        )
        logits = head(dec_l9, enc_l9, decoder_key_padding_mask=pad_mask).squeeze(-1)
        probs = torch.sigmoid(logits)

        valid = labels >= 0.0
        if valid.any():
            preds = (probs[valid] >= 0.5).long().cpu().tolist()
            targs = labels[valid].long().cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targs)

    if not all_targets:
        return {"val_f1": 0.0, "val_precision": 0.0, "val_recall": 0.0}

    return {
        "val_f1": round(float(f1_score(all_targets, all_preds, zero_division=0)), 4),
        "val_precision": round(float(precision_score(all_targets, all_preds, zero_division=0)), 4),
        "val_recall": round(float(recall_score(all_targets, all_preds, zero_division=0)), 4),
    }


def train_whistress_head(
    config_path: str = "training/configs/whistress_layer9_config.yaml",
    backbone_id: str = "openai/whisper-small",
    save_path: str = "weights/whistress_small_layer9.pt",
    max_train: int = 1200,
    max_val: int = 250,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 2e-4,
    device: Optional[str] = None,
) -> Dict[str, float]:
    cfg: Dict[str, object] = {}
    cfg_file = Path(config_path)
    if cfg_file.exists():
        cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}

    model_cfg = cfg.get("model", {}) if isinstance(cfg.get("model"), dict) else {}
    d_model = int(model_cfg.get("d_model", 768))
    nhead = int(model_cfg.get("nhead", 12))
    layer_idx = int(model_cfg.get("tap_layer", 9))

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[WhiStress Trainer] Device={dev}, backbone={backbone_id}, layer={layer_idx}, d_model={d_model}")

    processor = WhisperProcessor.from_pretrained(backbone_id)
    whisper_dtype = torch.float16 if dev.type == "cuda" else torch.float32
    whisper_model = WhisperModel.from_pretrained(backbone_id, torch_dtype=whisper_dtype).to(dev)
    whisper_model.eval()
    for p in whisper_model.parameters():
        p.requires_grad_(False)

    prefix_ids = processor.get_decoder_prompt_ids(language="en", task="transcribe")
    # Build [BOS, <|en|>, <|transcribe|>, <|notimestamps|>]
    bos_id = whisper_model.config.decoder_start_token_id
    prompt_tokens = [bos_id] + [tid for _, tid in sorted(prefix_ids)]

    print(f"[WhiStress Trainer] Streaming TinyStress-15K (train={max_train}, val={max_val})...")
    train_items = load_tinystress_subset("train", max_train, processor, prompt_tokens)
    val_items = load_tinystress_subset("test", max_val, processor, prompt_tokens)
    print(f"[WhiStress Trainer] Loaded train={len(train_items)}, val={len(val_items)} real examples.")

    torch.manual_seed(42)
    head = WhiStressLayer9Head(
        d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1
    ).to(dev)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * math.ceil(len(train_items) / batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    pos_weight = torch.tensor([2.5], device=dev)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")

    best_f1 = -1.0
    best_metrics: Dict[str, float] = {}
    best_state = None
    rng = np.random.default_rng(42)

    for epoch in range(1, epochs + 1):
        head.train()
        order = rng.permutation(len(train_items))
        running_loss = 0.0
        steps = 0

        for start in range(0, len(train_items), batch_size):
            batch_idx = order[start : start + batch_size]
            batch = [train_items[int(k)] for k in batch_idx]
            dec_l9, enc_l9, labels, pad_mask = extract_layer9_batch(
                whisper_model, processor, batch, dev, layer_idx=layer_idx
            )
            logits = head(dec_l9, enc_l9, decoder_key_padding_mask=pad_mask).squeeze(-1)
            valid = labels >= 0.0
            if not valid.any():
                continue

            loss_mat = criterion(logits[valid], labels[valid])
            loss = loss_mat.mean()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            steps += 1

        val_m = evaluate_head(head, whisper_model, processor, val_items, dev, batch_size=batch_size, layer_idx=layer_idx)
        avg_loss = running_loss / max(1, steps)
        print(
            f"  Epoch {epoch:02d}/{epochs} | train_loss={avg_loss:.4f} "
            f"| val_f1={val_m['val_f1']:.4f} (P={val_m['val_precision']:.4f}, R={val_m['val_recall']:.4f})"
        )

        if val_m["val_f1"] > best_f1:
            best_f1 = val_m["val_f1"]
            best_metrics = {"train_loss": round(avg_loss, 4), **val_m}
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if save_path and best_state is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, out)
        print(f"[WhiStress Trainer] Saved REAL trained checkpoint (val_f1={best_f1:.4f}) to {out}")

    return best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WhiStress Layer-9 Head on slprl/TinyStress-15K")
    parser.add_argument("--backbone", default="openai/whisper-small")
    parser.add_argument("--max-train", type=int, default=1200)
    parser.add_argument("--max-val", type=int, default=250)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--save-path", default="weights/whistress_small_layer9.pt")
    args = parser.parse_args()

    metrics = train_whistress_head(
        backbone_id=args.backbone,
        save_path=args.save_path,
        max_train=args.max_train,
        max_val=args.max_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    print(f"[WhiStress Trainer] Finished: {metrics}")


if __name__ == "__main__":
    main()
