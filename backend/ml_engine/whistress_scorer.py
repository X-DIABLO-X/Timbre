"""
Offline/VOD Neural Word Prominence Scorer using the trained WhiStress Layer-9 Head
attached to frozen `openai/whisper-small` Layer-9 hidden states.
"""

import math
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from transformers import WhisperModel, WhisperProcessor

from training.models.whistress_layer9_head import WhiStressLayer9Head


class WhiStressProminenceScorer:
    """Scores per-word linguistic + prosodic prominence [0, 1] using trained WhiStress Layer-9."""

    def __init__(
        self,
        checkpoint_path: str | Path = "weights/whistress_small_layer9.pt",
        backbone_id: str = "openai/whisper-small",
        device: Optional[str] = None,
        layer_idx: int = 9,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.layer_idx = layer_idx
        self.ready = False

        ckpt = Path(checkpoint_path)
        if not ckpt.exists():
            alt = Path(__file__).resolve().parents[2] / checkpoint_path
            if alt.exists():
                ckpt = alt
            else:
                return

        try:
            self.processor = WhisperProcessor.from_pretrained(backbone_id)
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            self.whisper = WhisperModel.from_pretrained(backbone_id, torch_dtype=dtype).to(self.device)
            self.whisper.eval()

            self.head = WhiStressLayer9Head(d_model=768, nhead=12, dim_feedforward=3072, dropout=0.0).to(self.device)
            state = torch.load(str(ckpt), map_location=self.device, weights_only=False)
            self.head.load_state_dict(state)
            self.head.eval()

            bos_id = self.whisper.config.decoder_start_token_id
            prefix_ids = self.processor.get_decoder_prompt_ids(language="en", task="transcribe")
            self.prompt_tokens = [bos_id] + [tid for _, tid in sorted(prefix_ids)]
            self.ready = True
        except Exception as exc:
            print(f"[WhiStressScorer] Unavailable ({exc}); falling back to acoustic prominence.")
            self.ready = False

    @torch.no_grad()
    def score_words(self, audio_16k: np.ndarray, words: List[str]) -> Optional[List[float]]:
        if not self.ready or not words or len(audio_16k) < 800:
            return None

        dec_ids: List[int] = list(self.prompt_tokens)
        word_token_spans: List[tuple[int, int]] = []
        for w_idx, w in enumerate(words):
            prefix = " " if w_idx > 0 else ""
            toks = self.processor.tokenizer.encode(prefix + w, add_special_tokens=False)
            start_i = len(dec_ids)
            dec_ids.extend(int(t) for t in toks)
            word_token_spans.append((start_i, len(dec_ids)))

        if len(dec_ids) <= len(self.prompt_tokens) or len(dec_ids) > 400:
            return None

        feats = self.processor.feature_extractor(
            audio_16k.astype(np.float32), sampling_rate=16000, return_tensors="pt"
        ).input_features.to(device=self.device, dtype=self.whisper.dtype)
        dec_tensor = torch.tensor([dec_ids], dtype=torch.long, device=self.device)

        out = self.whisper(
            input_features=feats,
            decoder_input_ids=dec_tensor,
            output_hidden_states=True,
            return_dict=True,
        )
        enc_l9 = out.encoder_hidden_states[self.layer_idx].float()
        dec_l9 = out.decoder_hidden_states[self.layer_idx].float()

        max_sec = len(audio_16k) / 16000.0
        enc_frames = min(enc_l9.shape[1], max(50, int(math.ceil(max_sec * 50.0)) + 10))
        enc_l9 = enc_l9[:, :enc_frames, :]

        logits = self.head(dec_l9, enc_l9).squeeze(0).squeeze(-1)
        probs = torch.sigmoid(logits).detach().cpu().numpy()

        word_scores: List[float] = []
        for s_i, e_i in word_token_spans:
            if e_i > s_i:
                word_scores.append(float(np.max(probs[s_i:e_i])))
            else:
                word_scores.append(0.0)
        return word_scores
