"""
Cinema-Domain Speaker Verification Projection Adapter (192-D ECAPA-TDNN -> 192-D Adapted Space).
Residual L2-normalized MLP adapter trained with Additive Angular Margin (ArcFace) + Supervised
Contrastive loss to make speaker embeddings invariant to cinema score, whispers, and wind SFX.
"""

from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class CinemaSpeakerProjectionAdapter(nn.Module):
    def __init__(
        self,
        embed_dim: int = 192,
        hidden_dim: int = 256,
        dropout: float = 0.15,
        residual_scale: float = 0.35,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.residual_scale = residual_scale

        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )
        # Initialize final layer near zero so the adapter starts as an identity map
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = F.normalize(x, p=2, dim=-1)
        delta = self.net(x_norm)
        out = x_norm + self.residual_scale * delta
        return F.normalize(out, p=2, dim=-1)


def load_cinema_speaker_adapter(
    checkpoint_path: str | Path = "weights/cinema_speaker_adapter.pt",
    device: str = "cpu",
) -> Optional[CinemaSpeakerProjectionAdapter]:
    path = Path(checkpoint_path)
    if not path.exists():
        # Try relative to repo root
        alt = Path(__file__).resolve().parents[2] / checkpoint_path
        if alt.exists():
            path = alt
        else:
            return None
    try:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            embed_dim = int(ckpt.get("embed_dim", 192))
            hidden_dim = int(ckpt.get("hidden_dim", 256))
            residual_scale = float(ckpt.get("residual_scale", 0.35))
            model = CinemaSpeakerProjectionAdapter(
                embed_dim=embed_dim,
                hidden_dim=hidden_dim,
                dropout=0.0,
                residual_scale=residual_scale,
            )
            model.load_state_dict(ckpt["state_dict"])
        else:
            model = CinemaSpeakerProjectionAdapter(dropout=0.0)
            model.load_state_dict(ckpt)
        model.to(device).eval()
        return model
    except Exception:
        return None
