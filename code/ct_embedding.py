"""Extract CT embeddings from NCCT volumes using pretrained ResNet50."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

from config import EMBED_DIM, HU_WINDOW, IMG_SIZE, N_SLICES, OUTPUT_DIR, RANDOM_SEED


def _window_and_normalize(volume: np.ndarray, hu_min: float, hu_max: float) -> np.ndarray:
    """Apply HU window and scale to [0, 1]."""
    vol = np.clip(volume, hu_min, hu_max)
    return (vol - hu_min) / (hu_max - hu_min + 1e-8)


def _load_ncct_slices(ncct_path: Path, n_slices: int = N_SLICES) -> np.ndarray:
    """
    Load NCCT and sample n axial slices around the brain center.
    Returns array of shape (n_slices, H, W).
    """
    img = nib.load(str(ncct_path))
    vol = img.get_fdata(dtype=np.float32)

    # Axial = last dimension for typical NIfTI orientation
    z = vol.shape[2]
    center = z // 2
    half = n_slices // 2
    indices = np.clip(np.arange(center - half, center - half + n_slices), 0, z - 1)

    slices = []
    for idx in indices:
        sl = vol[:, :, idx]
        # Transpose so rows/cols match typical image orientation
        sl = np.rot90(sl)
        sl = _window_and_normalize(sl, *HU_WINDOW)
        slices.append(sl)

    return np.stack(slices, axis=0)


def _resize_slices(slices: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize each slice to (size, size) using simple zoom."""
    from scipy.ndimage import zoom

    h, w = slices.shape[1], slices.shape[2]
    zh, zw = size / h, size / w
    out = np.zeros((slices.shape[0], size, size), dtype=np.float32)
    for i, sl in enumerate(slices):
        out[i] = zoom(sl, (zh, zw), order=1)
    return out


class CTEmbedder:
    """ResNet50-based NCCT feature extractor with projection to embed_dim."""

    def __init__(
        self,
        embed_dim: int = EMBED_DIM,
        device: Optional[str] = None,
    ):
        self.embed_dim = embed_dim
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        # NCCT is single channel — replicate to 3 channels
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])  # remove FC
        self.backbone.eval().to(self.device)

        # Fixed, untrained projection. It is now SEEDED and its weights are SAVED, so the embedding can be
        # rebuilt exactly. (The paper's embedding was made before this fix, without a seed; it is released as
        # a file instead. Do not overwrite that fused_clinical_ct.csv with a new run.)
        w_path = OUTPUT_DIR / f"ct_projector_seed{RANDOM_SEED}.pt"
        torch.manual_seed(RANDOM_SEED)
        self.projector = nn.Linear(2048, embed_dim)
        if w_path.exists():
            self.projector.load_state_dict(torch.load(w_path, map_location="cpu"))
        else:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(self.projector.state_dict(), w_path)
        self.projector.to(self.device).eval()

        self.transform = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    @torch.no_grad()
    def extract(self, ncct_path: Path) -> np.ndarray:
        """Return embedding vector of shape (embed_dim,)."""
        slices = _load_ncct_slices(ncct_path)
        slices = _resize_slices(slices)

        embeddings = []
        for sl in slices:
            # (1, H, W) -> (3, H, W)
            tensor = torch.from_numpy(sl).unsqueeze(0).repeat(3, 1, 1)
            tensor = self.transform(tensor).unsqueeze(0).to(self.device)
            feat = self.backbone(tensor).flatten(1)  # (1, 2048)
            emb = self.projector(feat).squeeze(0)
            embeddings.append(emb.cpu().numpy())

        # Average pool across slices
        return np.mean(embeddings, axis=0).astype(np.float32)


# Lazy singleton so model loads once
_embedder: Optional[CTEmbedder] = None


def extract_ct_embedding(ncct_path: Path, embed_dim: int = EMBED_DIM) -> np.ndarray:
    """Public API: extract CT embedding for one NCCT file."""
    global _embedder
    if _embedder is None or _embedder.embed_dim != embed_dim:
        _embedder = CTEmbedder(embed_dim=embed_dim)
    return _embedder.extract(ncct_path)
