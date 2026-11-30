# -*- coding: utf-8 -*-
"""
ViT-based lesion segmentation (UNETR-inspired) for ISLES CT and MRI, trained
and evaluated SEPARATELY per modality so results are directly comparable to
the nnU-Net baseline (see nnunet_prepare_and_guide.py) on the same 4-cell
table: {CT, MRI} x {ViT, nnU-Net}.

This is UNETR-INSPIRED, not a reimplementation of the original UNETR paper
(Hatamizadeh et al. 2022) -- same core idea (ViT encoder + CNN decoder with
skip connections, since a plain ViT produces a sequence of tokens, not a
dense pixel-wise map, so it needs a decoder to turn those tokens back into
a segmentation mask), but lighter: one skip connection from an early CNN
stem instead of the original's four transformer-depth skip connections.
Say so explicitly in your methods section -- reviewers who know UNETR will
ask, and "inspired by" vs "is" matters for a thesis.

2D, per-slice, matching the slice-based approach used in the rest of this
pipeline (not 3D volumetric) -- keep this consistent when writing up: it
means the model never sees inter-slice context, which is a real limitation
worth naming, not hiding.

Ground truth: derivatives/{sid}/ses-02/{sid}_ses-02_lesion-msk.nii.gz
(confirmed from ISLES'24's official repo structure).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# =====================================================================
# 0. Configuration
# =====================================================================
ISLES_ROOT = Path(r"D:\Rabia_phd\train")
RAW_DIR = ISLES_ROOT / "raw_data"
DERIV_DIR = ISLES_ROOT / "derivatives"

IMG_SIZE = 128
N_SLICES = 5           # slices per subject used for train/eval (lesion-containing slices preferred, see note in dataset class)
EMBED_DIM, NUM_HEADS, NUM_LAYERS, PATCH_SIZE = 128, 4, 4, 8
BATCH_SIZE, EPOCHS, LR, SEED = 4, 40, 1e-4, 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(SEED)
np.random.seed(SEED)

# =====================================================================
# 1. UNETR-lite: ViT encoder + CNN decoder with one skip connection
# =====================================================================
class CNNStem(nn.Module):
    """Shallow feature extractor -- output reused both for patch embedding
    input AND as the decoder's skip connection (this is what recovers
    fine spatial detail a pure ViT bottleneck would otherwise lose)."""
    def __init__(self, out_channels=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)  # (B, out_channels, H, W) -- same spatial size as input


class ViTEncoder(nn.Module):
    def __init__(self, in_channels, embed_dim, num_heads, num_layers, img_size, patch_size):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.grid_size = img_size // patch_size
        num_patches = self.grid_size ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        x = self.patch_embed(x)                          # (B, embed_dim, grid, grid)
        B, C, Hp, Wp = x.shape
        x = x.flatten(2).transpose(1, 2) + self.pos_embed  # (B, N, embed_dim)
        x = self.encoder(x)
        return x.transpose(1, 2).view(B, C, Hp, Wp)        # back to spatial (B, embed_dim, grid, grid)


class UNETRLite(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, num_heads=NUM_HEADS, num_layers=NUM_LAYERS,
                 img_size=IMG_SIZE, patch_size=PATCH_SIZE, stem_channels=32):
        super().__init__()
        self.stem = CNNStem(out_channels=stem_channels)
        self.vit = ViTEncoder(stem_channels, embed_dim, num_heads, num_layers, img_size, patch_size)
        self.patch_size = patch_size

        # Decoder: upsample from (embed_dim, grid, grid) back to (H, W) in
        # log2(patch_size) doubling steps, then fuse with the stem skip.
        n_up = int(np.log2(patch_size))
        decoder_layers = []
        ch = embed_dim
        for _ in range(n_up):
            decoder_layers += [
                nn.ConvTranspose2d(ch, ch // 2, kernel_size=2, stride=2),
                nn.BatchNorm2d(ch // 2), nn.ReLU(inplace=True),
            ]
            ch //= 2
        self.decoder = nn.Sequential(*decoder_layers)
        self.fuse = nn.Sequential(
            nn.Conv2d(ch + stem_channels, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(ch, 1, kernel_size=1)  # 1-channel logit map, same H,W as input

    def forward(self, x):
        """x: (B, 1, H, W) -> (B, 1, H, W) raw logits (apply sigmoid outside for probabilities)."""
        skip = self.stem(x)             # (B, stem_channels, H, W)
        z = self.vit(skip)              # (B, embed_dim, grid, grid)
        z = self.decoder(z)             # (B, ch, H, W) -- matches skip's spatial size if patch_size is a power of 2
        z = torch.cat([z, skip], dim=1)
        z = self.fuse(z)
        return self.head(z)

# =====================================================================
# 2. Dice loss + Dice score (same metric used for eval, standard in the field)
# =====================================================================
def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    probs, targets = probs.flatten(1), targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    union = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def bce_dice_loss(logits, targets):
    """Combined loss -- BCE alone is weak on the small-lesion class imbalance
    typical of stroke segmentation (most pixels are background); Dice alone
    can be unstable early in training. Combining both is standard practice."""
    return F.binary_cross_entropy_with_logits(logits, targets) + dice_loss(logits, targets)


@torch.no_grad()
def dice_score(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6):
    """Per-sample Dice, thresholded (this is the metric for your final
    comparison table, not the loss)."""
    preds = (torch.sigmoid(logits) > threshold).float().flatten(1)
    targets = targets.flatten(1)
    intersection = (preds * targets).sum(dim=1)
    union = preds.sum(dim=1) + targets.sum(dim=1)
    return ((2 * intersection + eps) / (union + eps)).cpu().numpy()

# =====================================================================
# 3. Preprocessing (same windowing convention as the classification pipeline)
# =====================================================================
def window_ct(slice_hu, center=40.0, width=80.0):
    low, high = center - width / 2, center + width / 2
    return (np.clip(slice_hu, low, high) - low) / (high - low)


def normalize_mri(slice_arr):
    mean, std = slice_arr.mean(), slice_arr.std() + 1e-6
    z = (slice_arr - mean) / std
    return (np.clip(z, -3, 3) + 3) / 6

# =====================================================================
# 4. Dataset -- picks LESION-CONTAINING slices preferentially
# =====================================================================
class ISLESSegDataset(Dataset):
    """
    Unlike the classification pipeline (which samples slices around the
    volume midpoint regardless of content), segmentation needs slices that
    actually CONTAIN the lesion, or the model trains almost entirely on
    empty masks and Dice collapses to a trivial "predict nothing" solution.
    For each subject: takes up to N_SLICES slices with the largest lesion
    area, falling back to midpoint slices if the mask is empty/missing.
    """
    def __init__(self, isles_root: Path, subject_ids: list[str], modality: str):
        assert modality in ("ct", "mri")
        self.modality = modality
        self.samples = []  # each: (image_path, mask_path, slice_idx)
        skipped = 0

        for sid in subject_ids:
            if modality == "ct":
                img_path = self._find(RAW_DIR / sid / "ses-01", f"{sid}_ses-01_ncct.nii.gz")
            else:
                img_path = self._find(DERIV_DIR / sid / "ses-02", f"{sid}_ses-02_space-ncct_dwi.nii.gz")
            mask_path = self._find(DERIV_DIR / sid / "ses-02", f"{sid}_ses-02_lesion-msk.nii.gz")
            if mask_path is None:  # fallback glob in case exact session numbering differs
                candidates = list((DERIV_DIR / sid / "ses-02").glob("*lesion*msk*.nii.gz")) if \
                    (DERIV_DIR / sid / "ses-02").exists() else []
                mask_path = candidates[0] if candidates else None

            if img_path is None or mask_path is None:
                skipped += 1
                continue

            mask_vol = nib.load(str(mask_path)).get_fdata()
            depth = mask_vol.shape[2]
            lesion_area_per_slice = mask_vol.sum(axis=(0, 1))
            top_idxs = np.argsort(lesion_area_per_slice)[::-1][:N_SLICES]
            if lesion_area_per_slice[top_idxs].sum() == 0:
                mid = depth // 2
                top_idxs = np.array([max(0, min(depth - 1, mid + off)) for off in range(-(N_SLICES//2), N_SLICES//2 + 1)])[:N_SLICES]

            for slice_idx in top_idxs:
                self.samples.append((img_path, mask_path, int(slice_idx)))

        self._preload()
        print(f"ISLESSegDataset[{modality}]: {len(self.samples)} slices from "
              f"{len(subject_ids) - skipped} subjects, {skipped} subjects skipped (missing files)")

    @staticmethod
    def _find(directory: Path, filename: str):
        p = directory / filename
        return p if p.exists() else None

    def __len__(self):
        return len(self.samples)

    def _preload(self):
        """Load each volume ONCE and cache the processed slices in memory.
        Previously every __getitem__ re-read and decompressed two full .nii.gz
        volumes, which made each epoch ~16 min even on a GPU."""
        self.cache = [None] * len(self.samples)
        by_volume = {}
        for i, (img_path, mask_path, slice_idx) in enumerate(self.samples):
            by_volume.setdefault((img_path, mask_path), []).append((i, slice_idx))
        for (img_path, mask_path), items in by_volume.items():
            img_vol = nib.load(str(img_path)).get_fdata().astype(np.float32)
            mask_vol = nib.load(str(mask_path)).get_fdata().astype(np.float32)
            for i, slice_idx in items:
                img_slice = img_vol[:, :, slice_idx]
                mask_slice = mask_vol[:, :, slice_idx]
                img_slice = window_ct(img_slice) if self.modality == "ct" else normalize_mri(img_slice)
                img_t = torch.from_numpy(img_slice).unsqueeze(0).unsqueeze(0)
                mask_t = torch.from_numpy(mask_slice).unsqueeze(0).unsqueeze(0)
                img_t = F.interpolate(img_t, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
                mask_t = F.interpolate(mask_t, size=(IMG_SIZE, IMG_SIZE), mode="nearest")  # nearest -- never interpolate a binary mask
                self.cache[i] = (img_t.squeeze(0), (mask_t.squeeze(0) > 0.5).float())

    def __getitem__(self, idx):
        return self.cache[idx]

# =====================================================================
# 5. Training loop, run once per modality
# =====================================================================
def train_modality(modality: str):
    subject_ids = sorted([d.name for d in RAW_DIR.iterdir() if d.is_dir() and d.name.startswith("sub-")])
    train_ids, val_ids = train_test_split(subject_ids, test_size=0.2, random_state=SEED)

    train_ds = ISLESSegDataset(ISLES_ROOT, train_ids, modality)
    val_ds = ISLESSegDataset(ISLES_ROOT, val_ids, modality)
    if len(train_ds) == 0:
        raise RuntimeError(f"No usable {modality} training slices -- check paths/filenames.")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = UNETRLite().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_dice = -1.0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = bce_dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)

        model.eval()
        dice_scores = []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                logits = model(imgs)
                dice_scores.extend(dice_score(logits, masks).tolist())

        mean_dice = float(np.mean(dice_scores)) if dice_scores else float("nan")
        print(f"[{modality}] epoch {epoch+1}/{EPOCHS} | loss={total_loss/len(train_ds):.4f} | val_Dice={mean_dice:.4f}")
        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(model.state_dict(), f"vit_unetr_{modality}_best.pt")

    print(f"[{modality}] best val Dice = {best_dice:.4f} -- saved to vit_unetr_{modality}_best.pt")
    return best_dice


if __name__ == "__main__":
    results = {}
    for modality in ("ct", "mri"):
        results[modality] = train_modality(modality)
    print("\n===== ViT (UNETR-lite) segmentation summary =====")
    for m, d in results.items():
        print(f"  {m.upper()}: best val Dice = {d:.4f}")
    pd.DataFrame([{"modality": m, "model": "ViT_UNETR_lite", "val_Dice": d} for m, d in results.items()]) \
        .to_csv("vit_segmentation_results.csv", index=False)
    print("Saved: vit_segmentation_results.csv")
