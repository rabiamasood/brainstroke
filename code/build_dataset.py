"""
Build fused clinical + CT embedding table for ISLES'24 stroke prediction.

Usage:
    python build_dataset.py                  # all subjects
    python build_dataset.py --limit 10       # quick test run
    python build_dataset.py --no-embeddings # clinical only (fast)
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from config import EMBED_DIM, FUSED_CSV, ISLES_ROOT, OUTPUT_DIR
from data_loader import (
    clinical_to_features,
    compute_infarct_volume_ml,
    find_lesion_mask,
    find_ncct,
    list_subjects,
    load_clinical,
)


def build_fused_table(
    root: Path = ISLES_ROOT,
    use_embeddings: bool = True,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    """Iterate subjects and fuse clinical features with CT embeddings."""
    subjects = list_subjects(root)
    if limit:
        subjects = subjects[:limit]

    print(f"Processing {len(subjects)} subjects from {root}")

    rows = []
    for subject_id in tqdm(subjects, desc="Building fused table"):
        clin = load_clinical(subject_id, root)

        # Ground-truth final infarct volume from follow-up lesion mask
        mask_path = find_lesion_mask(subject_id, root)
        if mask_path is not None:
            clin["final_infarct_volume_ml"] = compute_infarct_volume_ml(mask_path)
        else:
            clin["final_infarct_volume_ml"] = np.nan

        features = clinical_to_features(clin)

        # CT embedding
        ncct_path = find_ncct(subject_id, root)
        if use_embeddings and ncct_path is not None:
            from ct_embedding import extract_ct_embedding
            embedding = extract_ct_embedding(ncct_path)
        elif ncct_path is None:
            print(f"  Warning: no NCCT for {subject_id}")
            embedding = np.zeros(EMBED_DIM, dtype=np.float32)
        else:
            embedding = np.zeros(EMBED_DIM, dtype=np.float32)

        for i, val in enumerate(embedding):
            features[f"ct_emb_{i}"] = val

        features["has_ncct"] = int(ncct_path is not None)
        features["has_lesion_mask"] = int(mask_path is not None)
        rows.append(features)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Build ISLES'24 fused dataset")
    parser.add_argument("--root", type=Path, default=ISLES_ROOT)
    parser.add_argument("--output", type=Path, default=FUSED_CSV)
    parser.add_argument("--limit", type=int, default=None, help="Process only N subjects")
    parser.add_argument("--no-embeddings", action="store_true", help="Skip CT embedding (fast)")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output CSV")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"{args.output} already exists. It holds the embedding used in the paper and cannot be "
                         f"rebuilt exactly. Use --output new_name.csv, or --overwrite if you are sure.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = build_fused_table(
        root=args.root,
        use_embeddings=not args.no_embeddings,
        limit=args.limit,
    )

    df.to_csv(args.output, index=False)
    print(f"\nFused table shape: {df.shape}")
    print(f"\nSaved -> {args.output}")

    # Quick summary
    print(f"\nSubjects with NCCT:      {df['has_ncct'].sum()}/{len(df)}")
    print(f"Subjects with lesion mask: {df['has_lesion_mask'].sum()}/{len(df)}")
    if "final_infarct_volume_ml" in df.columns:
        valid = df["final_infarct_volume_ml"].dropna()
        if len(valid):
            print(f"Infarct volume (mL): mean={valid.mean():.1f}, median={valid.median():.1f}")


if __name__ == "__main__":
    main()
