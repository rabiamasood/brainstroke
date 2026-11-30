"""
End-to-end ISLES'24 stroke prediction pipeline.

Steps:
  1. Build fused clinical + CT embedding table
  2. Train outcome predictor(s)

Usage:
    python run_pipeline.py                  # full run (149 subjects, ~20 min)
    python run_pipeline.py --limit 10       # quick test
    python run_pipeline.py --skip-build     # train only (uses existing CSV)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="ISLES'24 clinical + CT stroke prediction")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).parent

    if not args.skip_build:
        cmd = [sys.executable, str(root / "build_dataset.py")]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.no_embeddings:
            cmd += ["--no-embeddings"]
        print("=== Step 1: Building fused dataset ===")
        subprocess.run(cmd, check=True)

    print("\n=== Step 2: Training models ===")
    for target in ["final_infarct_volume_ml", "mrs_3_months"]:
        for modality in ["clinical", "ct", "multimodal"]:
            print(f"\n--- {target} | {modality} ---")
            subprocess.run(
                [sys.executable, str(root / "train_model.py"),
                 "--target", target, "--modality", modality],
                check=True,
            )

    print("\nDone. Results in outputs/models/")


if __name__ == "__main__":
    main()
