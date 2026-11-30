"""Configuration for ISLES'24 clinical  CT stroke prediction pipeline."""
from pathlib import Path

# Dataset root (BIDS layout: raw_data/, derivatives/, phenotype/)
ISLES_ROOT = Path(r"D:\Rabia_phd\train")

# Output paths
OUTPUT_DIR = Path(__file__).parent / "outputs"
FUSED_CSV = OUTPUT_DIR / "fused_clinical_ct.csv"
MODEL_DIR = OUTPUT_DIR / "models"

# CT embedding
EMBED_DIM = 128
IMG_SIZE = 224
N_SLICES = 5          # axial slices sampled around brain center
HU_WINDOW = (-100, 90) # brain window for NCCT

# Training
TEST_SIZE = 0.2
RANDOM_SEED = 42
TARGET = "final_infarct_volume_ml"  # or "mrs_3_months"
