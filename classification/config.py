import os
from pathlib import Path

# Repo root (works no matter where the app is launched from)
BASE_DIR = Path(__file__).resolve().parent.parent

# Data paths: local_config.py (your machine) -> env vars -> <repo>/data/...
# Training needs the data. The deployed web app does NOT: it runs on the
# committed models/ files and degrades gracefully when images are missing.
try:
    from classification.local_config import CSV_DIR, IMAGES_ROOT
except ImportError:
    CSV_DIR = Path(os.environ.get("ARCHA_CSV_DIR", BASE_DIR / "data" / "new_dataset"))
    IMAGES_ROOT = Path(
        os.environ.get("ARCHA_IMAGES_ROOT", BASE_DIR / "data" / "images")
    )

LABEL_COL = "label"
PATH_COL = "image_path"

MIN_IMAGES = 10
BATCH_SIZE = 32
EPOCHS = 20
LR = 1e-3
UNFREEZE_LAYER4 = True
LR_LAYER4 = 5e-5
FREEZE_BACKBONE = True
SEED = 42
MODELS_DIR = BASE_DIR / "models"

LABEL_SMOOTHING = 0.1
WEIGHT_DECAY = 5e-4
PATIENCE = 5
NUM_WORKERS = 0 if os.name == "nt" else 2
