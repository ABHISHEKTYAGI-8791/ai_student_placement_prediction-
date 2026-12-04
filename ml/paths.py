"""Central place for all file-system paths used by the ML code and the web app."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
UPLOAD_DIR = BASE_DIR / "uploads"
INSTANCE_DIR = BASE_DIR / "instance"

DEFAULT_DATASET = DATA_DIR / "placement_data.csv"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessing.pkl"   # fitted imputer + StandardScaler
MODEL_PATH = MODEL_DIR / "trained_model.pkl"          # the ACTIVE classifier used for predictions
ALL_MODELS_PATH = MODEL_DIR / "all_models.pkl"        # every trained classifier (so admin can switch)
METRICS_PATH = MODEL_DIR / "metrics.json"             # evaluation results + preprocessing info
