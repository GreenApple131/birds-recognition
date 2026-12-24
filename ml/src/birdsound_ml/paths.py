"""Well-known locations of the offline pipeline, independent of the current directory.

The ``ml`` package is always installed editable from the workspace, so paths are
resolved from this file: ml/src/birdsound_ml/paths.py -> ml/.
"""

from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ML_ROOT / "configs"
REPORTS_DIR = ML_ROOT / "reports"  # generated reports and figures (committed)
DATA_DIR = ML_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # untouched source responses (gitignored)
INTERIM_DIR = DATA_DIR / "interim"  # derived, reproducible from raw (gitignored)
MANIFESTS_DIR = DATA_DIR / "manifests"  # dataset versions (committed)
CACHE_DIR = DATA_DIR / "cache"  # computed features (gitignored)
RUNS_DIR = ML_ROOT / "runs"  # one directory per training run (gitignored, copied to MLflow)
MODELS_DIR = ML_ROOT / "models"  # exported model packages (not in git)
