from __future__ import annotations

from pathlib import Path
from typing import Optional, Any

import joblib


def default_model_path() -> Path:
    project_root = Path(__file__).resolve().parent.parent
    return project_root / "models" / "bike_demand_pipeline.joblib"


def load_pipeline(path: Optional[Path] = None) -> Any | None:
    """Load a scikit-learn pipeline saved with joblib.

    Returns None if the model file does not exist.
    """
    path = path or default_model_path()
    if not path.exists():
        return None
    return joblib.load(path)
