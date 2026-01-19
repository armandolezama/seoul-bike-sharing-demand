from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    data_path: Path
    encoding: str = "latin-1"


def default_config() -> AppConfig:
    # app.py lives at project root
    project_root = Path(__file__).resolve().parent.parent
    return AppConfig(data_path=project_root / "SeoulBikeData.csv")
