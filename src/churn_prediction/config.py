import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    target_column: str
    random_state: int
    project_root: Path = Path(__file__).parent.parent
    data_dir: Path = project_root / "data"
    raw_data_dir: Path = data_dir / "raw"
    processed_data_dir: Path = data_dir / "processed"
    interim_data_dir: Path = data_dir / "interim"
    models_dir: Path = project_root / "models"
    reports_dir: Path = project_root / "reports"
    figures_dir: Path = reports_dir / "figures"
    dataset_path: Path = raw_data_dir / "churn_dataset.csv"


def load_config() -> ProjectConfig:
    load_dotenv()

    config = ProjectConfig(
        target_column=os.getenv("TARGET_COLUMN", "churn"),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
    )
    if not config.dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {config.dataset_path}")

    return config
