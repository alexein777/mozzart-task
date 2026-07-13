import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    project_root: Path
    data_dir: Path
    raw_data_dir: Path
    processed_data_dir: Path
    interim_data_dir: Path
    models_dir: Path
    reports_dir: Path
    figures_dir: Path
    dataset_path: Path
    target_column: str
    random_state: int


def find_project_root() -> Path:
    start = Path(__file__).resolve()
    current = start
    while current != current.parent:
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent

    raise FileNotFoundError("Could not find project root (pyproject.toml)")


def load_config() -> ProjectConfig:
    load_dotenv()

    project_root = find_project_root()
    data_dir = project_root / "data"
    raw_data_dir = data_dir / "raw"
    processed_data_dir = data_dir / "processed"
    interim_data_dir = data_dir / "interim"
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    figures_dir = reports_dir / "figures"
    dataset_path = raw_data_dir / "churn_dataset.csv"

    config = ProjectConfig(
        target_column=os.getenv("TARGET_COLUMN", "churn"),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
        project_root=project_root,
        data_dir=data_dir,
        raw_data_dir=raw_data_dir,
        processed_data_dir=processed_data_dir,
        interim_data_dir=interim_data_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        figures_dir=figures_dir,
        dataset_path=dataset_path,
    )
    if not config.dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found at {config.dataset_path}")

    return config
