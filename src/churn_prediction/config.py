from dataclasses import dataclass
import os

from dotenv import load_dotenv


@dataclass(frozen=True)
class ProjectConfig:
    data_dir: str
    target_column: str
    random_state: int



def load_config() -> ProjectConfig:
    load_dotenv()
    return ProjectConfig(
        data_dir=os.getenv("DATA_DIR", "data/raw"),
        target_column=os.getenv("TARGET_COLUMN", "churn"),
        random_state=int(os.getenv("RANDOM_STATE", "42")),
    )
