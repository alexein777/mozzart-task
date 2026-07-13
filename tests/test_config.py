from pathlib import Path

from churn_prediction.config import load_config


def test_load_config_defaults(monkeypatch):
    monkeypatch.delenv("TARGET_COLUMN", raising=False)
    monkeypatch.delenv("RANDOM_STATE", raising=False)

    config = load_config()

    assert config.target_column == "churn"
    assert config.random_state == 42


def test_load_config_paths_are_derived_from_root():
    config = load_config()

    assert isinstance(config.project_root, Path)
    assert config.data_dir == config.project_root / "data"
    assert config.raw_data_dir == config.data_dir / "raw"
    assert config.processed_data_dir == config.data_dir / "processed"
    assert config.figures_dir == config.reports_dir / "figures"
    assert config.dataset_path == config.raw_data_dir / "churn_dataset.csv"


def test_load_config_respects_env_overrides(monkeypatch):
    monkeypatch.setenv("TARGET_COLUMN", "label")
    monkeypatch.setenv("RANDOM_STATE", "7")

    config = load_config()

    assert config.target_column == "label"
    assert config.random_state == 7
