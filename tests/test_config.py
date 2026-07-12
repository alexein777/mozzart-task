from churn_prediction.config import load_config


def test_load_config_defaults(monkeypatch):
    monkeypatch.delenv("DATA_DIR", raising=False)
    monkeypatch.delenv("TARGET_COLUMN", raising=False)
    monkeypatch.delenv("RANDOM_STATE", raising=False)

    config = load_config()

    assert config.data_dir == "data/raw"
    assert config.target_column == "churn"
    assert config.random_state == 42
