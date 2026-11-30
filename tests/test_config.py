from pathlib import Path

import pytest

from imdb_lstm.config import Config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_defaults_are_valid():
    cfg = Config()
    assert cfg.truncation == "head_tail" and cfg.seeds == [42, 7, 2024]


@pytest.mark.parametrize("name", ["default.yaml", "smoke.yaml", "cpu.yaml"])
def test_shipped_configs_load(name):
    cfg = Config.load(CONFIGS / name)
    assert cfg.architectures == ["lstm", "bilstm", "bilstm_attention"]


def test_overrides_win_over_the_file():
    cfg = Config.load(CONFIGS / "smoke.yaml", max_epochs=3, seeds=None)
    assert cfg.max_epochs == 3 and cfg.seeds == [42]  # None keeps the file's value


@pytest.mark.parametrize(
    "bad",
    [{"architectures": ["gru"]}, {"embeddings": []}, {"truncation": "middle"},
     {"ablation_truncation": "tail"}, {"ablation_embedding": "bert"},
     {"val_frac": 0.9}, {"max_len": 1}],
)
def test_invalid_values_are_rejected(bad):
    with pytest.raises(ValueError):
        Config(**bad)


def test_unknown_keys_are_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("max_epoch: 3\n", encoding="utf-8")  # typo for max_epochs
    with pytest.raises(ValueError, match="max_epoch"):
        Config.load(path)


def test_used_truncations_and_embeddings_include_the_ablation():
    cfg = Config(embeddings=["scratch", "imdb_w2v"], ablation_embedding="glove")
    assert cfg.truncations_used == ["head_tail", "head"]
    assert cfg.embeddings_used == ["scratch", "imdb_w2v", "glove"]
    off = Config(ablation_truncation=None)
    assert off.truncations_used == ["head_tail"] and "glove" in off.embeddings_used
