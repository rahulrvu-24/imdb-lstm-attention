"""Experiment settings: one dataclass, loaded from a YAML file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from imdb_lstm import ARCHITECTURES, EMBEDDINGS, TRUNCATIONS


@dataclass
class Config:
    # data
    data_root: str = "data/aclImdb"
    robustness_dir: str = "data/robustness"
    glove_path: str | None = None          # glove.6B.300d.txt; required for "glove"
    val_frac: float = 0.10                  # held out from train, split by movie
    split_seed: int = 42
    max_train: int | None = None            # cap reviews per split (smoke tests only)
    # text encoding
    vocab_size: int = 30_000                # incl. <pad>=0 and <unk>=1
    max_len: int = 400
    truncation: str = "head_tail"           # main grid
    # model (CIE-3 values unless noted)
    embed_dim: int = 300                    # CIE-3 used 128; 300 matches GloVe
    hidden: int = 128
    attn_units: int = 64
    dropout: float = 0.4
    spatial_dropout: float = 0.2            # new: drops whole embedding channels
    rating_weight: float = 0.5              # weight of the 1-10 rating loss
    # training
    lr: float = 1e-3
    clipnorm: float = 1.0
    batch: int = 64
    max_epochs: int = 8
    patience: int = 2
    seeds: list[int] = field(default_factory=lambda: [42, 7, 2024])
    # the experiment grid
    architectures: list[str] = field(default_factory=lambda: list(ARCHITECTURES))
    embeddings: list[str] = field(default_factory=lambda: list(EMBEDDINGS))
    # truncation ablation: every architecture again with this truncation and embedding
    ablation_truncation: str | None = "head"
    ablation_embedding: str = "glove"
    # word2vec trained on IMDB train + unlabelled reviews
    w2v_epochs: int = 5
    w2v_min_count: int = 3
    out_dir: str = "outputs"

    def __post_init__(self) -> None:
        _check_subset("architectures", self.architectures, ARCHITECTURES)
        _check_subset("embeddings", self.embeddings, EMBEDDINGS)
        for name in ("truncation", "ablation_truncation"):
            value = getattr(self, name)
            if value is not None and value not in TRUNCATIONS:
                raise ValueError(f"{name} must be one of {TRUNCATIONS}, got {value!r}")
        if self.ablation_embedding not in EMBEDDINGS:
            raise ValueError(f"ablation_embedding must be one of {EMBEDDINGS}")
        if not 0 < self.val_frac < 0.5:
            raise ValueError(f"val_frac must be between 0 and 0.5, got {self.val_frac}")
        if self.vocab_size < 3 or self.max_len < 2:
            raise ValueError("vocab_size must be >= 3 and max_len >= 2")

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> Config:
        """Defaults, then the YAML file (if any), then keyword overrides."""
        values: dict[str, Any] = {}
        if path is not None:
            values.update(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
        values.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def truncations_used(self) -> list[str]:
        extra = [self.ablation_truncation] if self.ablation_truncation else []
        return list(dict.fromkeys([self.truncation, *extra]))

    @property
    def embeddings_used(self) -> list[str]:
        extra = [self.ablation_embedding] if self.ablation_truncation else []
        return list(dict.fromkeys([*self.embeddings, *extra]))


def _check_subset(name: str, values: list[str], allowed: tuple[str, ...]) -> None:
    bad = [v for v in values if v not in allowed]
    if bad or not values:
        raise ValueError(f"{name} must be a non-empty subset of {allowed}, got {values}")
