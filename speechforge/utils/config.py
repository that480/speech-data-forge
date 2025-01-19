"""Configuration management."""

import yaml
from pathlib import Path
from typing import Any, Dict, Optional


class Config:
    """Simple config container loaded from YAML."""

    def __init__(self, cfg_dict: Dict[str, Any]):
        for k, v in cfg_dict.items():
            if isinstance(v, dict):
                setattr(self, k, Config(v))
            else:
                setattr(self, k, v)

    def __repr__(self):
        items = ", ".join(f"{k}={v!r}" for k, v in self.__dict__.items())
        return f"Config({items})"

    def to_dict(self) -> Dict[str, Any]:
        out = {}
        for k, v in self.__dict__.items():
            if isinstance(v, Config):
                out[k] = v.to_dict()
            else:
                out[k] = v
        return out

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path, "r") as f:
            raw = yaml.safe_load(f)
        return cls(raw or {})

    def get(self, key: str, default=None):
        return getattr(self, key, default)


def load_config(path: str, overrides: Optional[Dict] = None) -> Config:
    """Load config from YAML with optional overrides."""
    cfg = Config.from_yaml(path)
    if overrides:
        for k, v in overrides.items():
            keys = k.split(".")
            obj = cfg
            for subk in keys[:-1]:
                obj = getattr(obj, subk)
            setattr(obj, keys[-1], v)
    return cfg
