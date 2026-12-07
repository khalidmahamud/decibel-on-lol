"""YAML config loading with ``_base_`` inheritance (child values override base)."""

import copy
import os

import yaml


def _merge(base: dict, child: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str) -> dict:
    with open(path) as f:
        config = yaml.safe_load(f) or {}
    base = config.pop('_base_', None)
    if base:
        config = _merge(load_config(os.path.join(os.path.dirname(path), base)), config)
    return config
