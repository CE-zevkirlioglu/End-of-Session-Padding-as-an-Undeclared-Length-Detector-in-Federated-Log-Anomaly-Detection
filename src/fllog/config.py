"""YAML configuration reader.

Every experiment is defined by a configuration file. Defaults are in ``configs/default.yaml``.
Experiment files list only the fields they change and are deep-merged over the defaults.
Overrides can be given on the command line as ``key.sub=value``. The configuration actually
used by a run is saved in the result directory.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

import yaml

from .paths import CONFIG_DIR

DEFAULT_CONFIG = CONFIG_DIR / "default.yaml"


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Writes the fields of ``override`` over ``base``; nested dictionaries are merged."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _parse_value(text: str) -> Any:
    """``"0.1"`` → 0.1, ``"true"`` → True, ``"[1, 2]"`` → [1, 2]; otherwise plain text."""
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def apply_overrides(cfg: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Overrides with dotted keys such as ``["fl.rounds=100", "dgc.mu0=0.01"]``.

    Only existing keys can be changed, so that a typo does not silently create a new field.
    """
    out = copy.deepcopy(dict(cfg))
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must have the form 'key=value': {item!r}")
        dotted, raw = item.split("=", 1)
        keys = dotted.strip().split(".")
        node = out
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                raise KeyError(f"No such section in the configuration: {dotted!r}")
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"No such key in the configuration: {dotted!r}")
        node[keys[-1]] = _parse_value(raw.strip())
    return out


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> dict[str, Any]:
    """Reads the defaults, merges the given experiment file over them and applies the overrides."""
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if path is not None:
        with open(path, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    return apply_overrides(cfg, overrides)


def save_config(cfg: Mapping[str, Any], path: str | Path) -> None:
    """Saves the configuration used by the run as YAML (reproducibility)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(cfg), f, allow_unicode=True, sort_keys=False)


def config_fingerprint(cfg: Mapping[str, Any]) -> str:
    """Short, stable digest of the configuration. The same settings always give the same digest."""
    import hashlib

    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]
