import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: Path) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_all_configs(config_dir: Path) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {}
    for name in ["runtime.yaml", "models.yaml", "eval.yaml"]:
        cfg.update(load_yaml(config_dir / name))
    prompts = load_yaml(config_dir / "prompts" / "agents.yaml")
    cfg["prompts"] = prompts
    return cfg


def config_hash(cfg: Dict[str, Any]) -> str:
    raw = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
