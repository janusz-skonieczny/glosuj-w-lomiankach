"""Settings stored in config.json next to main.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def app_dir() -> Path:
    """Folder that holds config.json and templates (works for the .exe too)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


DEFAULTS = {
    "stockfish_path": r"C:\Users\jan\Desktop\stockfish",
    "hotkey_scan": "F8",
    "hotkey_toggle_auto": "F9",
    "hotkey_hide": "F10",
    "hotkey_quit": "ctrl+shift+F10",
    "hotkey_calibrate": "ctrl+shift+F8",
    "analysis_depth": 18,
    "analysis_max_seconds": 3.0,
    "multipv": 3,
    "engine_threads": 2,
    "engine_hash_mb": 128,
    "scan_interval_seconds": 1.5,
    "auto_scan_on_start": False,
    "monitor": 0,
    "default_side_to_move": "white",
    "uncertainty_ratio": 0.80,
    "show_arrow": True,
    "exclude_overlay_from_capture": True,
    "panel_x": 40,
    "panel_y": 40,
    "panel_opacity": 0.88,
}


def config_path() -> Path:
    return app_dir() / "config.json"


def load_config() -> dict:
    path = config_path()
    cfg = dict(DEFAULTS)
    if path.exists():
        try:
            cfg.update(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError as e:
            raise SystemExit(
                f"config.json has a typo on line {e.lineno}, column {e.colno}: {e.msg}.\n"
                "Tip: Windows paths need double backslashes in JSON, "
                r'e.g. "C:\\Users\\jan\\Desktop\\stockfish"') from e
    else:
        save_config(cfg)
    return cfg


def save_config(cfg: dict) -> None:
    config_path().write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def templates_dir() -> Path:
    return app_dir() / "templates"
