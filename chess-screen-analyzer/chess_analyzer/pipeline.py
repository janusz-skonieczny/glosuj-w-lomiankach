"""Screen capture -> board -> pieces -> FEN -> Stockfish."""
from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from .board_detect import MIN_SCORE, BoardRegion, checker_score, detect_boards
from .config import templates_dir
from .engine import Analysis, Engine, EngineError
from .position import PositionResult, build_position
from .recognize import CalibrationError, TemplateSet, calibrate, load_template_sets, recognize


@dataclass
class ScanResult:
    status: str                      # ok | no_board | not_calibrated | uncertain | illegal | error
    message: str
    region: BoardRegion | None = None
    monitor: dict = field(default_factory=dict)   # mss monitor rect (physical pixels)
    position: PositionResult | None = None
    analysis: Analysis | None = None
    unchanged: bool = False

    @property
    def fen(self) -> str:
        return self.position.fen if self.position else ""


def grab_screen(monitor_index: int = 0) -> tuple[np.ndarray, dict]:
    """Capture a monitor (0 = all monitors together) as a BGR image."""
    import mss
    with (getattr(mss, "MSS", None) or mss.mss)() as sct:
        mons = sct.monitors
        mon = mons[monitor_index] if 0 <= monitor_index < len(mons) else mons[0]
        shot = sct.grab(mon)
        img = np.asarray(shot)[:, :, :3].copy()  # BGRA -> BGR
    return img, dict(mon)


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "pieces"


class Scanner:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.sets: list[TemplateSet] = load_template_sets(templates_dir())
        self.engine: Engine | None = None
        self.engine_error: str = ""
        self._engine_lock = threading.Lock()
        self._last_region: BoardRegion | None = None
        self._last_key: str = ""
        self._last_result: ScanResult | None = None

    # ---- engine -----------------------------------------------------------
    def ensure_engine(self) -> Engine | None:
        with self._engine_lock:
            if self.engine is None and not self.engine_error:
                try:
                    self.engine = Engine(self.cfg["stockfish_path"], self.cfg.get("engine_threads", 2),
                                         self.cfg.get("engine_hash_mb", 128))
                except EngineError as e:
                    self.engine_error = str(e)
            return self.engine

    def close(self) -> None:
        if self.engine:
            self.engine.close()

    # ---- board ------------------------------------------------------------
    def find_board(self, img: np.ndarray) -> BoardRegion | None:
        last = self._last_region
        if last is not None:
            s = checker_score(img, last.x, last.y, last.cell)
            if s >= MIN_SCORE:
                return BoardRegion(last.x, last.y, last.cell, s, "cached")
        boards = detect_boards(img, max_boards=1)
        self._last_region = boards[0] if boards else None
        return self._last_region

    # ---- calibration ------------------------------------------------------
    def calibrate_image(self, img: np.ndarray, name: str = "pieces",
                        fen: str = chess.STARTING_FEN) -> str:
        region = self.find_board(img)
        if region is None:
            raise CalibrationError("No chessboard found on the screen.")
        ts, white_bottom = calibrate(img, region, safe_name(name), fen)
        path = ts.save(templates_dir())
        self.sets = load_template_sets(templates_dir())
        self._last_key = ""
        missing = ts.notes.get("missing") or []
        extra = f" Missing piece types: {''.join(missing)}." if missing else ""
        side = "white" if white_bottom else "black"
        return (f"Saved {len(ts.labels)} piece pictures to {path.name} "
                f"({region.cell:.0f}px squares, {side} at bottom).{extra}")

    # ---- scan -------------------------------------------------------------
    def scan_image(self, img: np.ndarray, orientation: str = "auto", side: str = "auto",
                   analyse: bool = True, monitor: dict | None = None) -> ScanResult:
        monitor = monitor or {"left": 0, "top": 0, "width": img.shape[1], "height": img.shape[0]}
        region = self.find_board(img)
        if region is None:
            return ScanResult("no_board", "No chessboard found on screen.", monitor=monitor)
        if not self.sets:
            return ScanResult("not_calibrated",
                              "Board found, but no piece pictures yet. Show the starting "
                              "position and press the Calibrate hotkey/button.",
                              region=region, monitor=monitor)

        x, y, w, h = region.rect()
        crop = img[max(0, y):y + h, max(0, x):x + w]
        small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA) // 8
        key = hashlib.md5(small.tobytes() + f"{orientation}{side}{region.rect()}".encode()).hexdigest()
        if key == self._last_key and self._last_result is not None:
            self._last_result.unchanged = True
            return self._last_result

        rec = recognize(img, region, self.sets, self.cfg.get("uncertainty_ratio", 0.8))
        pos = build_position(rec, orientation, side, self.cfg.get("default_side_to_move", "white"))
        result = ScanResult("ok", "", region=region, monitor=monitor, position=pos)

        if pos.uncertain_squares:
            sq = ", ".join(pos.uncertain_squares[:8]) + ("..." if len(pos.uncertain_squares) > 8 else "")
            result.status = "uncertain"
            result.message = (f"Not sure about {len(pos.uncertain_squares)} square(s): {sq}. "
                              "Not guessing. If this piece style is new, calibrate it.")
        elif pos.problems:
            result.status = "illegal"
            result.message = "Position is not legal: " + "; ".join(pos.problems) + "."
            if any("not to move" in p for p in pos.problems):
                result.message += " Try switching the side to move."
        elif analyse:
            eng = self.ensure_engine()
            if eng is None:
                result.status = "error"
                result.message = self.engine_error
            else:
                b = pos.board
                if b.is_checkmate():
                    result.message = "Checkmate on the board."
                elif b.is_stalemate():
                    result.message = "Stalemate on the board."
                else:
                    try:
                        result.analysis = eng.analyse(b, self.cfg.get("analysis_depth", 18),
                                                      self.cfg.get("analysis_max_seconds", 3.0),
                                                      self.cfg.get("multipv", 3))
                    except Exception as e:  # engine crashed: restart next time
                        result.status = "error"
                        result.message = f"Stockfish stopped working: {e}"
                        self.engine = None
        self._last_key = key
        self._last_result = result
        return result
