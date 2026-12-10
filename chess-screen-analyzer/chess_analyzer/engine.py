"""Stockfish via python-chess (UCI)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine


class EngineError(Exception):
    pass


def find_stockfish(path_str: str) -> Path:
    """Accept the .exe itself or the folder it was unzipped into."""
    p = Path(os.path.expandvars(os.path.expanduser(path_str)))
    if p.is_file():
        return p
    if p.is_dir():
        exe = ".exe" if sys.platform == "win32" else ""
        hits = [f for f in p.rglob(f"*{exe}") if f.is_file() and "stockfish" in f.name.lower()]
        if sys.platform != "win32":
            hits = [f for f in hits if os.access(f, os.X_OK)]
        if hits:
            # Prefer the shortest name (e.g. stockfish-windows-x86-64-avx2.exe over helper tools).
            return sorted(hits, key=lambda f: (len(f.parts), len(f.name)))[0]
        raise EngineError(f"No stockfish executable found inside the folder {p}")
    found = shutil.which(path_str) or shutil.which("stockfish")
    if found:
        return Path(found)
    raise EngineError(f"Stockfish not found at {p}. Set \"stockfish_path\" in config.json.")


@dataclass
class Line:
    move: chess.Move
    san_line: str            # e.g. "1. e4 e5 2. Nf3"
    score_text: str          # e.g. "+0.35" or "#3", from White's point of view
    cp_white: int | None
    mate_white: int | None


@dataclass
class Analysis:
    lines: list[Line]
    depth: int

    @property
    def best(self) -> Line | None:
        return self.lines[0] if self.lines else None


def score_text(score: chess.engine.PovScore) -> tuple[str, int | None, int | None]:
    w = score.white()
    if w.is_mate():
        m = w.mate()
        return (f"#{m}" if m > 0 else f"#-{abs(m)}"), None, m
    cp = w.score()
    return f"{cp / 100:+.2f}", cp, None


class Engine:
    def __init__(self, path_str: str, threads: int = 2, hash_mb: int = 128):
        self.path = find_stockfish(path_str)
        kwargs = {}
        if sys.platform == "win32":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # no console flash
        try:
            self._eng = chess.engine.SimpleEngine.popen_uci(str(self.path), **kwargs)
        except (OSError, chess.engine.EngineError) as e:
            raise EngineError(f"Could not start Stockfish ({self.path}): {e}") from e
        self._lock = threading.Lock()
        for name, val in (("Threads", threads), ("Hash", hash_mb)):
            if name in self._eng.options:
                try:
                    self._eng.configure({name: val})
                except chess.engine.EngineError:
                    pass

    @property
    def name(self) -> str:
        return self._eng.id.get("name", "engine")

    def analyse(self, board: chess.Board, depth: int = 18, seconds: float = 3.0,
                multipv: int = 3) -> Analysis:
        n = max(1, min(multipv, board.legal_moves.count()))
        if n == 0 or board.is_game_over():
            return Analysis([], 0)
        with self._lock:
            infos = self._eng.analyse(board, chess.engine.Limit(depth=depth, time=seconds), multipv=n)
        if isinstance(infos, dict):
            infos = [infos]
        lines = []
        depth_reached = 0
        for info in infos:
            pv = info.get("pv")
            if not pv:
                continue
            txt, cp, mate = score_text(info["score"])
            lines.append(Line(pv[0], board.variation_san(pv[:8]), txt, cp, mate))
            depth_reached = max(depth_reached, info.get("depth", 0))
        return Analysis(lines, depth_reached)

    def close(self) -> None:
        try:
            self._eng.quit()
        except Exception:
            pass
