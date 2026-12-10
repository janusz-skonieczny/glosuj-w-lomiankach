"""Make fake 'screenshots' with chessboards for testing (test-only).

Needs: pip install cairosvg pillow   (not needed to run the app)
"""
from __future__ import annotations

import random

import cairosvg
import chess
import chess.svg
import cv2
import numpy as np

THEMES = {
    "brown": {"square light": "#f0d9b5", "square dark": "#b58863"},
    "green": {"square light": "#eeeed2", "square dark": "#769656"},
    "blue": {"square light": "#dee3e6", "square dark": "#8ca2ad"},
    "gray": {"square light": "#e0e0e0", "square dark": "#8a8a8a"},
}


def render_board(board: chess.Board, size: int, theme: str = "brown", flipped: bool = False,
                 coordinates=False, lastmove: chess.Move | None = None) -> np.ndarray:
    colors = dict(THEMES[theme])
    svg = chess.svg.board(board, size=size, orientation=not flipped, coordinates=coordinates,
                          colors=colors, lastmove=lastmove, borders=False)
    png = cairosvg.svg2png(bytestring=svg.encode())
    arr = np.frombuffer(png, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def board_geometry(size: int, coordinates: bool) -> tuple[float, float]:
    """Offset of the playing area and cell size inside a chess.svg image."""
    margin = 15 if coordinates == "outside" else 0
    full = 8 * 45 + 2 * margin  # chess.svg viewBox units
    scale = size / full
    return margin * scale, 45 * scale


def fake_desktop(w: int, h: int, rng: random.Random) -> np.ndarray:
    img = np.full((h, w, 3), rng.randint(20, 60), np.uint8)
    for _ in range(40):
        x, y = rng.randint(0, w), rng.randint(0, h)
        cw, ch = rng.randint(20, 400), rng.randint(10, 200)
        col = tuple(rng.randint(0, 255) for _ in range(3))
        cv2.rectangle(img, (x, y), (x + cw, y + ch), col, -1)
    for _ in range(60):
        cv2.putText(img, "lorem ipsum chess", (rng.randint(0, w), rng.randint(0, h)),
                    cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.4, 1.2),
                    tuple(rng.randint(0, 255) for _ in range(3)), 1)
    # Some small square UI icons that look like squares.
    for _ in range(15):
        x, y, s = rng.randint(0, w - 40), rng.randint(0, h - 40), rng.randint(14, 30)
        cv2.rectangle(img, (x, y), (x + s, y + s), (200, 200, 200), -1)
    return img


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def make_case(board: chess.Board, size: int, theme: str, flipped: bool, coordinates: bool,
              seed: int, lastmove=None, screen=(1600, 900), quality: int = 80):
    """Return (screenshot, (x, y, cell)) with the true board geometry."""
    rng = random.Random(seed)
    desk = fake_desktop(*screen, rng)
    b = render_board(board, size, theme, flipped, coordinates, lastmove)
    bx = rng.randint(0, screen[0] - b.shape[1])
    by = rng.randint(0, screen[1] - b.shape[0])
    desk[by:by + b.shape[0], bx:bx + b.shape[1]] = b
    off, cell = board_geometry(size, coordinates)
    return jpeg(desk, quality), (bx + off, by + off, cell)
