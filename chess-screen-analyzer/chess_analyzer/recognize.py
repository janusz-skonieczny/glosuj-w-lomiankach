"""Piece recognition by template matching.

Calibration: show a board with a known position (default: the starting
position) and we save a picture of each piece type from it ("templates").
Recognition: each square is compared with every template; the closest
template wins. If the best and second-best guesses are too close, or nothing
matches well, the square is marked "uncertain" instead of guessing.

Each square is turned into a small feature image:
  channel 0 = where the piece is (pixels that differ from the square color)
  channel 1 = how bright the piece is there (+ white piece, - black piece)
This removes the square color, so a template taken on a light square
also works on a dark or highlighted square.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import chess
import cv2
import numpy as np

from .board_detect import BoardRegion

FEAT = 32            # feature image size
SHIFT = 2            # allowed misalignment in feature pixels
CORNER = 7           # ignore corners (coordinate letters live there)
MAX_PER_LABEL = 4    # templates kept per piece type
PIECE_LABELS = "PNBRQKpnbrqk"


@dataclass
class CellFeature:
    feat: np.ndarray       # (2, FEAT, FEAT)
    fg: float              # fraction of the center covered by a piece
    bg: np.ndarray         # square background color (BGR)


def cell_feature(crop: np.ndarray) -> CellFeature:
    f = cv2.resize(crop, (FEAT, FEAT), interpolation=cv2.INTER_AREA).astype(np.float32)
    ring = np.concatenate([f[1:3, 1:-1].reshape(-1, 3), f[-3:-1, 1:-1].reshape(-1, 3),
                           f[3:-3, 1:3].reshape(-1, 3), f[3:-3, -3:-1].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    dist = np.linalg.norm(f - bg, axis=2)
    mask = np.clip((dist - 22.0) / 20.0, 0.0, 1.0)
    for ys in (slice(0, CORNER), slice(FEAT - CORNER, FEAT)):
        for xs in (slice(0, CORNER), slice(FEAT - CORNER, FEAT)):
            mask[ys, xs] = 0.0
    gray = cv2.cvtColor(f.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    feat = np.stack([mask, mask * (2.0 * gray - 1.0)])
    feat = np.stack([cv2.GaussianBlur(ch, (3, 3), 0) for ch in feat])
    a, b = int(FEAT * 0.15), int(FEAT * 0.85)
    fg = float(mask[a:b, a:b].mean())
    return CellFeature(feat, fg, bg)


def board_features(img: np.ndarray, region: BoardRegion) -> list[list[CellFeature]]:
    rows = []
    for r in range(8):
        row = []
        for c in range(8):
            x, y, w, h = region.cell_rect(r, c)
            row.append(cell_feature(img[max(0, y):y + h, max(0, x):x + w]))
        rows.append(row)
    return rows


def _shift_distance(feat: np.ndarray, templates: np.ndarray) -> np.ndarray:
    """Smallest mean squared difference over small shifts. Returns (N,)."""
    p = SHIFT
    padded = np.pad(feat, ((0, 0), (p, p), (p, p)))
    best = np.full(len(templates), np.inf, np.float32)
    for dy in range(2 * p + 1):
        for dx in range(2 * p + 1):
            win = padded[:, dy:dy + FEAT, dx:dx + FEAT]
            d = ((templates - win[None]) ** 2).mean(axis=(1, 2, 3))
            best = np.minimum(best, d)
    return best


# --------------------------------------------------------------------------
# Template sets
# --------------------------------------------------------------------------
@dataclass
class TemplateSet:
    name: str
    labels: list[str]
    feats: np.ndarray            # (N, 2, FEAT, FEAT)
    empty_thr: float
    notes: dict = field(default_factory=dict)

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{self.name}.npz"
        np.savez_compressed(path, feats=self.feats, labels=np.array(self.labels),
                            empty_thr=np.float32(self.empty_thr),
                            notes=np.array(json.dumps(self.notes)))
        return path

    @classmethod
    def load(cls, path: Path) -> "TemplateSet":
        d = np.load(path, allow_pickle=False)
        return cls(path.stem, [str(x) for x in d["labels"]], d["feats"].astype(np.float32),
                   float(d["empty_thr"]), json.loads(str(d["notes"])))


def load_template_sets(folder: Path) -> list[TemplateSet]:
    if not folder.exists():
        return []
    return [TemplateSet.load(p) for p in sorted(folder.glob("*.npz"))]


def screen_to_square(r: int, c: int, white_bottom: bool) -> int:
    """Screen row/col (0 = top-left) to a python-chess square."""
    if white_bottom:
        return chess.square(c, 7 - r)
    return chess.square(7 - c, r)


class CalibrationError(Exception):
    pass


def calibrate(img: np.ndarray, region: BoardRegion, name: str,
              fen: str = chess.STARTING_FEN) -> tuple[TemplateSet, bool]:
    """Build templates from a board showing a known position.

    Works for either orientation; returns (template set, white_at_bottom).
    """
    board = chess.Board(fen)
    cells = board_features(img, region)
    results = []
    for white_bottom in (True, False):
        groups: dict[str, list[CellFeature]] = {}
        empties: list[float] = []
        pieces: list[float] = []
        for r in range(8):
            for c in range(8):
                pc = board.piece_at(screen_to_square(r, c, white_bottom))
                cf = cells[r][c]
                if pc is None:
                    empties.append(cf.fg)
                else:
                    pieces.append(cf.fg)
                    groups.setdefault(pc.symbol(), []).append(cf)
        # Consistency: same pieces should look alike; also white should be brighter.
        spread = 0.0
        for lst in groups.values():
            if len(lst) > 1:
                arr = np.stack([x.feat for x in lst])
                spread += float(((arr - arr.mean(0)) ** 2).mean()) * len(lst)
        bright_w = np.mean([x.feat[1].sum() / max(1e-6, x.feat[0].sum())
                            for k, lst in groups.items() if k.isupper() for x in lst] or [0])
        bright_b = np.mean([x.feat[1].sum() / max(1e-6, x.feat[0].sum())
                            for k, lst in groups.items() if k.islower() for x in lst] or [0])
        results.append((spread - (bright_w - bright_b), white_bottom, groups, empties, pieces))
    results.sort(key=lambda t: t[0])
    _, white_bottom, groups, empties, pieces = results[0]

    if not pieces:
        raise CalibrationError("The position has no pieces.")
    e_max = max(empties) if empties else 0.0
    p_min = min(pieces)
    if p_min <= e_max:
        raise CalibrationError(
            "Could not tell empty squares from pieces. Is the board showing exactly "
            f"this position? (empty max {e_max:.3f} >= piece min {p_min:.3f})")
    empty_thr = (e_max + p_min) / 2

    labels: list[str] = []
    feats: list[np.ndarray] = []
    for sym, lst in sorted(groups.items()):
        # Prefer a mix of light-square and dark-square samples.
        lst = sorted(lst, key=lambda cf: float(cf.bg.sum()))
        pick = lst if len(lst) <= MAX_PER_LABEL else [lst[int(i)] for i in np.linspace(0, len(lst) - 1, MAX_PER_LABEL)]
        for cf in pick:
            labels.append(sym)
            feats.append(cf.feat)
    missing = [s for s in PIECE_LABELS if s not in groups]
    notes = {"fen": fen, "cell_px": round(region.cell, 1), "missing": missing}
    return TemplateSet(name, labels, np.stack(feats).astype(np.float32), empty_thr, notes), white_bottom


# --------------------------------------------------------------------------
# Recognition
# --------------------------------------------------------------------------
@dataclass
class Recognition:
    grid: list[list[str]]                  # '.' empty, piece letter, or '?' unknown
    uncertain: list[tuple[int, int]]       # screen (row, col) of unsure squares
    bg: np.ndarray                         # (8, 8, 3) square colors
    template_set: str
    cost: float


def recognize(img: np.ndarray, region: BoardRegion, sets: list[TemplateSet],
              ratio_thr: float = 0.80) -> Recognition | None:
    if not sets:
        return None
    cells = board_features(img, region)
    bg = np.array([[cf.bg for cf in row] for row in cells], np.float32)
    best: Recognition | None = None
    for ts in sets:
        grid = [["."] * 8 for _ in range(8)]
        uncertain = []
        cost = 0.0
        energy = float((ts.feats ** 2).mean())
        labels = np.array(ts.labels)
        for r in range(8):
            for c in range(8):
                cf = cells[r][c]
                if cf.fg < ts.empty_thr:
                    if cf.fg > ts.empty_thr * 0.75:
                        uncertain.append((r, c))
                    cost += cf.fg
                    continue
                d = _shift_distance(cf.feat, ts.feats)
                i = int(np.argmin(d))
                lab = labels[i]
                other = d[labels != lab]
                d2 = float(other.min()) if len(other) else np.inf
                cost += float(d[i]) / energy
                grid[r][c] = str(lab)
                if d[i] > 0.9 * energy:
                    grid[r][c] = "?"
                    uncertain.append((r, c))
                elif d2 > 0 and d[i] / d2 > ratio_thr:
                    uncertain.append((r, c))
                elif cf.fg < ts.empty_thr * 1.25:
                    uncertain.append((r, c))
        rec = Recognition(grid, uncertain, bg, ts.name, cost)
        if best is None or rec.cost < best.cost:
            best = rec
    return best
