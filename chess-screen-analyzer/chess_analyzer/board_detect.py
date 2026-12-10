"""Find 8x8 chessboards in a screenshot.

Two strategies run and every candidate gets a "checkerboard score":

1. Flat squares: empty board squares are flat, single-color square regions
   that sit on a regular grid. We find them, work out the grid pitch and
   offset, and pick the 8x8 window that contains them.
2. Outlines: large square-ish contours (the board frame) are refined by
   locating the 9 evenly spaced grid lines inside them.

The checkerboard score checks that the squares alternate between two
background colors. Boards with theme colors, highlights, coordinates,
any size, and either orientation all pass this test.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BoardRegion:
    x: float          # left edge in image pixels
    y: float          # top edge in image pixels
    cell: float       # size of one square in pixels
    score: float      # checkerboard score (higher is better)
    method: str = ""

    @property
    def size(self) -> float:
        return self.cell * 8

    def rect(self) -> tuple[int, int, int, int]:
        return int(round(self.x)), int(round(self.y)), int(round(self.size)), int(round(self.size))

    def cell_rect(self, row: int, col: int) -> tuple[int, int, int, int]:
        x0 = int(round(self.x + col * self.cell))
        y0 = int(round(self.y + row * self.cell))
        x1 = int(round(self.x + (col + 1) * self.cell))
        y1 = int(round(self.y + (row + 1) * self.cell))
        return x0, y0, x1 - x0, y1 - y0


MIN_CELL = 12      # pixels; smaller boards are not readable anyway
MIN_SCORE = 3.0    # minimum checkerboard score to accept a board


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def _cell_bg_colors(img: np.ndarray, x: float, y: float, cell: float, n: int = 8,
                    start: int = 0) -> np.ndarray | None:
    """Median color of a thin ring inside each cell (ignores pieces in the middle).

    Returns array (n, n, 3) or None if the grid leaves the image.
    """
    h, w = img.shape[:2]
    x0 = x + start * cell
    y0 = y + start * cell
    if x0 < 0 or y0 < 0 or x0 + n * cell > w + 1 or y0 + n * cell > h + 1:
        return None
    out = np.zeros((n, n, 3), np.float32)
    inset_a = max(1, int(cell * 0.06))
    inset_b = max(inset_a + 1, int(cell * 0.16))
    for r in range(n):
        for c in range(n):
            cx0 = int(round(x0 + c * cell))
            cy0 = int(round(y0 + r * cell))
            cs = int(round(cell))
            patch = img[cy0:cy0 + cs, cx0:cx0 + cs]
            if patch.shape[0] < cs or patch.shape[1] < cs:
                return None
            ring = np.concatenate([
                patch[inset_a:inset_b, inset_a:cs - inset_a].reshape(-1, 3),
                patch[cs - inset_b:cs - inset_a, inset_a:cs - inset_a].reshape(-1, 3),
                patch[inset_b:cs - inset_b, inset_a:inset_b].reshape(-1, 3),
                patch[inset_b:cs - inset_b, cs - inset_b:cs - inset_a].reshape(-1, 3),
            ])
            out[r, c] = np.median(ring, axis=0)
    return out


def checker_score(img: np.ndarray, x: float, y: float, cell: float) -> float:
    """How strongly the 8x8 grid at (x, y, cell) looks like a checkerboard.

    score = distance between the two square colors / spread inside each color.
    Also penalizes grids whose pattern continues outside (wrong offset).
    """
    bg = _cell_bg_colors(img, x, y, cell)
    if bg is None:
        return 0.0
    parity = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(bool)
    a = bg[~parity]
    b = bg[parity]
    ca = np.median(a, axis=0)
    cb = np.median(b, axis=0)
    between = float(np.linalg.norm(ca - cb))
    if between < 12:
        return 0.0
    # Spread: use the 75th percentile so a few highlighted squares do not hurt.
    da = np.linalg.norm(a - ca, axis=1)
    db = np.linalg.norm(b - cb, axis=1)
    within = float(np.percentile(np.concatenate([da, db]), 75)) + 4.0
    # Count squares that are clearly closer to the wrong color.
    wrong = int(np.sum(np.linalg.norm(a - cb, axis=1) < da)) + int(np.sum(np.linalg.norm(b - ca, axis=1) < db))
    if wrong > 8:
        return 0.0
    score = between / within * (1.0 - wrong / 16.0)

    # Penalty if the checker pattern continues one square beyond any edge.
    outside = 0
    total = 0
    for dx, dy in ((-1, 0), (8, 0), (0, -1), (0, 8)):
        for k in range(8):
            cx = x + (dx if dx in (-1, 8) else k) * cell
            cy = y + (dy if dy in (-1, 8) else k) * cell
            ring = _cell_bg_colors(img, cx, cy, cell, n=1)
            if ring is None:
                continue
            total += 1
            r = dy if dy in (-1, 8) else k
            c = dx if dx in (-1, 8) else k
            expect = cb if (r + c) % 2 else ca
            other = ca if (r + c) % 2 else cb
            col = ring[0, 0]
            if np.linalg.norm(col - expect) < within and np.linalg.norm(col - other) > between * 0.5:
                outside += 1
    if total:
        score *= 1.0 - 0.8 * (outside / total)
    return score


# --------------------------------------------------------------------------
# Strategy 1: flat squares on a grid
# --------------------------------------------------------------------------
def _flat_square_components(img: np.ndarray) -> np.ndarray:
    """Return array of (cx, cy, w, h) for flat, square-ish regions."""
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    kernel = np.ones((3, 3), np.uint8)
    grad = cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, kernel).max(axis=2)
    flat = (grad < 14).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    if n <= 1:
        return np.zeros((0, 4), np.float32)
    s = stats[1:]
    w, h, area = s[:, 2], s[:, 3], s[:, 4]
    side = np.maximum(w, h)
    ok = (
        (w >= MIN_CELL - 2) & (h >= MIN_CELL - 2)
        & (np.abs(w - h) <= np.maximum(2, 0.06 * side))
        & (area >= 0.45 * w * h)
        & (side < min(img.shape[:2]) / 7)
    )
    s = s[ok]
    return np.stack([s[:, 0] + s[:, 2] / 2.0, s[:, 1] + s[:, 3] / 2.0, s[:, 2], s[:, 3]], axis=1).astype(np.float32)


def _grid_candidates_from_squares(img: np.ndarray) -> list[tuple[float, float, float]]:
    comps = _flat_square_components(img)
    if len(comps) < 6:
        return []
    cands: list[tuple[float, float, float]] = []
    used = np.zeros(len(comps), bool)
    sizes = comps[:, 2]
    order = np.argsort(-sizes)
    for i in order:
        if used[i]:
            continue
        sz = sizes[i]
        tol = max(2.0, 0.05 * sz)
        group_idx = np.where((np.abs(sizes - sz) <= tol) & ~used)[0]
        if len(group_idx) < 6:
            continue
        g = comps[group_idx]
        # Pitch: nearest neighbor along a row.
        dxs = []
        for j in range(len(g)):
            same_row = np.abs(g[:, 1] - g[j, 1]) < sz / 4
            d = g[same_row, 0] - g[j, 0]
            d = d[(d > sz * 0.8) & (d < sz * 1.6)]
            if len(d):
                dxs.append(d.min())
        if len(dxs) < 3:
            continue
        pitch = float(np.median(dxs))
        # Group by connected grid clusters (squares can come from several boards).
        remaining = list(range(len(g)))
        while remaining:
            seed = remaining[0]
            cluster = [seed]
            frontier = [seed]
            rem = set(remaining[1:])
            while frontier:
                k = frontier.pop()
                near = [m for m in rem if abs(g[m, 0] - g[k, 0]) < pitch * 2.6 and abs(g[m, 1] - g[k, 1]) < pitch * 2.6]
                for m in near:
                    rem.discard(m)
                    cluster.append(m)
                    frontier.append(m)
            remaining = sorted(rem)
            if len(cluster) < 6:
                continue
            cg = g[cluster]
            # Refine pitch with a least-squares fit of index vs center.
            ox = cg[0, 0]
            oy = cg[0, 1]
            ix = np.round((cg[:, 0] - ox) / pitch)
            iy = np.round((cg[:, 1] - oy) / pitch)
            if np.ptp(ix) >= 1:
                pitch_x = np.polyfit(ix, cg[:, 0], 1)[0] if len(set(ix)) > 1 else pitch
            else:
                pitch_x = pitch
            if np.ptp(iy) >= 1:
                pitch_y = np.polyfit(iy, cg[:, 1], 1)[0] if len(set(iy)) > 1 else pitch
            else:
                pitch_y = pitch
            p = float((pitch_x + pitch_y) / 2)
            fx = float(np.median(cg[:, 0] - ix * p))  # center x of index 0
            fy = float(np.median(cg[:, 1] - iy * p))
            # Drop squares that are not on the grid (UI icons and such).
            rx = np.abs(cg[:, 0] - fx - ix * p)
            ry = np.abs(cg[:, 1] - fy - iy * p)
            on = (rx < p * 0.15) & (ry < p * 0.15)
            used[group_idx[cluster]] = True
            if on.sum() < 6:
                continue
            ix, iy = ix[on].astype(int), iy[on].astype(int)
            imin, imax = int(ix.min()), int(ix.max())
            jmin, jmax = int(iy.min()), int(iy.max())
            windows = []
            for i0 in range(min(imin, imax - 7), max(imin, imax - 7) + 1):
                for j0 in range(min(jmin, jmax - 7), max(jmin, jmax - 7) + 1):
                    inside = int(np.sum((ix >= i0) & (ix < i0 + 8) & (iy >= j0) & (iy < j0 + 8)))
                    windows.append((inside, i0, j0))
            best = max(w[0] for w in windows)
            for inside, i0, j0 in windows:
                if inside >= max(6, 0.6 * best):
                    cands.append((fx + i0 * p - p / 2, fy + j0 * p - p / 2, p))
    return cands


# --------------------------------------------------------------------------
# Strategy 2: board outline + grid lines
# --------------------------------------------------------------------------
def _square_contours(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 30, 90)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < MIN_CELL * 8 or h < MIN_CELL * 8:
            continue
        if abs(w - h) > 0.08 * max(w, h):
            continue
        if cv2.contourArea(c) < 0.6 * w * h:
            continue
        rects.append((x, y, w, h))
    # Deduplicate near-identical rects.
    rects.sort(key=lambda r: -r[2] * r[3])
    out: list[tuple[int, int, int, int]] = []
    for r in rects:
        if all(abs(r[0] - o[0]) > 4 or abs(r[1] - o[1]) > 4 or abs(r[2] - o[2]) > 4 for o in out):
            out.append(r)
    return out[:30]


def _fit_lines(profile: np.ndarray, length: int) -> tuple[float, float] | None:
    """Find offset and pitch of 9 evenly spaced peaks in a 1-D edge profile."""
    best = None
    lo = max(MIN_CELL, length / 8 * 0.80)
    hi = length / 8 * 1.02
    for pitch in np.arange(lo, hi, 0.5):
        span = pitch * 8
        for off in np.arange(0, length - span + 1, 1.0):
            idx = np.round(off + np.arange(9) * pitch).astype(int)
            idx = np.clip(idx, 0, len(profile) - 1)
            # Inner lines matter most: the outer frame often has its own edges.
            s = profile[idx[1:8]].sum() + 0.3 * profile[idx[[0, 8]]].sum()
            if best is None or s > best[0]:
                best = (s, off, pitch)
    if best is None:
        return None
    return best[1], best[2]


def _refine_rect(img: np.ndarray, rect: tuple[int, int, int, int]) -> tuple[float, float, float] | None:
    x, y, w, h = rect
    patch = img[y:y + h, x:x + w]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    # Grid lines are long: use the median along the line, not the sum,
    # so piece edges do not dominate.
    col_prof = np.percentile(gx, 60, axis=0)
    row_prof = np.percentile(gy, 60, axis=1)
    fx = _fit_lines(col_prof, w)
    fy = _fit_lines(row_prof, h)
    if not fx or not fy:
        return None
    pitch = (fx[1] + fy[1]) / 2
    return x + fx[0], y + fy[0], pitch


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def _local_refine(img: np.ndarray, x: float, y: float, p: float) -> tuple[float, float, float, float]:
    """Try small shifts/scales around a candidate and keep the best score."""
    best = (checker_score(img, x, y, p), x, y, p)
    step = max(1.0, p * 0.04)
    for dp in (-step / 2, 0, step / 2):
        for dx in (-step, 0, step):
            for dy in (-step, 0, step):
                s = checker_score(img, x + dx, y + dy, p + dp)
                if s > best[0]:
                    best = (s, x + dx, y + dy, p + dp)
    return best


def detect_boards(img: np.ndarray, max_boards: int = 2) -> list[BoardRegion]:
    """Find chessboards in a BGR image. Best board first."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    scored: list[BoardRegion] = []
    for (x, y, p) in _grid_candidates_from_squares(img):
        s = checker_score(img, x, y, p)
        if s > MIN_SCORE * 0.7:
            scored.append(BoardRegion(x, y, p, s, "squares"))
    for rect in _square_contours(img):
        ref = _refine_rect(img, rect)
        if ref is None:
            continue
        s = checker_score(img, *ref)
        if s > MIN_SCORE * 0.7:
            scored.append(BoardRegion(ref[0], ref[1], ref[2], s, "outline"))

    scored.sort(key=lambda b: -b.score)
    result: list[BoardRegion] = []
    for b in scored:
        if any(_overlap(b, r) > 0.3 for r in result):
            continue
        s, x, y, p = _local_refine(img, b.x, b.y, b.cell)
        if s < MIN_SCORE:
            continue
        result.append(BoardRegion(x, y, p, s, b.method))
        if len(result) >= max_boards:
            break
    return result


def _overlap(a: BoardRegion, b: BoardRegion) -> float:
    ax0, ay0, ax1, ay1 = a.x, a.y, a.x + a.size, a.y + a.size
    bx0, by0, bx1, by1 = b.x, b.y, b.x + b.size, b.y + b.size
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    return inter / min(a.size ** 2, b.size ** 2)


def draw_debug(img: np.ndarray, boards: list[BoardRegion]) -> np.ndarray:
    out = img.copy()
    for i, b in enumerate(boards):
        color = (0, 200, 0) if i == 0 else (0, 160, 255)
        for k in range(9):
            x = int(round(b.x + k * b.cell))
            y = int(round(b.y + k * b.cell))
            cv2.line(out, (x, int(b.y)), (x, int(b.y + b.size)), color, 1)
            cv2.line(out, (int(b.x), y), (int(b.x + b.size), y), color, 1)
        cv2.putText(out, f"{b.method} {b.score:.1f}", (int(b.x), max(12, int(b.y) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out
