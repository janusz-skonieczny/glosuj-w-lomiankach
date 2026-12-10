"""Turn recognized squares into a validated python-chess Board."""
from __future__ import annotations

from dataclasses import dataclass, field

import chess
import numpy as np

from .recognize import Recognition, screen_to_square

# Status flag names differ between python-chess 1.x and 2.x; look them up by name.
_STATUS_NAMES = {
    "STATUS_EMPTY_BOARD": "the board is empty",
    "STATUS_MISSING_KING": "a king is missing",
    "STATUS_NO_WHITE_KING": "no white king",
    "STATUS_NO_BLACK_KING": "no black king",
    "STATUS_TOO_MANY_KINGS": "too many kings",
    "STATUS_TOO_MANY_WHITE_PAWNS": "more than 8 white pawns",
    "STATUS_TOO_MANY_BLACK_PAWNS": "more than 8 black pawns",
    "STATUS_TOO_MANY_WHITE_PIECES": "more than 16 white pieces",
    "STATUS_TOO_MANY_BLACK_PIECES": "more than 16 black pieces",
    "STATUS_TOO_MUCH_MATERIAL": "too many pieces for one side",
    "STATUS_PAWNS_ON_BACKRANK": "pawn on the first or last rank",
    "STATUS_OPPOSITE_CHECK": "the side not to move is in check",
    "STATUS_TOO_MANY_CHECKERS": "too many pieces giving check",
    "STATUS_IMPOSSIBLE_CHECK": "impossible check",
}
STATUS_TEXT = {getattr(chess, k): v for k, v in _STATUS_NAMES.items() if hasattr(chess, k)}


@dataclass
class PositionResult:
    board: chess.Board | None
    fen: str = ""
    white_bottom: bool = True
    orientation_note: str = ""
    side_note: str = ""
    side_known: bool = False
    problems: list[str] = field(default_factory=list)
    uncertain_squares: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.board is not None and not self.problems and not self.uncertain_squares


def _guess_orientation(grid: list[list[str]]) -> tuple[bool, str]:
    wr = [r for r in range(8) for c in range(8) if grid[r][c].isupper()]
    br = [r for r in range(8) for c in range(8) if grid[r][c].islower()]
    if not wr or not br:
        return True, "orientation guessed (white at bottom)"
    diff = float(np.mean(wr) - np.mean(br))
    sure = "" if abs(diff) >= 1.5 else ", unsure - use the Flip button if wrong"
    if diff > 0.5:
        return True, f"white at bottom (auto{sure})"
    if diff < -0.5:
        return False, f"black at bottom (auto{sure})"
    # Pawns are the best hint: white pawns advance up the screen.
    return True, "orientation unclear, assumed white at bottom"


def _last_move_side(rec: Recognition, grid: list[list[str]]) -> chess.Color | None:
    """Find highlighted last-move squares; the piece on one of them just moved."""
    bg = rec.bg
    parity = (np.add.outer(np.arange(8), np.arange(8)) % 2).astype(bool)
    hl = np.zeros((8, 8), bool)
    for p in (False, True):
        cols = bg[parity == p]
        med = np.median(cols, axis=0)
        d = np.linalg.norm(bg - med, axis=2)
        hl |= (parity == p) & (d > 22)
    pts = list(zip(*np.where(hl)))
    if not 1 <= len(pts) <= 2:
        return None
    movers = {grid[r][c] for r, c in pts if grid[r][c] not in (".", "?")}
    if len(movers) != 1:
        return None
    piece = movers.pop()
    return chess.WHITE if piece.isupper() else chess.BLACK


def build_position(rec: Recognition, orientation: str = "auto", side: str = "auto",
                   default_side: str = "white") -> PositionResult:
    grid = rec.grid
    if orientation == "white":
        white_bottom, onote = True, "white at bottom (set)"
    elif orientation == "black":
        white_bottom, onote = False, "black at bottom (set)"
    else:
        white_bottom, onote = _guess_orientation(grid)

    board = chess.Board(None)
    for r in range(8):
        for c in range(8):
            s = grid[r][c]
            if s not in (".", "?"):
                board.set_piece_at(screen_to_square(r, c, white_bottom), chess.Piece.from_symbol(s))

    res = PositionResult(board=None, white_bottom=white_bottom, orientation_note=onote)
    res.uncertain_squares = [chess.square_name(screen_to_square(r, c, white_bottom))
                             for r, c in rec.uncertain]

    # Side to move.
    turn: chess.Color
    if side in ("white", "black"):
        turn = side == "white"
        res.side_note, res.side_known = f"{side} to move (set)", True
    else:
        wk, bk = board.king(chess.WHITE), board.king(chess.BLACK)
        w_check = wk is not None and board.is_attacked_by(chess.BLACK, wk)
        b_check = bk is not None and board.is_attacked_by(chess.WHITE, bk)
        mover = _last_move_side(rec, grid)
        if w_check and not b_check:
            turn, res.side_note, res.side_known = chess.WHITE, "white to move (white is in check)", True
        elif b_check and not w_check:
            turn, res.side_note, res.side_known = chess.BLACK, "black to move (black is in check)", True
        elif mover is not None:
            turn = not mover
            res.side_note = ("white" if turn else "black") + " to move (from last-move highlight)"
            res.side_known = True
        else:
            turn = default_side != "black"
            res.side_note = ("white" if turn else "black") + " to move? (could not tell - use the toggle)"
            res.side_known = False
    board.turn = turn

    # Castling rights: allowed if king and rook are still on their home squares.
    board.set_castling_fen("KQkq")
    board.castling_rights = board.clean_castling_rights()

    status = board.status()
    if status != chess.STATUS_VALID:
        res.problems = [txt for flag, txt in STATUS_TEXT.items() if status & flag]
        if not res.problems:
            res.problems = [f"illegal position (status {int(status)})"]
    res.board = board
    res.fen = board.fen()
    return res
