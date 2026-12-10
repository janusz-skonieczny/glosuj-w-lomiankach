"""End-to-end tests on synthetic screenshots.

Run:  pip install -r requirements-dev.txt  then  python -m pytest tests -q
(cairosvg needs the Cairo library; on Windows the easiest is to run the
tests in WSL. The app itself does not need any of this.)
"""
import random
import shutil

import chess
import pytest

from chess_analyzer.board_detect import detect_boards
from chess_analyzer.position import build_position
from chess_analyzer.recognize import calibrate, recognize
from tests.make_synthetic import THEMES, fake_desktop, make_case


def random_position(seed: int) -> chess.Board:
    r = random.Random(seed)
    b = chess.Board()
    for _ in range(r.randint(6, 60)):
        moves = list(b.legal_moves)
        if not moves:
            break
        b.push(r.choice(moves))
    return b


@pytest.mark.parametrize("seed", range(12))
def test_detects_board(seed):
    r = random.Random(seed)
    img, (x, y, cell) = make_case(random_position(seed), r.choice([180, 320, 480, 640]),
                                  r.choice(list(THEMES)), r.random() < 0.5,
                                  r.choice([False, "inside", "outside"]), seed, screen=(1920, 1080))
    boards = detect_boards(img)
    assert boards, "no board found"
    b = boards[0]
    assert abs(b.x - x) < cell * 0.15 and abs(b.y - y) < cell * 0.15 and abs(b.cell - cell) < cell * 0.04


def test_no_false_positive():
    for s in range(5):
        assert not detect_boards(fake_desktop(1920, 1080, random.Random(s)))


@pytest.mark.parametrize("theme", list(THEMES))
def test_recognize_positions(theme):
    img, _ = make_case(chess.Board(), 480, theme, False, "inside", seed=1)
    ts, white_bottom = calibrate(img, detect_boards(img)[0], theme)
    assert white_bottom
    for k in range(4):
        board = random_position(k * 31 + 7)
        shot, _ = make_case(board, random.Random(k).choice([240, 320, 640]), theme, k % 2 == 1,
                            "inside", seed=k, lastmove=board.peek())
        pos = build_position(recognize(shot, detect_boards(shot)[0], [ts]))
        assert not pos.uncertain_squares and not pos.problems
        assert pos.board.board_fen() == board.board_fen()
        assert pos.side_known and pos.board.turn == board.turn


@pytest.mark.skipif(not shutil.which("stockfish"), reason="stockfish not on PATH")
def test_engine_finds_mate():
    from chess_analyzer.engine import Engine
    eng = Engine("stockfish", 1, 16)
    b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    a = eng.analyse(b, depth=10, seconds=2, multipv=2)
    eng.close()
    assert b.san(a.best.move) == "Qxf7#"
