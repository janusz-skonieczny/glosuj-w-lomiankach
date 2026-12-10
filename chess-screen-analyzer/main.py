"""Chess Screen Analyzer - entry point.

    python main.py                 start the overlay (hotkeys: F8 scan, F9 auto, F10 hide)
    python main.py --check         test libraries, Stockfish and screen capture
    python main.py --image x.png   analyze a screenshot file and print the result
    python main.py --calibrate     capture piece pictures from the screen (starting position)
"""
from __future__ import annotations

import argparse
import importlib
import platform
import sys
import time
from pathlib import Path


def cmd_check(cfg: dict) -> int:
    ok = True
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}")
    for mod, pip_name in (("numpy", "numpy"), ("cv2", "opencv-python"), ("chess", "chess"),
                          ("mss", "mss"), ("PyQt6.QtWidgets", "PyQt6")):
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "")
            if mod.startswith("PyQt6"):
                from PyQt6.QtCore import PYQT_VERSION_STR as ver
            print(f"  [ok]   {mod:16} {ver}")
        except Exception as e:
            ok = False
            print(f"  [FAIL] {mod:16} {e}\n         Fix: pip install {pip_name}")

    from chess_analyzer.engine import Engine, EngineError
    try:
        import chess
        eng = Engine(cfg["stockfish_path"], 1, 16)
        a = eng.analyse(chess.Board(), depth=10, seconds=1, multipv=1)
        print(f"  [ok]   Stockfish       {eng.name} at {eng.path}")
        print(f"         start position: best {a.best.san_line.split()[1]} eval {a.best.score_text}")
        eng.close()
    except EngineError as e:
        ok = False
        print(f"  [FAIL] Stockfish       {e}")
    except Exception as e:
        ok = False
        print(f"  [FAIL] Stockfish       {type(e).__name__}: {e}")

    try:
        import mss
        with (getattr(mss, "MSS", None) or mss.mss)() as sct:
            for i, m in enumerate(sct.monitors):
                label = "all monitors" if i == 0 else f"monitor {i}"
                print(f"  [ok]   screen {i}        {m['width']}x{m['height']} at ({m['left']},{m['top']}) ({label})")
    except Exception as e:
        ok = False
        print(f"  [FAIL] screen capture  {e}")

    from chess_analyzer.config import templates_dir
    from chess_analyzer.recognize import load_template_sets
    sets = load_template_sets(templates_dir())
    if sets:
        print(f"  [ok]   piece pictures  {', '.join(s.name for s in sets)}")
    else:
        print("  [todo] piece pictures  none yet - run calibration once (see README)")
    print("All good." if ok else "Some checks failed - see the Fix lines above.")
    return 0 if ok else 1


def print_result(res) -> None:
    print(f"Status:   {res.status}")
    if res.region:
        x, y, w, _ = res.region.rect()
        print(f"Board:    {w}x{w}px at ({x},{y}), found by {res.region.method}, score {res.region.score:.1f}")
    if res.position:
        p = res.position
        print(f"FEN:      {p.fen}")
        print(f"View:     {p.orientation_note}; {p.side_note}")
        print(p.board.unicode(empty_square="·") if p.board else "")
    if res.message:
        print(f"Note:     {res.message}")
    if res.analysis and res.analysis.best:
        print(f"Best:     {res.position.board.san(res.analysis.best.move)}   (depth {res.analysis.depth})")
        for i, ln in enumerate(res.analysis.lines, 1):
            print(f"  {i}. {ln.score_text:>7}  {ln.san_line}")


def draw_result(img, res):
    import cv2
    from chess_analyzer.board_detect import draw_debug
    out = draw_debug(img, [res.region] if res.region else [])
    if res.region and res.analysis and res.analysis.best and res.position:
        r = res.region
        mv = res.analysis.best.move

        def center(sq):
            f, rk = sq % 8, sq // 8
            col, row = (f, 7 - rk) if res.position.white_bottom else (7 - f, rk)
            return int(r.x + (col + 0.5) * r.cell), int(r.y + (row + 0.5) * r.cell)
        cv2.arrowedLine(out, center(mv.from_square), center(mv.to_square), (0, 140, 255),
                        max(2, int(r.cell / 8)), tipLength=0.25)
    return out


def _setup_output() -> None:
    """Started by double-click (pythonw) there is no console: write to a log file instead."""
    if sys.stdout is None or sys.stderr is None:
        log = open(Path(__file__).resolve().parent / "chess_analyzer.log", "w",
                   encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    import faulthandler
    try:
        faulthandler.enable(sys.stderr)  # report hard crashes instead of closing silently
    except (AttributeError, ValueError, OSError):
        pass


def main() -> int:
    _setup_output()
    ap = argparse.ArgumentParser(description="Find a chessboard on screen and analyze it with Stockfish.")
    ap.add_argument("--check", action="store_true", help="test libraries, Stockfish and screen capture")
    ap.add_argument("--image", help="analyze this screenshot file instead of the screen")
    ap.add_argument("--calibrate", action="store_true",
                    help="save piece pictures from a board showing a known position")
    ap.add_argument("--name", default="pieces", help="name for the piece picture set (calibration)")
    ap.add_argument("--fen", default=None, help="position shown during calibration (default: start)")
    ap.add_argument("--delay", type=float, default=3.0, help="seconds to wait before a screen capture")
    ap.add_argument("--side", choices=["auto", "white", "black"], default="auto")
    ap.add_argument("--orientation", choices=["auto", "white", "black"], default="auto",
                    help="which color is at the bottom of the board")
    ap.add_argument("--debug-image", help="save a picture with the detected grid and best move")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from chess_analyzer.config import load_config
    cfg = load_config()

    if args.check:
        return cmd_check(cfg)

    if args.image or args.calibrate:
        import chess
        import cv2
        from chess_analyzer.pipeline import Scanner, grab_screen
        from chess_analyzer.recognize import CalibrationError
        if args.image:
            img = cv2.imread(args.image)
            if img is None:
                print(f"Could not read image {args.image}")
                return 1
        else:
            print(f"Capturing the screen in {args.delay:.0f} s - show the board now...")
            time.sleep(args.delay)
            img, _ = grab_screen(cfg.get("monitor", 0))
        scanner = Scanner(cfg)
        try:
            if args.calibrate:
                try:
                    print(scanner.calibrate_image(img, args.name, args.fen or chess.STARTING_FEN))
                    return 0
                except CalibrationError as e:
                    print(f"Calibration failed: {e}")
                    return 1
            res = scanner.scan_image(img, args.orientation, args.side)
            print_result(res)
            if args.debug_image:
                cv2.imwrite(args.debug_image, draw_result(img, res))
                print(f"Saved {args.debug_image}")
            return 0 if res.status == "ok" else 2
        finally:
            scanner.close()

    from chess_analyzer.overlay import run_overlay
    return run_overlay(cfg)


if __name__ == "__main__":
    sys.exit(main())
