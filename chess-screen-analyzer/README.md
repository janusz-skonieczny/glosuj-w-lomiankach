# Chess Screen Analyzer

A small Windows desktop app. Press **F8**, and it captures your screen, finds a
chessboard (YouTube, streams, PDFs, any app), reads the position, asks
Stockfish, and shows the best move as an arrow on the board plus the top lines
in a small always-on-top panel. Everything runs locally; nothing is uploaded.

## 1. Install

```
pip install -r requirements.txt
```

You already have these (numpy, opencv-python, chess, mss, PyQt6). No torch needed.

Open `config.json` and check `stockfish_path`. It can point to the
`stockfish.exe` file **or** to the folder you unzipped it into. The app finds
the exe inside. In JSON, Windows paths need **double** backslashes:

```json
"stockfish_path": "C:\\Users\\jan\\Desktop\\stockfish"
```

## 2. Check that everything works

```
python main.py --check
```

This imports every library, launches Stockfish (it prints the best first move),
and lists your monitors. Each failure has a "Fix:" line.

## 3. Calibrate once per piece style (about 10 seconds)

The app learns what the pieces look like from a board showing the **starting
position**:

1. Open any board at the starting position (for example, the first frame of a
   video or a new game on a chess site). Either color can be at the bottom.
2. Run `python main.py`, then click **Calibrate** (or press **Ctrl+Shift+F8**).
   Two seconds later, it captures the screen and saves the piece pictures in
   `templates/`.

Do this again for each very different piece style you watch. You can keep
several sets; the app picks the best match automatically. Board colors don't
matter. Calibration on a brown board also works on green or blue boards with
the same pieces.

Command-line alternative, with a 3-second countdown:
`python main.py --calibrate --name lichess`.
If the board shows a different known position, add `--fen "<FEN>"`.

## 4. Run

**Double-click `Chess Analyzer.pyw`** (no console window). Messages go to
`chess_analyzer.log` in the same folder.

* Desktop shortcut: right-click `Chess Analyzer.pyw`, choose **Show more options**,
  then **Send to > Desktop (create shortcut)**.
* Start with Windows: press **Win+R**, type `shell:startup`, press Enter, and put
  a shortcut to `Chess Analyzer.pyw` in that folder.
* Something wrong? Double-click `Chess Analyzer (troubleshoot).bat` instead. It
  shows all messages and errors in a window that stays open.

From a Command Prompt, `python main.py` still works too.

| Key | Action |
|---|---|
| **F8** | Scan now |
| **F9** | Auto-scan on/off (every `scan_interval_seconds`) |
| **F10** | Hide/show the overlay |
| **Ctrl+Shift+F10** | Quit |
| **Ctrl+Shift+F8** | Calibrate (board must show the starting position) |

The panel shows the best move, the evaluation (from White's point of view;
`#3` means mate in 3), and the top 3 lines. An orange arrow on the board shows
the best move, and a faint blue arrow shows the second choice. Drag the panel
anywhere; its position is remembered. The arrow layer is click-through.

Panel buttons:

* **To move: auto / white / black**: who is to move. In *auto* mode, the app
  uses check status or the highlighted last-move squares. If it can't tell,
  the button turns orange and the status line says so. Click to set it.
* **Bottom: auto / white / black**: which color is at the bottom (for flipped
  boards). Auto works from where the pieces stand. In endgames with few
  pieces, it may say "unsure"; set it here.
* **Copy FEN**: copies the position, for example to paste into lichess.

### When it refuses to answer

It does not guess. You'll see one of these instead:

* *Not sure about N squares: e4, ...*: those squares get a red box on the
  board. This usually means a new piece style, so calibrate it. A mouse
  pointer or an animation over the board can also cause this.
* *Position is not legal: ...*: for example, two white kings, or the side not
  to move is in check. If it says "the side not to move is in check", switch
  **To move**.
* *No chessboard found*: the board is too small (squares under ~14 px),
  covered, or very textured (wood or marble boards).

## Analyze a screenshot file (for testing)

```
python main.py --image shot.png --debug-image out.png
```

This prints the FEN, the board, and the lines. `out.png` shows the detected
grid and the best-move arrow.

## config.json

| Key | Meaning |
|---|---|
| `stockfish_path` | exe or folder |
| `hotkey_*` | e.g. `"F8"`, `"ctrl+shift+F9"`, `"alt+S"` |
| `analysis_depth` / `analysis_max_seconds` | stop at whichever comes first |
| `multipv` | number of lines (1-5) |
| `engine_threads` / `engine_hash_mb` | Stockfish resources |
| `scan_interval_seconds` | auto-scan interval |
| `monitor` | 0 = all monitors, 1 = first, 2 = second... |
| `default_side_to_move` | used when it can't be inferred |
| `uncertainty_ratio` | lower = stricter (0.80 default) |
| `exclude_overlay_from_capture` | `true`: Windows hides the overlay from screenshots. Set to `false` if the app crashes on start |

## How it works

1. **Board detection** (OpenCV): empty squares are flat, single-color squares
   on a regular grid. The app finds them, fits the 8×8 grid, and confirms it
   with a checkerboard color test. A second method finds the board outline and
   its grid lines.
2. **Pieces**: each square is compared with the calibrated piece pictures,
   with the square color removed and small misalignments allowed. Close calls
   are marked uncertain.
3. **Validation**: python-chess checks legality. Castling rights are assumed
   when the king and rook are on their home squares. En passant is not
   detected.
4. **Engine**: Stockfish via UCI (python-chess), MultiPV.
5. **Overlay**: PyQt6. On Windows 10 (2004+) and 11, the overlay windows are
   excluded from screen capture, so they never block the board. On older
   Windows, they hide for about 0.1 s during each capture.

## Tests (optional, for development)

```
pip install -r requirements-dev.txt
python -m pytest tests -q
```

The tests draw fake screenshots with `cairosvg`, which needs the Cairo
library. That's easiest in WSL. The app itself doesn't need it.

## Limitations

* You must calibrate each piece style once. A pretrained model (ONNX
  Runtime does install on Python 3.14) could remove this step; it's not
  included yet.
* Very textured boards (wood or marble photos) and 3D boards aren't
  supported.
* Using this during your own rated online games is cheating and breaks site
  rules. It's meant for videos, books, and study.
