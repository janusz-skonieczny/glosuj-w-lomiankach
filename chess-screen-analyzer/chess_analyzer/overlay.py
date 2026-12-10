"""Always-on-top overlay: a small draggable info panel + a click-through arrow layer."""
from __future__ import annotations

import sys
import threading
import time

import chess
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QGuiApplication, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
                             QWidget)

from .config import save_config
from .hotkeys_win import HotkeyThread, exclude_from_capture
from .pipeline import ScanResult, Scanner, grab_screen
from .recognize import CalibrationError

ACCENT = QColor(255, 150, 30)
PANEL_CSS = """
QWidget#card { background: rgba(24, 26, 30, %d); border-radius: 10px; border: 1px solid rgba(255,255,255,40); }
QLabel { color: #e8e8e8; background: transparent; }
QLabel#best { font-size: 20px; font-weight: 600; color: #ffb347; }
QLabel#eval { font-size: 20px; font-weight: 600; }
QLabel#lines { font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 11px; color: #cfcfcf; }
QLabel#status { font-size: 11px; color: #aaaaaa; }
QLabel#fen { font-family: Consolas, 'DejaVu Sans Mono', monospace; font-size: 10px; color: #888888; }
QPushButton { color: #e8e8e8; background: rgba(255,255,255,22); border: 1px solid rgba(255,255,255,40);
              border-radius: 5px; padding: 3px 7px; font-size: 11px; }
QPushButton:hover { background: rgba(255,255,255,45); }
QPushButton[warn="true"] { background: rgba(255,150,30,120); border-color: #ffb347; }
QPushButton[on="true"] { background: rgba(80,170,90,140); }
"""


# --------------------------------------------------------------------------
# Screen coordinate mapping (mss uses physical pixels, Qt uses scaled ones)
# --------------------------------------------------------------------------
def _mss_monitors() -> list[dict]:
    import mss
    with (getattr(mss, "MSS", None) or mss.mss)() as sct:
        return [dict(m) for m in sct.monitors[1:]]


def physical_to_logical(px: float, py: float):
    """Return (QScreen, local logical point) for a physical screen pixel."""
    screens = sorted(QGuiApplication.screens(), key=lambda s: (s.geometry().x(), s.geometry().y()))
    try:
        mons = sorted(_mss_monitors(), key=lambda m: (m["left"], m["top"]))
    except Exception:
        mons = []
    if len(mons) == len(screens) and mons:
        for mon, scr in zip(mons, screens):
            if mon["left"] <= px < mon["left"] + mon["width"] and mon["top"] <= py < mon["top"] + mon["height"]:
                dpr = scr.devicePixelRatio()
                return scr, QPointF((px - mon["left"]) / dpr, (py - mon["top"]) / dpr)
    scr = QGuiApplication.primaryScreen()
    dpr = scr.devicePixelRatio()
    g = scr.geometry()
    return scr, QPointF(px / dpr - g.x(), py / dpr - g.y())


# --------------------------------------------------------------------------
# Arrow layer
# --------------------------------------------------------------------------
class ArrowLayer(QWidget):
    """Full-screen, transparent, click-through window that draws on the board."""

    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.board_rect: QRectF | None = None
        self.arrows: list[tuple[QPointF, QPointF, QColor]] = []
        self.marks: list[QRectF] = []

    def set_drawing(self, result: ScanResult | None, show_arrow: bool) -> None:
        self.board_rect, self.arrows, self.marks = None, [], []
        if not result or not result.region:
            self.update()
            return
        r, mon = result.region, result.monitor
        ox, oy = mon.get("left", 0), mon.get("top", 0)
        scr, tl = physical_to_logical(ox + r.x, oy + r.y)
        dpr = scr.devicePixelRatio()
        cell = r.cell / dpr
        if self.screen() is not scr or self.geometry() != scr.geometry():
            self.setGeometry(scr.geometry())
        self.board_rect = QRectF(tl.x(), tl.y(), cell * 8, cell * 8)
        pos = result.position
        white_bottom = pos.white_bottom if pos else True

        def cell_rect(sq: int) -> QRectF:
            f, rk = chess.square_file(sq), chess.square_rank(sq)
            col, row = (f, 7 - rk) if white_bottom else (7 - f, rk)
            return QRectF(tl.x() + col * cell, tl.y() + row * cell, cell, cell)

        if result.status == "uncertain" and pos:
            self.marks = [cell_rect(chess.parse_square(s)) for s in pos.uncertain_squares]
        elif show_arrow and result.analysis and result.analysis.lines:
            colors = [QColor(255, 150, 30, 210), QColor(80, 160, 255, 150), QColor(160, 160, 160, 120)]
            for ln, col in list(zip(result.analysis.lines, colors))[:2][::-1]:
                a = cell_rect(ln.move.from_square).center()
                b = cell_rect(ln.move.to_square).center()
                self.arrows.append((a, b, col))
        self.update()

    def paintEvent(self, _):
        if not self.board_rect:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cell = self.board_rect.width() / 8
        p.setPen(QPen(QColor(255, 150, 30, 110), 2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(self.board_rect)
        p.setPen(QPen(QColor(230, 40, 40, 220), 3))
        for m in self.marks:
            p.drawRect(m.adjusted(3, 3, -3, -3))
        for a, b, col in self.arrows:
            self._arrow(p, a, b, col, cell)
        p.end()

    @staticmethod
    def _arrow(p: QPainter, a: QPointF, b: QPointF, col: QColor, cell: float) -> None:
        dx, dy = b.x() - a.x(), b.y() - a.y()
        length = max(1.0, (dx * dx + dy * dy) ** 0.5)
        ux, uy = dx / length, dy / length
        width = cell * 0.18
        head = cell * 0.42
        tip = QPointF(b.x() - ux * cell * 0.1, b.y() - uy * cell * 0.1)
        base = QPointF(tip.x() - ux * head, tip.y() - uy * head)
        nx, ny = -uy, ux
        path = QPainterPath()
        path.addPolygon(QPolygonF([
            QPointF(a.x() + nx * width / 2, a.y() + ny * width / 2),
            QPointF(base.x() + nx * width / 2, base.y() + ny * width / 2),
            QPointF(base.x() + nx * head * 0.55, base.y() + ny * head * 0.55),
            tip,
            QPointF(base.x() - nx * head * 0.55, base.y() - ny * head * 0.55),
            QPointF(base.x() - nx * width / 2, base.y() - ny * width / 2),
            QPointF(a.x() - nx * width / 2, a.y() - ny * width / 2),
        ]))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(col)
        p.drawPath(path)


# --------------------------------------------------------------------------
# Info panel
# --------------------------------------------------------------------------
CYCLE = ["auto", "white", "black"]


class Panel(QWidget):
    scan_done = pyqtSignal(object)
    captured = pyqtSignal()
    message = pyqtSignal(str)
    hotkey = pyqtSignal(str)      # emitted from the hotkey thread, handled on the Qt thread

    def __init__(self, cfg: dict, scanner: Scanner, arrow: ArrowLayer):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool)
        self.hotkeys: HotkeyThread | None = None
        self._capture_checked = False
        self.cfg, self.scanner, self.arrow = cfg, scanner, arrow
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("Chess Screen Analyzer")
        self.side = "auto"
        self.orientation = "auto"
        self.busy = False
        self.hidden_by_user = False
        self.capture_safe = False      # True when Windows hides our windows from screenshots
        self._drag: QPoint | None = None
        self.last: ScanResult | None = None

        self.setStyleSheet(PANEL_CSS % int(255 * cfg.get("panel_opacity", 0.88)))
        card = QWidget(self)
        card.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(card)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 8, 12, 10)
        lay.setSpacing(4)

        top = QHBoxLayout()
        title = QLabel("♞ Chess Analyzer")
        title.setFont(QFont(title.font().family(), 9))
        top.addWidget(title)
        top.addStretch()
        close = QPushButton("✕")
        close.setFixedWidth(26)
        close.setToolTip("Quit")
        close.clicked.connect(self.quit)
        top.addWidget(close)
        lay.addLayout(top)

        row = QHBoxLayout()
        self.best = QLabel("—")
        self.best.setObjectName("best")
        self.eval = QLabel("")
        self.eval.setObjectName("eval")
        row.addWidget(self.best)
        row.addStretch()
        row.addWidget(self.eval)
        lay.addLayout(row)

        self.lines = QLabel("")
        self.lines.setObjectName("lines")
        self.lines.setWordWrap(True)
        lay.addWidget(self.lines)
        self.status = QLabel("Press F8 to scan the screen.")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.fen = QLabel("")
        self.fen.setObjectName("fen")
        self.fen.setWordWrap(True)
        self.fen.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.fen)

        btns = QHBoxLayout()
        btns.setSpacing(4)
        self.b_scan = self._button("Scan", self.request_scan, f"Scan now ({cfg['hotkey_scan']})")
        self.b_auto = self._button("Auto: off", self.toggle_auto,
                                   f"Scan every {cfg['scan_interval_seconds']} s ({cfg['hotkey_toggle_auto']})")
        self.b_side = self._button("To move: auto", self.cycle_side, "Who is to move")
        self.b_orient = self._button("Bottom: auto", self.cycle_orientation, "Which color is at the bottom")
        self.b_cal = self._button("Calibrate", self.request_calibrate,
                                  "Save piece pictures - board must show the starting position "
                                  f"({cfg['hotkey_calibrate']})")
        self.b_copy = self._button("Copy FEN", self.copy_fen, "Copy FEN to clipboard")
        for b in (self.b_scan, self.b_auto, self.b_side, self.b_orient, self.b_cal, self.b_copy):
            btns.addWidget(b)
        lay.addLayout(btns)

        self.setMinimumWidth(470)
        self.move(cfg.get("panel_x", 40), cfg.get("panel_y", 40))

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.request_scan)
        self.scan_done.connect(self.show_result)
        self.captured.connect(self._restore_after_capture)
        self.message.connect(self.status.setText)

        # Hotkeys run on their own thread; each press is passed here as a signal.
        self._hotkey_actions = {"scan": self.request_scan, "auto": self.toggle_auto,
                                "hide": self.toggle_hidden, "quit": self.quit,
                                "calibrate": self.request_calibrate}
        self.hotkey.connect(lambda name: self._hotkey_actions[name]())
        bindings = [(cfg.get(key, ""), (lambda n=name: self.hotkey.emit(n)))
                    for key, name in (("hotkey_scan", "scan"), ("hotkey_toggle_auto", "auto"),
                                      ("hotkey_hide", "hide"), ("hotkey_quit", "quit"),
                                      ("hotkey_calibrate", "calibrate"))]
        self.hotkeys = HotkeyThread(bindings)
        self.hotkeys.start()
        notes = []
        if not self.hotkeys.available:
            notes.append("Global hotkeys work on Windows only; use the buttons.")
        notes += self.hotkeys.errors
        if not scanner.sets:
            notes.append("First time? Open a board at the starting position and click Calibrate.")
        if notes:
            self.status.setText(" ".join(notes))

    def _button(self, text, fn, tip) -> QPushButton:
        b = QPushButton(text)
        b.setToolTip(tip)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.clicked.connect(fn)
        return b

    @staticmethod
    def _set_prop(btn: QPushButton, name: str, value: bool) -> None:
        btn.setProperty(name, "true" if value else "false")
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def showEvent(self, e):
        super().showEvent(e)
        if not self._capture_checked:
            self._capture_checked = True
            # Run once the windows exist on screen (after the event loop has started).
            QTimer.singleShot(200, self._exclude_from_capture)

    def _exclude_from_capture(self):
        if not self.cfg.get("exclude_overlay_from_capture", True):
            return
        ok1 = exclude_from_capture(int(self.winId()))
        ok2 = exclude_from_capture(int(self.arrow.winId()))
        self.capture_safe = ok1 and ok2

    # ---- dragging ----------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag = e.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            self.move(e.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            self.cfg["panel_x"], self.cfg["panel_y"] = self.x(), self.y()
            save_config(self.cfg)

    # ---- actions -----------------------------------------------------------
    def toggle_auto(self):
        if self.timer.isActive():
            self.timer.stop()
            self.b_auto.setText("Auto: off")
            self._set_prop(self.b_auto, "on", False)
        else:
            self.timer.start(int(float(self.cfg["scan_interval_seconds"]) * 1000))
            self.b_auto.setText("Auto: on")
            self._set_prop(self.b_auto, "on", True)
            self.request_scan()

    def cycle_side(self):
        self.side = CYCLE[(CYCLE.index(self.side) + 1) % 3]
        self.b_side.setText(f"To move: {self.side}")
        self._set_prop(self.b_side, "warn", False)
        self.scanner._last_key = ""
        self.request_scan()

    def cycle_orientation(self):
        self.orientation = CYCLE[(CYCLE.index(self.orientation) + 1) % 3]
        self.b_orient.setText(f"Bottom: {self.orientation}")
        self.scanner._last_key = ""
        self.request_scan()

    def copy_fen(self):
        if self.last and self.last.fen:
            QGuiApplication.clipboard().setText(self.last.fen)
            self.status.setText("FEN copied.")

    def toggle_hidden(self):
        self.hidden_by_user = not self.hidden_by_user
        for w in (self, self.arrow):
            w.setVisible(not self.hidden_by_user)

    def quit(self):
        self.timer.stop()
        if self.hotkeys:
            self.hotkeys.stop()
        self.scanner.close()
        QApplication.quit()

    # ---- scanning ----------------------------------------------------------
    def _hide_for_capture(self) -> bool:
        """If Windows cannot hide us from screenshots, hide briefly while capturing."""
        if self.capture_safe or self.hidden_by_user:
            return False
        self.arrow.hide()
        self.hide()
        return True

    def _restore_after_capture(self):
        if not self.hidden_by_user:
            self.show()
            self.arrow.show()

    def request_scan(self):
        if self.busy:
            return
        self.busy = True
        delay = 120 if self._hide_for_capture() else 0
        QTimer.singleShot(delay, lambda: threading.Thread(target=self._scan_worker, daemon=True).start())

    def _scan_worker(self):
        try:
            img, mon = grab_screen(self.cfg.get("monitor", 0))
            self.captured.emit()
            res = self.scanner.scan_image(img, self.orientation, self.side, monitor=mon)
        except Exception as e:
            self.captured.emit()
            res = ScanResult("error", f"{type(e).__name__}: {e}")
        self.scan_done.emit(res)

    def request_calibrate(self):
        if self.busy:
            return
        self.busy = True
        self.arrow.set_drawing(None, False)
        self.status.setText("Calibrating in 2 s - make sure the board shows the STARTING position...")

        def work():
            time.sleep(2)
            try:
                img, _ = grab_screen(self.cfg.get("monitor", 0))
                msg = self.scanner.calibrate_image(img, time.strftime("pieces_%Y%m%d_%H%M%S"))
            except CalibrationError as e:
                msg = f"Calibration failed: {e}"
            except Exception as e:
                msg = f"Calibration failed: {type(e).__name__}: {e}"
            print(f"[calibrate] {msg}", flush=True)
            self.message.emit(msg)
            self.busy = False
        threading.Thread(target=work, daemon=True).start()

    def show_result(self, res: ScanResult):
        self.busy = False
        if not res.unchanged:
            print(f"[scan] {res.status}: {res.message or res.fen}", flush=True)
        if res.unchanged and res is self.last:
            return
        self.last = res
        pos = res.position
        self.fen.setText(res.fen)
        self.best.setText("—")
        self.eval.setText("")
        self.lines.setText("")
        if res.analysis and res.analysis.best and pos:
            b = pos.board
            best = res.analysis.best
            self.best.setText(f"{'White' if b.turn else 'Black'}: {b.san(best.move)}")
            self.eval.setText(best.score_text)
            self.lines.setText("\n".join(f"{i}. {ln.score_text:>6}  {ln.san_line}"
                                         for i, ln in enumerate(res.analysis.lines, 1)))
        info = []
        if res.message:
            info.append(res.message)
        if pos:
            info.append(f"{pos.side_note}; {pos.orientation_note}.")
            self._set_prop(self.b_side, "warn", not pos.side_known)
        if res.analysis:
            info.append(f"Depth {res.analysis.depth}.")
        self.status.setText(" ".join(info) or res.status)
        self.arrow.set_drawing(res, self.cfg.get("show_arrow", True))
        self.adjustSize()


def run_overlay(cfg: dict) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    scanner = Scanner(cfg)
    arrow = ArrowLayer()
    panel = Panel(cfg, scanner, arrow)
    arrow.setGeometry(QGuiApplication.primaryScreen().geometry())
    arrow.show()
    panel.adjustSize()
    # If the saved position is off every screen (e.g. a monitor was unplugged),
    # put the panel back in the top-left corner of the main screen.
    if not any(sc.availableGeometry().contains(panel.pos()) for sc in QGuiApplication.screens()):
        g = QGuiApplication.primaryScreen().availableGeometry()
        panel.move(g.x() + 40, g.y() + 40)
    panel.show()
    panel.raise_()
    print("Chess Analyzer is running.")
    print(f"  Panel: top-left of the screen at ({panel.x()}, {panel.y()}), size {panel.width()}x{panel.height()}.")
    hk = panel.hotkeys
    if hk and hk.available:
        print(f"  Hotkeys: scan {cfg['hotkey_scan']}, auto {cfg['hotkey_toggle_auto']}, "
              f"hide {cfg['hotkey_hide']}, quit {cfg['hotkey_quit']}.")
        for err in hk.errors:
            print(f"  Hotkey problem: {err}")
    else:
        print("  Global hotkeys are not available here; use the panel buttons.")
    print(f"  Piece pictures loaded: {len(scanner.sets)}"
          + ("" if scanner.sets else " (open a starting position and click Calibrate)"))
    print("  Keep this window open. Close the app with the X on the panel or "
          f"{cfg['hotkey_quit']}.")
    sys.stdout.flush()
    if cfg.get("auto_scan_on_start"):
        panel.toggle_auto()
    # Start the engine in the background so the first scan is fast.
    threading.Thread(target=scanner.ensure_engine, daemon=True).start()
    return app.exec()
