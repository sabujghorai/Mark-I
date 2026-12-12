"""File / folder attachment for the JARVIS window: button, chip and drag-and-drop."""
import threading
from pathlib import Path

from PyQt6.QtCore import QEvent, QObject, QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QCursor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QFileDialog, QHBoxLayout, QLabel, QMenu, QPushButton, QWidget

from ui import C, _RoundButton, _fmt_size, qcol


class _AttachButton(_RoundButton):
    """Paperclip button, the mirror of INTERRUPT."""

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        cx, cy = self.width() / 2, 26.0
        col = qcol(C.PRI)
        p.setBrush(QBrush(qcol(C.PRI, 60 if self._hover else 30)))
        p.setPen(QPen(col, 2))
        p.drawEllipse(QPointF(cx, cy), 18, 18)

        clip = QPainterPath(QPointF(3, -4))
        clip.lineTo(3, 5)
        clip.cubicTo(3, 10, -4, 10, -4, 5)
        clip.lineTo(-4, -6)
        clip.cubicTo(-4, -13, 7, -13, 7, -6)
        clip.lineTo(7, 5)
        p.translate(cx - 1, cy + 1)
        p.rotate(35)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(col, 1.8))
        p.drawPath(clip)
        p.resetTransform()

        p.setFont(QFont("Courier New", 7, QFont.Weight.Bold))
        p.drawText(QRectF(0, 50, self.width(), 16), Qt.AlignmentFlag.AlignCenter, "ATTACH")
        p.end()


class _Attach(QObject):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        bar = win._bottom_bar

        self.button = _AttachButton("attach", bar)
        self.button.setGeometry(bar.width() // 2 + 66, 16, 80, 72)
        self.button.clicked.connect(self._menu)

        # chip above the command box, shows what is attached
        self.chip = QWidget()
        row = QHBoxLayout(self.chip)
        row.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel()
        self.label.setFont(QFont("Courier New", 9, QFont.Weight.Bold))
        self.label.setStyleSheet(
            f"color: {C.PRI}; background: {C.PANEL}; border: 1px solid {C.BORDER}; "
            "border-radius: 8px; padding: 6px 10px;")
        self.label.setMinimumWidth(0)
        row.addWidget(self.label, 1)
        remove = QPushButton("✕")
        remove.setFixedSize(30, 30)
        remove.setCursor(Qt.CursorShape.PointingHandCursor)
        remove.setStyleSheet(
            f"color: {C.RED}; background: {C.PANEL}; border: 1px solid {C.BORDER}; "
            "border-radius: 8px;")
        remove.clicked.connect(self._clear)
        row.addWidget(remove)
        self.chip.hide()
        win._right_panel.layout().insertWidget(2, self.chip)

        # replace the old handler (it could not handle folders)
        win._drop_zone.file_selected.disconnect()
        win._drop_zone.file_selected.connect(self._selected)

        win.setAcceptDrops(True)
        if hasattr(win, "_input"):
            win._input.setAcceptDrops(False)
        win.installEventFilter(self)
        bar.installEventFilter(self)

    def eventFilter(self, obj, e):
        t = e.type()
        if obj is self.win._bottom_bar and t == QEvent.Type.Resize:
            self.button.setGeometry(obj.width() // 2 + 66, 16, 80, 72)
        elif obj is self.win and t in (QEvent.Type.DragEnter, QEvent.Type.Drop):
            urls = e.mimeData().urls()
            path = urls[0].toLocalFile() if urls else ""
            if path and Path(path).exists():
                e.acceptProposedAction()
                if t == QEvent.Type.Drop:
                    self.win._drop_zone._set_file(path)
                return True
        return False

    def _menu(self):
        menu = QMenu(self.win)
        menu.setStyleSheet(
            f"QMenu {{ background: {C.DARK}; color: {C.TEXT}; border: 1px solid {C.BORDER_B}; "
            "font-family: 'Courier New'; }"
            f"QMenu::item:selected {{ background: {C.PRI_GHO}; color: {C.PRI}; }}")
        file_act = menu.addAction("Attach file")
        folder_act = menu.addAction("Attach folder")
        picked = menu.exec(QCursor.pos())
        path = ""
        if picked == file_act:
            path, _ = QFileDialog.getOpenFileName(self.win, "Attach file", str(Path.home()))
        elif picked == folder_act:
            path = QFileDialog.getExistingDirectory(self.win, "Attach folder", str(Path.home()))
        if path:
            self.win._drop_zone._set_file(path)

    def _selected(self, path: str):
        win, p = self.win, Path(path)
        try:
            if p.is_dir():
                kind, size = "folder", f"{sum(1 for _ in p.iterdir())} items"
            else:
                kind, size = p.suffix.lstrip(".") or "file", _fmt_size(p.stat().st_size)
        except OSError as e:
            win._log.append_log(f"ERR: Cannot read {p.name}: {e}")
            self._clear()
            return
        win._current_file = path
        name = p.name if len(p.name) <= 30 else p.name[:27] + "..."
        self.label.setText(f"{name}  ·  {size}")
        self.label.setToolTip(path)
        self.chip.show()
        if win.on_text_command:
            msg = (f"[FILE_UPLOADED] path={path} | name={p.name} | type={kind} | size={size} | "
                   "Reply with one short line saying it is ready. Do not ask a question.")
            threading.Thread(target=win.on_text_command, args=(msg,), daemon=True).start()

    def _clear(self):
        self.win._drop_zone.clear_file()
        self.win._current_file = None
        self.chip.hide()


def add_attach(win):
    win._attach = _Attach(win)