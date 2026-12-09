import math
from bisect import bisect_left
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView, QProgressBar, QTableWidget, QTableWidgetItem, QWidget

from .. import theme
from ..data import hours, list_runs, read_run, smooth
from .common import Page, card, label


def nice_ticks(top: float, n: int = 4) -> list[float]:
    """Round numbers from 0 up to top."""
    raw = top / n
    size = 10.0 ** math.floor(math.log10(raw))
    step = next(m * size for m in (1, 2, 2.5, 5, 10) if m * size >= raw * 0.999)
    return [k * step for k in range(int(top / step + 1e-9) + 1)]


class LossChart(QWidget):
    """One line. Move the mouse over it to read a value."""

    def __init__(self):
        super().__init__()
        self.points: list[tuple[int, float]] = []
        self.hover: float | None = None                  # the step under the mouse
        self.setMinimumHeight(200)
        self.setMouseTracking(True)

    def set_points(self, points):
        if points != self.points:
            self.points = points
            self.update()

    def _area(self) -> QRectF:
        return QRectF(44, 10, max(1, self.width() - 64), max(1, self.height() - 40))

    def _tops(self) -> tuple[float, float]:
        return max(self.points[-1][0], 1), max(y for _, y in self.points) * 1.05 or 1.0

    def nearest(self, step: float) -> int:
        steps = [p[0] for p in self.points]
        i = min(bisect_left(steps, step), len(steps) - 1)
        return i - 1 if i and step - steps[i - 1] < steps[i] - step else i

    def mouseMoveEvent(self, e):
        if len(self.points) > 1:
            a = self._area()
            self.hover = (e.position().x() - a.left()) / a.width() * self._tops()[0]
            self.update()

    def leaveEvent(self, e):
        self.hover = None
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        f = p.font()
        f.setPixelSize(12)
        p.setFont(f)
        muted, a = QColor(theme.MUTED), self._area()
        if len(self.points) < 2:
            p.setPen(muted)
            p.drawText(self.rect(), Qt.AlignCenter, "No readings yet.")
            return
        x1, y1 = self._tops()

        def at(x, y):
            return QPointF(a.left() + a.width() * x / x1, a.bottom() - a.height() * y / y1)
        for y in nice_ticks(y1):
            q = at(0, y)
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.drawLine(QPointF(a.left(), q.y()), QPointF(a.right(), q.y()))
            p.setPen(muted)
            p.drawText(QRectF(0, q.y() - 9, 38, 18), Qt.AlignRight | Qt.AlignVCenter, f"{y:g}")
        for x in nice_ticks(x1, 5):
            p.drawText(QRectF(at(x, 0).x() - 40, a.bottom() + 8, 80, 18), Qt.AlignCenter, f"{x:,.0f}")
        p.setPen(QPen(QColor(theme.RED), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(QPolygonF([at(*pt) for pt in self.points]))
        if self.hover is not None:
            x, y = self.points[self.nearest(self.hover)]
            q = at(x, y)
            p.setPen(QPen(muted, 1))
            p.drawLine(QPointF(q.x(), a.top()), QPointF(q.x(), a.bottom()))
            p.setPen(QPen(QColor(theme.PANEL), 2))
            p.setBrush(QColor(theme.RED))
            p.drawEllipse(q, 5, 5)
            text = f"Step {x:,}   Loss {y:.3f}"
            w = p.fontMetrics().horizontalAdvance(text) + 20
            r = QRectF(q.x() + 10 if q.x() + 10 + w < a.right() else q.x() - 10 - w, a.top(), w, 26)
            p.setPen(QPen(QColor(theme.LINE), 1))
            p.setBrush(QColor(theme.RAISED))
            p.drawRoundedRect(r, 6, 6)
            p.setPen(QColor(theme.TEXT))
            p.drawText(r, Qt.AlignCenter, text)


class TrainingPage(Page):
    TITLE, EVERY = "Training", 10000

    def __init__(self, root: Path):
        super().__init__()
        self.root = root
        row = QHBoxLayout()
        self.runs = QComboBox()
        self.runs.setMinimumWidth(240)
        self.runs.activated.connect(lambda _: self.show_run())
        self.state = label("", "muted")
        row.addWidget(self.runs)
        row.addWidget(self.state)
        row.addStretch()
        self.box.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.box.addWidget(self.bar)
        f, box = card()
        box.addWidget(label("Training loss by step, average of the last 10 readings (lower is better)", "muted"))
        self.chart = LossChart()
        box.addWidget(self.chart, 1)
        self.box.addWidget(f, 3)
        self.table_label = label("Loss on text it never trained on, by kind of text (lower is better)", "muted")
        self.box.addWidget(self.table_label)
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.box.addWidget(self.table, 2)

    def refresh(self):
        names, current = list_runs(self.root), self.runs.currentText()
        if names != [self.runs.itemText(i) for i in range(self.runs.count())]:
            self.runs.clear()
            self.runs.addItems(names)
            if current in names:
                self.runs.setCurrentText(current)
        self.show_run()

    def show_run(self):
        name = self.runs.currentText()
        self.bar.hide()
        if not name:
            self.state.setText("No training runs found.")
            return
        r = read_run(self.root / name)
        bits = [r.state]
        if r.max_steps:
            bits.append(f"step {r.step:,} of {r.max_steps:,}")
            self.bar.setRange(0, r.max_steps)
            self.bar.setValue(r.step)
            self.bar.show()
        if r.eta_hours is not None:
            bits.append(f"about {hours(r.eta_hours)} left")
        self.state.setText("  ·  ".join(bits))
        self.chart.set_points(smooth(r.losses))
        self._show_scores(r.scores[::-1])

    def _show_scores(self, rows: list[dict]):
        self.table.setVisible(bool(rows))
        self.table_label.setVisible(bool(rows))
        cols = [k for k, v in (rows[0].items() if rows else ()) if isinstance(v, (int, float))]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels([c.replace("_", " ").capitalize() for c in cols])
        self.table.setRowCount(len(rows))
        for i, s in enumerate(rows):
            for j, c in enumerate(cols):
                v = s.get(c)
                item = QTableWidgetItem(f"{v:,}" if isinstance(v, int) else f"{v:.3f}" if isinstance(v, float) else "")
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(i, j, item)
