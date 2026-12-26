"""Native camera and action plot widgets."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget

from ..edits import Span

TRACE_COLORS = ("#62c9ff", "#ddab62", "#ae9bfa", "#64dbba", "#fb91a6", "#8ba3ef", "#afd672", "#e88cc2")


class CameraView(QWidget):
    expand = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.image = QImage()
        self.setMinimumSize(100, 102)
        self.title = ""
        self.badge = ""
        self.masked = False
        self.setToolTip("双击放大相机，再次双击或按 Esc 返回")
        self.setAccessibleName("相机画面")

    def set_image(self, image: QImage) -> None:
        self.image = image
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(380, 285)

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101418"))
        if not self.image.isNull():
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            inset_x = (self.width() - size.width()) / 2
            inset_y = (self.height() - size.height()) / 2
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(QRectF(inset_x, inset_y, size.width(), size.height()), self.image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        size = min(self.width() - 12, painter.fontMetrics().horizontalAdvance(self.title) + 28)
        painter.setBrush(QColor("#da101821"))
        painter.drawRoundedRect(QRectF(7, 7, size, 23), 5, 5)
        painter.setBrush(QColor("#66ddbd"))
        painter.drawEllipse(QPointF(18, 18.5), 3, 3)
        painter.setPen(QColor("#f5f7ff"))
        painter.drawText(QRectF(26, 7, size - 18, 23), Qt.AlignmentFlag.AlignVCenter, self.title)
        if self.badge:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#E8201E26"))
            width = painter.fontMetrics().horizontalAdvance(self.badge) + 20
            painter.drawRoundedRect(QRectF(self.width() - width - 7, self.height() - 32, width, 24), 5, 5)
            painter.setPen(QColor("#FACD8B"))
            painter.drawText(
                QRectF(self.width() - width - 7, self.height() - 32, width, 24),
                Qt.AlignmentFlag.AlignCenter,
                self.badge,
            )
        if self.masked:
            painter.setPen(QColor("#FACD8B"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "此帧已按记录置黑")
        painter.end()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.expand.emit(self)


class ActionPlot(QWidget):
    frame_clicked = Signal(int)
    range_selected = Signal(int, int)
    label_clicked = Signal(int)
    boundary_changed = Signal(int, int, int)

    def __init__(self) -> None:
        super().__init__()
        self.values = np.empty((0, 0))
        self.fps = 1
        self.frame: int | None = None
        self.enabled: set[int] = set()
        self.selection: Span | None = None
        self.cuts: tuple[Span, ...] = ()
        self.setMinimumHeight(124)
        self.labels: list[dict] = []
        self._drag = None
        self._hover = None
        self.setMouseTracking(True)
        self.setToolTip("点击定位，拖动选择范围。拖动草稿标签左右边界可调整起止帧。")
        self.setAccessibleName("动作曲线")
        self._geometry: tuple[int, int] | None = None
        self._paths: list[tuple[int, QPainterPath]] = []
        self._limits = (-1.0, 1.0)

    def set_data(self, values: np.ndarray, fps: int) -> None:
        self.values, self.fps = values, fps
        self.enabled = set(range(values.shape[1]))
        self.selection, self.cuts, self.frame = None, (), None
        self.labels = []
        self._drag = None
        self._geometry = None
        self.update()

    def set_channel(self, index: int, visible: bool) -> None:
        if visible:
            self.enabled.add(index)
        else:
            self.enabled.discard(index)
        self._geometry = None
        self.update()

    def _bounds(self) -> QRectF:
        return QRectF(50, 45, max(self.width() - 80, 1), max(self.height() - 71, 1))

    def _x(self, frame: float, bounds: QRectF) -> float:
        return bounds.left() + bounds.width() * frame / max(len(self.values) - 1, 1)

    def _traces(self, bounds: QRectF) -> None:
        indices = sorted(self.enabled)
        selected = self.values[:, indices]
        finite = selected[np.isfinite(selected)]
        low, high = (float(finite.min()), float(finite.max())) if finite.size else (-1.0, 1.0)
        margin = max((high - low) * 0.07, 0.05)
        low, high = low - margin, high + margin
        self._limits = (low, high)
        self._paths = []
        for channel in indices:
            path = QPainterPath()
            connected = False
            for frame, value in enumerate(self.values[:, channel]):
                if not np.isfinite(value):
                    connected = False
                    continue
                x = self._x(frame, bounds)
                y = bounds.bottom() - bounds.height() * (float(value) - low) / (high - low)
                if connected:
                    path.lineTo(x, y)
                else:
                    path.moveTo(x, y)
                connected = True
            self._paths.append((channel, path))

    def _band(self, painter: QPainter, bounds: QRectF, span: Span, color: str) -> None:
        start = max(bounds.left(), self._x(span.start - 0.5, bounds))
        end = min(bounds.right(), self._x(span.end - 0.5, bounds))
        painter.fillRect(QRectF(start, bounds.top(), max(2.0, end - start), bounds.height()), QColor(color))

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#151D28"))
        if not len(self.values):
            painter.end()
            return
        bounds = self._bounds()
        geometry = (self.width(), self.height())
        if geometry != self._geometry:
            self._traces(bounds)
            self._geometry = geometry
        if self.selection:
            self._band(painter, bounds, self.selection, "#20413F")
        for cut in self.cuts:
            self._band(painter, bounds, cut, "#61343c")
        self._tracks(painter, bounds)
        low, high = self._limits
        for tick in range(5):
            y = bounds.bottom() - tick / 4 * bounds.height()
            painter.setPen(QColor("#2b3749"))
            painter.drawLine(QLineF(bounds.left(), y, bounds.right(), y))
            painter.setPen(QColor("#a9b5c1"))
            painter.drawText(
                QRectF(0, y - 8, 51, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{low + (high - low) * tick / 4:.1f}",
            )
            frame = (len(self.values) - 1) * tick / 4
            x = self._x(frame, bounds)
            painter.setPen(QColor("#29323b"))
            painter.drawLine(QLineF(x, bounds.top(), x, bounds.bottom()))
            painter.setPen(QColor("#a9b5c1"))
            painter.drawText(
                QRectF(x - 27, bounds.bottom() + 5, 54, 18),
                Qt.AlignmentFlag.AlignHCenter,
                f"{frame / self.fps:.2f}s",
            )
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for channel, path in self._paths:
            painter.setPen(QPen(QColor(TRACE_COLORS[channel % len(TRACE_COLORS)]), 1.6))
            painter.drawPath(path)
        if self.frame is not None:
            x = self._x(self.frame, bounds)
            painter.setPen(QPen(QColor("#eff7ff"), 1.4))
            painter.drawLine(QLineF(x, 37, x, bounds.bottom()))
            for channel in sorted(self.enabled):
                value = self.values[self.frame, channel]
                if np.isfinite(value):
                    y = bounds.bottom() - bounds.height() * (value - low) / (high - low)
                    painter.setPen(QPen(QColor("#111A26"), 1))
                    painter.setBrush(QColor(TRACE_COLORS[channel % len(TRACE_COLORS)]))
                    painter.drawEllipse(QPointF(x, y), 3.3, 3.3)
        painter.end()

    def _label_rect(self, row: dict) -> QRectF:
        bounds = self._bounds()
        start = max(bounds.left(), self._x(row["start"] - 0.5, bounds))
        end = min(bounds.right(), self._x(row["end"] - 0.5, bounds))
        return QRectF(
            start,
            1 if row["kind"] == "subtask" else 23,
            max(end - start, 4),
            20 if row["kind"] == "subtask" else 10,
        )

    def _tracks(self, painter: QPainter, bounds: QRectF) -> None:
        painter.setPen(QColor("#a5b6c8"))
        painter.drawText(QRectF(0, 0, 45, 21), Qt.AlignmentFlag.AlignCenter, "标签")
        painter.drawText(QRectF(0, 22, 45, 19), Qt.AlignmentFlag.AlignCenter, "编辑")
        for y, h in ((1, 20), (23, 10), (35, 5)):
            painter.fillRect(QRectF(bounds.left(), y, bounds.width(), h), QColor("#212d3d"))
        for i, row in enumerate(self.labels):
            rect = self._label_rect(row)
            color, fg = (
                ("#465369", "#c1cfdd")
                if row.get("edit") is None
                else (
                    ("#f7b858", "#301e02")
                    if row["kind"] == "note"
                    else ("#fb809a", "#311d20")
                    if row["kind"] == "event"
                    else [("#234169", "#c1dcff"), ("#1e534a", "#a7ffe2"), ("#3b315c", "#cfbeff")][i % 3]
                )
            )
            painter.fillRect(rect, QColor(color))
            if rect.width() > 25 and row["kind"] == "subtask":
                painter.setPen(QColor(fg))
                painter.drawText(
                    rect,
                    Qt.AlignmentFlag.AlignCenter,
                    painter.fontMetrics().elidedText(
                        row["text"], Qt.TextElideMode.ElideRight, int(rect.width() - 4)
                    ),
                )
            if row.get("edit") is not None and row["kind"] != "event":
                for edge in (rect.left(), rect.right()):
                    painter.setPen(QPen(QColor(fg), 1.4))
                    painter.drawLine(QLineF(edge, rect.top() + 2, edge, rect.bottom() - 2))
        for cut in self.cuts:
            self._band(painter, QRectF(bounds.left(), 35, bounds.width(), 5), cut, "#fb8999")

    def _at(self, event: QMouseEvent) -> int:
        bounds = self._bounds()
        fraction = (event.position().x() - bounds.left()) / bounds.width()
        return round(max(len(self.values) - 1, 0) * max(0.0, min(fraction, 1.0)))

    def _hit(self, event: QMouseEvent) -> tuple[int, int] | None:
        for i in range(len(self.labels) - 1, -1, -1):
            row = self.labels[i]
            rect = self._label_rect(row)
            if rect.adjusted(-2, 0, 2, 0).contains(event.position()):
                x = event.position().x()
                if row.get("edit") is not None and row["kind"] != "event":
                    if abs(rect.left() - x) < 5 or abs(rect.right() - x) < 5:
                        return i, -1 if x < rect.center().x() else 1
                return i, 0
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and len(self.values):
            self._drag = (self._at(event), self._hit(event))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        hit = self._hit(event)
        if not self._drag:
            self.setCursor(
                Qt.CursorShape.SizeHorCursor if hit and hit[1] else Qt.CursorShape.PointingHandCursor
            )
            self.setToolTip(self.labels[hit[0]]["text"] if hit else "点击定位，拖动选区，拖标签边界调整范围")
        elif len(self.values):
            a, pending = self._drag
            b = self._at(event)
            self._hover = self.selection if self._hover is None else self._hover
            if pending and pending[1]:
                row = self.labels[pending[0]]
                a = row["end"] - 1 if pending[1] < 0 else row["start"]
            self.selection = Span(min(a, b), max(a, b) + 1)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if not self._drag or event.button() != Qt.MouseButton.LeftButton:
            return
        a, hit = self._drag
        self._drag = None
        if self._hover is not None:
            self.selection, self._hover = self._hover, None
            self.update()
        b = self._at(event)
        if hit:
            i, edge = hit
            if edge and a != b:
                row = self.labels[i]
                first, last = row["start"], row["end"] - 1
                self.boundary_changed.emit(
                    row["edit"], min(b, last) if edge < 0 else first, max(b, first) if edge > 0 else last
                )
            else:
                self.label_clicked.emit(i)
        elif a == b:
            self.frame_clicked.emit(a)
        else:
            self.range_selected.emit(min(a, b), max(a, b))
