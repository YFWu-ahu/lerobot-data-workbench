"""Native dialogs for distributing and collecting review datasets."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..lineage import episode_ranges
from ..quality import Limits
from ..returns import Receipt, inspect_receipt, preflight
from ..review import DEFAULT_LABELS, library_file, validate_library, write_new_json


class Destination(QWidget):
    def __init__(self, name: str, folder: str) -> None:
        super().__init__()
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.name = QLineEdit(name)
        self.name.setMaxLength(80)
        self.folder = QLineEdit(folder)
        self.folder.setReadOnly(True)
        directory = QHBoxLayout()
        directory.addWidget(self.folder, 1)
        browse = QPushButton("选择…")
        browse.clicked.connect(self._choose)
        directory.addWidget(browse)
        layout.addRow("导出名称", self.name)
        layout.addRow("导出位置", directory)

    def _choose(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "选择导出位置", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def value(self) -> tuple[Path, str]:
        return Path(self.folder.text()), self.name.text().strip()


def _controls(dialog: QDialog, action: str) -> QDialogButtonBox:
    controls = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    controls.button(QDialogButtonBox.StandardButton.Ok).setText(action)
    controls.button(QDialogButtonBox.StandardButton.Ok).setProperty("kind", "primary")
    controls.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
    controls.accepted.connect(dialog.accept)
    controls.rejected.connect(dialog.reject)
    return controls


class SplitDialog(QDialog):
    def __init__(self, parent: QWidget, indices: tuple[int, ...], name: str, folder: str) -> None:
        super().__init__(parent)
        self.indices = indices
        self.groups: list[tuple[int, ...]] = []
        self.setWindowTitle("拆分分卷")
        self.setMinimumWidth(550)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("每份含相机、动作和当前草稿。轻量回收前请保留原工作区与分发时的草稿。"))
        self.mode = QComboBox()
        self.mode.addItems(["按每份条数", "指定 episode 范围"])
        self.count = QSpinBox()
        self.count.setRange(1, len(indices))
        self.count.setValue(min(31, len(indices)))
        self.count.setSuffix(" 条 episode / 份")
        self.ranges = QPlainTextEdit()
        self.ranges.setPlaceholderText("例如 0-30, 31-69，也可以每行一个范围")
        self.ranges.setMaximumHeight(100)
        preview = QStackedWidget()
        count_page = QWidget()
        row = QVBoxLayout(count_page)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.count)
        row.addStretch()
        preview.addWidget(count_page)
        preview.addWidget(self.ranges)
        self.mode.currentIndexChanged.connect(preview.setCurrentIndex)
        self.mode.currentIndexChanged.connect(self._update)
        self.count.valueChanged.connect(self._update)
        self.ranges.textChanged.connect(self._update)
        layout.addWidget(self.mode)
        layout.addWidget(preview)
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        layout.addWidget(self.preview)
        self.destination = Destination(name, folder)
        layout.addWidget(self.destination)
        self.buttons = _controls(self, "开始拆分")
        layout.addWidget(self.buttons)
        self.destination.name.textChanged.connect(self._update)
        self._update()

    def _update(self, *_args) -> None:
        try:
            if self.mode.currentIndex() == 0:
                count = self.count.value()
                self.groups = [
                    self.indices[start : start + count] for start in range(0, len(self.indices), count)
                ]
            else:
                self.groups = episode_ranges(self.indices, self.ranges.toPlainText())
            selected = sum(len(group) for group in self.groups)
            ranges = "、".join(f"{group[0]}–{group[-1]}" for group in self.groups[:5])
            if len(self.groups) > 5:
                ranges += "…"
            self.preview.setText(
                f"{len(self.groups)} 份 · 已选 {selected}/{len(self.indices)} 条 · {ranges}（含首尾）"
            )
        except ValueError as error:
            self.groups = []
            self.preview.setText(str(error))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            bool(self.groups and self.destination.name.text().strip())
        )


class CoverageBar(QWidget):
    """Project received spans onto a common original-frame axis."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(35)
        self.segments: list[tuple[float, float, int, str]] = []
        self.setToolTip("按原始帧数等比例展示。青色已收到，橙色重叠，灰色尚缺。")

    def display(self, receipts: list[Receipt]) -> None:
        self.segments.clear()
        self.setVisible(bool(receipts))
        if not receipts:
            return
        origin = receipts[0].lineage.origin
        boundaries = {0: 0, origin.frames: 0}
        for part in receipts:
            if part.lineage.origin != origin:
                self.hide()
                return
            for span in part.lineage.coverage:
                boundaries[span.start] = boundaries.get(span.start, 0) + 1
                boundaries[span.end] = boundaries.get(span.end, 0) - 1
        count = 0
        start = 0
        for end, change in sorted(boundaries.items()):
            if end > start:
                name = f"{origin.episode_at(start):03}–{origin.episode_at(end - 1):03}"
                self.segments.append((start / origin.frames, end / origin.frames, min(2, count), name))
            start = end
            count += change
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for a, b, n, name in self.segments:
            rect = QRectF(a * self.width(), 3, max(1, (b - a) * self.width() - 2), 28)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(("#263344", "#1d4746", "#493a30")[n]))
            painter.drawRoundedRect(rect, 5, 5)
            if rect.width() > 70:
                painter.setPen(QColor(("#adbed4", "#83f4d5", "#ffc476")[n]))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, name)
        painter.end()


class MergeDialog(QDialog):
    def __init__(self, parent: QWidget, name: str, folder: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("合并分卷  ·  回收检查")
        self.resize(815, 505)
        self.receipts: list[Receipt] = []
        layout = QVBoxLayout(self)
        self.mode = QComboBox()
        self.mode.addItems(
            ["完整分卷   ·   选择回收的数据集目录", "轻量回传   ·   对当前源数据集应用回传文件"]
        )
        layout.addWidget(self.mode)
        self.help = QLabel()
        self.help.setWordWrap(True)
        layout.addWidget(self.help)
        self.coverage = CoverageBar()
        layout.addWidget(self.coverage)
        row = QHBoxLayout()
        for title, slot in (
            ("添加…", self._add_part),
            ("从上级目录批量添加…", self._add_batch),
            ("移除选中", self._remove),
        ):
            button = QPushButton(title)
            button.clicked.connect(slot)
            row.addWidget(button)
        row.addStretch()
        layout.addLayout(row)
        self.parts = QTableWidget(0, 5)
        self.parts.setHorizontalHeaderLabels(["文件名", "原始 Episode", "保留帧", "已检查", "范围检查"])
        self.parts.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.parts.verticalHeader().hide()
        self.parts.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.parts.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.parts.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        layout.addWidget(self.parts, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.partial = QCheckBox("允许部分合并，保留未收到的原始范围记录")
        layout.addWidget(self.partial)
        self.destination = Destination(name, folder)
        layout.addWidget(self.destination)
        self.buttons = _controls(self, "开始合并")
        layout.addWidget(self.buttons)
        self.mode.currentIndexChanged.connect(self._reset)
        self.destination.name.textChanged.connect(self._update)
        self.partial.toggled.connect(self._update)
        self._reset()

    @property
    def lightweight(self) -> bool:
        return self.mode.currentIndex() == 1

    def _reset(self) -> None:
        self.receipts.clear()
        self.help.setText(
            "先打开分发时的原始数据集。保留原草稿，按原始顺序生成新训练集。"
            if self.lightweight
            else "按原始 Episode 和帧号合并。悬停可查看完整路径与范围。请核对所选版本。"
        )
        self._update()

    def paths(self) -> list[Path]:
        return [r.path for r in self.receipts]

    def _append(self, path: Path, *, refresh: bool = True) -> None:
        path = path.resolve()
        if path in self.paths():
            self.message.setText("此项已经添加。")
            return
        try:
            receipt = inspect_receipt(path)
            if (receipt.patch is not None) != self.lightweight:
                raise ValueError("请检查回传模式。")
            self.receipts.append(receipt)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
            QMessageBox.warning(self, "无法识别回传", f"{path.name}   {exc}")
        if refresh:
            self._update()

    def _add_part(self) -> None:
        if self.lightweight:
            selected = QFileDialog.getOpenFileNames(
                self, "选择回传文件", "", "回传文件 (*.lrreview.json *.json)"
            )[0]
            for path in selected:
                self._append(Path(path), refresh=False)
            self._update()
        else:
            selected = QFileDialog.getExistingDirectory(self, "选择完整分卷")
            if selected:
                self._append(Path(selected))

    def _add_batch(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "选择包含分卷或回传文件的上级目录")
        if selected:
            try:
                for p in sorted(Path(selected).iterdir()):
                    if (
                        p.name.endswith(".lrreview.json")
                        if self.lightweight
                        else (p / "meta/info.json").is_file()
                    ):
                        self._append(p, refresh=False)
                self._update()
            except OSError as exc:
                self.message.setText(str(exc))

    def _remove(self) -> None:
        if self.parts.currentRow() >= 0:
            self.receipts.pop(self.parts.currentRow())
        self._update()

    def _update(self, *_args) -> None:
        self.receipts.sort(key=lambda r: r.lineage.coverage[0].start)
        self.coverage.display(self.receipts)
        self.parts.setRowCount(len(self.receipts))
        ranges = sorted((s.start, s.end, i) for i, r in enumerate(self.receipts) for s in r.lineage.coverage)
        conflicts = set()
        previous, owner = -1, -1
        for a, b, i in ranges:
            if a < previous:
                conflicts.update((i, owner))
            if b > previous:
                previous, owner = b, i
        for row, r in enumerate(self.receipts):
            spans = r.lineage.coverage
            detail = "、".join(
                r.lineage.origin.location(c.start) + " — " + r.lineage.origin.location(c.end - 1)
                for c in spans
            )
            display = "、".join(
                f"{r.lineage.origin.episode_at(c.start):03}–{r.lineage.origin.episode_at(c.end - 1):03}"
                for c in spans
            )
            for col, text in enumerate(
                (
                    r.path.name,
                    display,
                    f"{r.frames:,}",
                    f"{r.done}/{r.total}",
                    "范围重复" if row in conflicts else "无重叠",
                )
            ):
                item = QTableWidgetItem(text)
                if col > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 4:
                    item.setForeground(QColor("#ffc77f" if row in conflicts else "#67e5bf"))
                item.setToolTip(f"{r.path}\n{detail}\n草稿版本 {r.revision}")
                self.parts.setItem(row, col, item)
        ok = False
        try:
            if self.lightweight and not self.parent().source:
                raise ValueError("请先打开分发时的完整数据集。")
            if not self.lightweight and len(self.receipts) < 2:
                raise ValueError("请至少添加两份完整分卷。")
            _, missing = preflight(self.receipts, self.partial.isChecked())
            if self.lightweight and any(
                r.patch.get("distribution", {}).get("parent") != self.parent().source.signature
                for r in self.receipts
            ):
                raise ValueError("回传与当前打开的数据集不匹配。")
            self.message.setText(
                f"已核对 {len(self.receipts)} 份  ·  保留 {sum(r.frames for r in self.receipts):,} 帧  ·  "
                f"缺少 {missing:,} 帧的范围"
            )
            ok = True
        except ValueError as exc:
            self.message.setText(str(exc))
        self.message.setStyleSheet("color: #6ce2c1" if ok else "color: #ffca83")
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            ok and bool(self.destination.name.text().strip())
        )


class LabelLibrary(QDialog):
    def __init__(self, parent: QWidget, rows: list) -> None:
        super().__init__(parent)
        self.setWindowTitle("标签库  ·  双击单元格编辑")
        self.resize(605, 440)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("选用标签时写入右侧文本。可以导出 JSON 文件，供审核人统一导入。"))
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["显示名称", "写入内容"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 190)
        layout.addWidget(self.table)
        self.fill(rows)
        row = QHBoxLayout()
        for text, fn in (
            ("新增", self.add),
            ("移除", lambda: self.table.removeRow(self.table.currentRow())),
            ("导入…", self.load),
            ("导出…", self.save),
            ("恢复示例", lambda: self.fill(DEFAULT_LABELS)),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(fn)
            row.addWidget(btn)
        layout.addLayout(row)
        layout.addWidget(_controls(self, "保存标签库"))

    def add(self) -> None:
        i = self.table.rowCount()
        self.table.insertRow(i)
        self.table.setCurrentCell(i, 0)
        self.table.edit(self.table.currentIndex())

    def fill(self, rows: list) -> None:
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(value))

    def values(self) -> list:
        return validate_library(
            [
                [(self.table.item(i, j) or QTableWidgetItem()).text() for j in (0, 1)]
                for i in range(self.table.rowCount())
            ]
        )

    def accept(self) -> None:
        try:
            self.values()
            super().accept()
        except ValueError as exc:
            QMessageBox.warning(self, "标签库", str(exc))

    def load(self) -> None:
        path = QFileDialog.getOpenFileName(self, "导入标签库", "", "JSON (*.json)")[0]
        if path:
            try:
                self.fill(library_file(Path(path)))
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self, "标签库", str(exc))

    def save(self) -> None:
        path = QFileDialog.getSaveFileName(self, "导出为新文件", "labels.json", "JSON (*.json)")[0]
        if path:
            try:
                destination = Path(path).resolve()
                if self.parent().source and destination.is_relative_to(self.parent().source.root):
                    raise ValueError("请选择源数据之外的新文件。")
                write_new_json(destination, self.values())
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "标签库", str(exc))


class CheckDialog(QDialog):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("只读质检  ·  检测阈值")
        self.setMinimumWidth(470)
        layout = QVBoxLayout(self)
        self.mode = QComboBox()
        self.mode.addItems(["当前 Episode", "全部 Episode"])
        layout.addWidget(self.mode)
        form = QFormLayout()
        self.thresholds = []
        for name, value in zip(
            ("动作突变 Δ", "同名动作与状态差值", "静止段最大帧间变化", "静止持续时间（秒）"),
            vars(Limits()).values(),
            strict=True,
        ):
            widget = QDoubleSpinBox()
            widget.setRange(0.001, 1e7)
            widget.setDecimals(3)
            widget.setValue(value)
            self.thresholds.append(widget)
            form.addRow(name, widget)
        layout.addLayout(form)
        caption = QLabel(
            "按关节原始数值比较，同时检查时间戳、相机帧数、画面亮度、重复帧和子任务覆盖。"
            "结果用于辅助复核，不会自动删除任何数据。"
        )
        caption.setWordWrap(True)
        layout.addWidget(caption)
        layout.addWidget(_controls(self, "开始质检"))

    def limits(self) -> Limits:
        return Limits(*(w.value() for w in self.thresholds))
