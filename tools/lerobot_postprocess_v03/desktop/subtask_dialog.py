"""Dataset-wide subtask gap report. Displayed frame bounds are inclusive."""

from __future__ import annotations

import csv
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from ..lineage import Lineage
from ..quality import gap_count


class GapTable(QAbstractTableModel):
    titles = ("原始 EP", "卷内 EP", "起始帧", "结束帧", "漏标帧数", "时长 (秒)", "原始帧范围")

    def __init__(self, missing: dict[int, list[list[int]]], lineage: Lineage, fps: int) -> None:
        super().__init__()
        self.ranges = [(i, a, b) for i in sorted(missing) for a, b in missing[i]]
        self.lineage = lineage
        self.fps = fps

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.ranges)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.titles)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = 0) -> str | None:
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.titles[section]
        return None

    def values(self, row: int) -> tuple:
        i, a, b = self.ranges[row]
        clip = self.lineage.clips[i]
        start = clip.span.start
        return (clip.episode, i, a, b - 1, b - a, f"{(b - a) / self.fps:.3f}", f"{start + a}–{start + b - 1}")

    def data(self, index: QModelIndex, role: int = 0) -> object:
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return self.values(index.row())[index.column()]
        if role == Qt.ItemDataRole.TextAlignmentRole:
            return Qt.AlignmentFlag.AlignCenter
        if role == Qt.ItemDataRole.ForegroundRole and index.column() == 4:
            return QColor("#ffca83")
        return None

    def write_csv(self, path: Path) -> None:
        with path.open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(self.titles)
            writer.writerows(self.values(row) for row in range(len(self.ranges)))


class SubtaskDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        missing: dict[int, list[list[int]]],
        lineage: Lineage,
        fps: int,
        kept: int,
        legacy: bool,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("子任务漏标检查")
        self.resize(752, 435)
        self.model = GapTable(missing, lineage, fps)
        self.filter_only = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        count = gap_count(missing)
        headline = (
            f"{len(missing):,} 条 Episode 有漏标   ·   {self.model.rowCount():,} 段   ·   {count:,} 帧"
            if count
            else "保留帧的子任务已全覆盖"
            if kept
            else "没有待导出的帧"
        )
        if legacy and kept:
            headline = f"旧版标签待核对   ·   已识别 {count:,} 帧空白"
        self.summary = QLabel(headline)
        self.summary.setProperty("kind", "title")
        self.summary.setStyleSheet("color: #ffca83" if count or legacy else "color: #72e4c5")
        layout.addWidget(self.summary)
        detail = f"已标 {kept - count:,} / {kept:,} 帧"
        if legacy:
            detail = f"保留 {kept:,} 帧，手动覆盖率未知"
        elif kept:
            detail += f"   ·   覆盖率 {(kept - count) / kept:.2%}"
        layout.addWidget(QLabel(detail + "   ·   已排除待删除帧，起止帧均包含在内。"))
        if legacy:
            warning = QLabel(
                "旧版导出含与主任务相同的子任务，可能是自动填充。请打开原始数据集和草稿重新检查。"
            )
            warning.setStyleSheet("color: #ffca83")
            warning.setWordWrap(True)
            layout.addWidget(warning)
        self.table = QTableView(self)
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(6, 128)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.doubleClicked.connect(self.accept)
        if count:
            self.table.selectRow(0)
            layout.addWidget(self.table, 1)
            help_text = QLabel("双击一行定位到首帧，并选中整段以便补标。")
            help_text.setProperty("kind", "muted")
            layout.addWidget(help_text)
        else:
            self.table.hide()
            self.resize(580, 166)
        row = QHBoxLayout()
        save = QPushButton("导出 CSV")
        save.clicked.connect(self._save)
        row.addWidget(save)
        row.addStretch()
        close = QPushButton("关闭")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        if count:
            show = QPushButton("只看漏标条目")
            show.clicked.connect(self._filter)
            row.addWidget(show)
            locate = QPushButton("定位补标")
            locate.setProperty("kind", "primary")
            locate.setDefault(True)
            locate.clicked.connect(self.accept)
            row.addWidget(locate)
        layout.addLayout(row)

    def _filter(self) -> None:
        self.filter_only = True
        self.accept()

    def _save(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self, "保存漏标清单（请用新文件名）", "subtask-gaps.csv", "CSV (*.csv)"
        )
        if filename:
            try:
                self.model.write_csv(Path(filename))
            except FileExistsError:
                QMessageBox.warning(self, "未覆盖已有文件", "请换一个新文件名。")
            except OSError as error:
                QMessageBox.warning(self, "写入失败", str(error))
