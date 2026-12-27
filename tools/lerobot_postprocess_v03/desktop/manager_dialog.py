"""Password entry and explicit, scoped corrections of inherited labels."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING

from PySide6.QtCore import QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QCheckBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..edits import Label, Span, kept_spans, revise_label
from ..manager import ManagerPassword

if TYPE_CHECKING:
    from .window import Workbench


def _line(text: str, kind: str = "muted") -> QLabel:
    widget = QLabel(text)
    widget.setProperty("kind", kind)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setWordWrap(True)
    return widget


def _button(text: str, kind: str = "") -> QPushButton:
    widget = QPushButton(text)
    widget.setProperty("kind", kind)
    widget.setAutoDefault(False)
    return widget


class PasswordDialog(QDialog):
    def __init__(self, parent: QWidget, vault: ManagerPassword) -> None:
        super().__init__(parent)
        self.vault = vault
        self.setup = not vault.configured()
        self.setWindowTitle("负责人纠错  ·  本机管理密码")
        self.setMinimumWidth(440)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        layout.addWidget(_line("首次设置管理密码" if self.setup else "验证负责人身份", "title"))
        layout.addWidget(
            _line(
                "仅限这台电脑的当前 Windows 账户。请由负责人设置并妥善保管，密码不会随数据分发。"
                if self.setup
                else "本次验证仅用于当前操作。关闭纠错窗口后自动上锁。"
            )
        )
        self.old = QLineEdit()
        self.new = QLineEdit()
        self.repeat = QLineEdit()
        for entry in (self.old, self.new, self.repeat):
            entry.setEchoMode(QLineEdit.EchoMode.Password)
            entry.setMaxLength(128)
        self.old.setPlaceholderText("当前管理密码")
        self.new.setPlaceholderText("8–128 个字符")
        self.repeat.setPlaceholderText("再次输入新密码")
        form = QFormLayout()
        form.addRow("管理密码", self.old)
        form.setRowVisible(self.old, not self.setup)
        layout.addLayout(form)
        self.change = QCheckBox("同时修改管理密码")
        layout.addWidget(self.change)
        self.change.setVisible(not self.setup)
        self.extra = QWidget()
        fields = QFormLayout(self.extra)
        fields.setContentsMargins(0, 0, 0, 0)
        fields.addRow("新密码", self.new)
        fields.addRow("确认密码", self.repeat)
        layout.addWidget(self.extra)
        self.extra.setVisible(self.setup)
        self.change.toggled.connect(self.extra.setVisible)
        self.message = _line("")
        self.message.setStyleSheet("color:#ffca83")
        layout.addWidget(self.message)
        buttons = QHBoxLayout()
        buttons.addStretch()
        close = _button("取消")
        close.clicked.connect(self.reject)
        buttons.addWidget(close)
        self.submit = _button("设置并验证" if self.setup else "验证", "primary")
        self.submit.setDefault(True)
        self.submit.clicked.connect(self._submit)
        buttons.addWidget(self.submit)
        layout.addLayout(buttons)
        (self.new if self.setup else self.old).setFocus()

    def _submit(self) -> None:
        new = self.new.text() if self.setup or self.change.isChecked() else None
        if new is not None and new != self.repeat.text():
            self.message.setText("两次输入的新密码不一致。")
            return
        try:
            self.vault.authorize(self.old.text(), setup=self.setup, new_password=new)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self.message.setText(str(exc))
            self.old.clear()
            return
        self.accept()

    def done(self, result: int) -> None:
        for field in (self.old, self.new, self.repeat):
            field.clear()
        super().done(result)


class CorrectionDialog(QDialog):
    """All updates are committed separately, and the original is always recoverable."""

    def __init__(self, parent: Workbench, originals: list[Label]) -> None:
        super().__init__(parent)
        self.workbench = parent
        self.originals = originals
        self.selection = parent._span()
        self.selected = 0
        self.setWindowTitle("负责人纠错  ·  原有标签")
        self.resize(770, 512)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)
        info = QHBoxLayout()
        info.addWidget(_line(f"{parent.episode_title.text()}   ·   原有标签", "title"), 1)
        lock_status = _line("已验证   ·   关闭或 10 分钟后上锁", "accent")
        lock_status.setWordWrap(False)
        info.addWidget(lock_status)
        layout.addLayout(info)
        layout.addWidget(
            _line("选中一条标签，修改文字或起止帧。每次保存都可撤销，移除标签会保留画面和动作。")
        )
        self.table = QTableWidget(len(originals), 4)
        self.table.setHorizontalHeaderLabels(["类型", "当前帧范围", "当前文字", "状态"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(33)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 90)
        self.table.setColumnWidth(1, 114)
        self.table.setColumnWidth(3, 90)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(90)
        layout.addWidget(self.table, 1)
        self.before = _line("")
        self.before.setMaximumHeight(55)
        layout.addWidget(self.before)
        entry = QHBoxLayout()
        self.start, self.end = QSpinBox(), QSpinBox()
        for title, widget in [("起始帧", self.start), ("结束帧", self.end)]:
            entry.addWidget(QLabel(title))
            widget.setRange(0, parent.episode.length - 1)
            widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            entry.addWidget(widget, 1)
        self.start.valueChanged.connect(self._single)
        self.adopt = _button("使用主窗口选区")
        self.adopt.setEnabled(bool(self.selection))
        self.adopt.clicked.connect(self._adopt)
        entry.addWidget(self.adopt)
        layout.addLayout(entry)
        self.text = QLineEdit()
        self.text.setMaxLength(500)
        self.text.setPlaceholderText("填写修正后的文字")
        layout.addWidget(self.text)
        self.message = _line("起止帧均包含在内。缩短区间后，释放的帧将显示为漏标。")
        layout.addWidget(self.message)
        actions = QHBoxLayout()
        self.remove = _button("移除标签", "danger")
        self.remove.clicked.connect(self._remove)
        actions.addWidget(self.remove)
        self.restore = _button("恢复原标注")
        self.restore.clicked.connect(lambda: self._apply(self.originals[self.selected]))
        actions.addWidget(self.restore)
        actions.addStretch()
        self.save = _button("保存纠错", "primary")
        self.save.clicked.connect(self._save)
        actions.addWidget(self.save)
        finish = _button("完成并上锁")
        finish.clicked.connect(self.accept)
        actions.addWidget(finish)
        layout.addLayout(actions)
        self.table.currentCellChanged.connect(self._select)
        self._refresh()
        if self.selection:
            for i, item in enumerate(self.originals):
                current = self.revised.get(item, item)
                if current and current.span == self.selection:
                    self.table.selectRow(i)
                    break
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.reject)
        self.timer.start(600_000)

    def _refresh(self) -> None:
        self.revised = {c.original: c.replacement for c in self.workbench.edits.corrections}
        kinds = {"subtask": "子任务", "note": "质检备注", "event": "语言事件"}
        with QSignalBlocker(self.table):
            for i, original in enumerate(self.originals):
                label = self.revised.get(original, original)
                state = "已移除" if not label else "已纠正" if original in self.revised else "原有"
                for j, value in enumerate(
                    (
                        kinds[original.kind],
                        f"{label.span.start}–{label.span.end - 1}" if label else "—",
                        label.text if label else "（已移除，可恢复）",
                        state,
                    )
                ):
                    item = QTableWidgetItem(value)
                    item.setToolTip(value)
                    if j == 3:
                        item.setForeground(
                            QColor("#ffca83" if not label else "#72e4c5" if state == "已纠正" else "#b4c8dc")
                        )
                    self.table.setItem(i, j, item)
            self.table.selectRow(self.selected)
        self._select(self.selected)

    def _select(self, i: int, *_args) -> None:
        if i < 0:
            return
        self.selected = i
        source = self.originals[i]
        label = self.revised.get(source, source)
        initial = label or source
        self.before.setText(f"原标注   {source.span.start}–{source.span.end - 1}   ·   {source.text}")
        self.before.setToolTip(self.before.text())
        self.start.setValue(initial.span.start)
        self.end.setValue(initial.span.end - 1)
        self.end.setEnabled(source.kind != "event")
        self.text.setText(initial.text)
        self.restore.setEnabled(source in self.revised)
        self.remove.setEnabled(label is not None)
        self.save.setEnabled(len(initial.text) <= 500)

    def _single(self, frame: int) -> None:
        if self.originals[self.selected].kind == "event":
            self.end.setValue(frame)

    def _adopt(self) -> None:
        if self.selection:
            self.start.setValue(self.selection.start)
            self.end.setValue(self.selection.start if not self.end.isEnabled() else self.selection.end - 1)

    def _remove(self) -> None:
        current = self.originals[self.selected]
        label = self.revised.get(current, current)
        if (
            label
            and QMessageBox.question(
                self,
                "仅移除标签",
                f"移除 {label.span.start}–{label.span.end - 1} 帧的标签？\n画面、动作和主任务均保留。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            == QMessageBox.StandardButton.Yes
        ):
            self._apply(None)

    def _save(self) -> None:
        span = Span(self.start.value(), self.end.value() + 1)
        self._apply(Label(span, self.originals[self.selected].kind, self.text.text().strip()))

    def _apply(self, value: Label | None) -> None:
        if not self.timer.isActive() or not self.isVisible():
            return
        w = self.workbench
        original = self.originals[self.selected]
        try:
            if value and not any(
                value.span.intersects(span) for span in kept_spans(w.episode.length, w.edits.cuts)
            ):
                raise ValueError("选区内没有保留帧，请调整范围。")
            payload = revise_label(w.labels, w.edits, original, value, w.episode.length)
            if not w._save_edits(payload, "负责人纠错已保存", manager=True):
                return
        except ValueError as exc:
            self.message.setStyleSheet("color:#ffca83")
            self.message.setText(str(exc))
            return
        self._refresh()
        self.message.setStyleSheet("color:#72e4c5")
        self.message.setText(f"已保存到草稿 v{w.drafts.revision}。导出新数据集后生效，源文件未改动。")
