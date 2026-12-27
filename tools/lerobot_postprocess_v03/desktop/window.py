"""Windows desktop workflow for opening, reviewing, and exporting one dataset."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QDir, QLockFile, QSettings, QSignalBlocker, Qt, QUrl, Signal
from PySide6.QtGui import QCloseEvent, QColor, QDesktopServices, QFont, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..edits import EpisodeEdits, Span, corrected_rows, inherited_label, kept_spans, parse_edits
from ..lineage import Lineage, read_lineage
from ..manager import ManagerPassword
from ..quality import Limits, gap_count, gaps, index_subtasks, missing_subtasks, scan
from ..returns import write_return
from ..review import (
    DEFAULT_LABELS,
    STATES,
    ReviewStore,
    draft_folder,
    draft_path,
    local_snapshot,
    validate_library,
)
from ..source import Episode, SourceDataset
from .manager_dialog import CorrectionDialog, PasswordDialog
from .part_dialogs import CheckDialog, LabelLibrary, MergeDialog, SplitDialog
from .playback import FrameReader
from .subtask_dialog import SubtaskDialog
from .widgets import TRACE_COLORS, ActionPlot, CameraView

LOGGER = logging.getLogger(__name__)
DATA_ROLE = Qt.ItemDataRole.UserRole
LABEL_NAMES = {"task": "整条任务", "subtask": "子任务", "note": "质检备注", "event": "语言事件"}
CAMERA_NAMES = {"fixed": "固定相机", "handeye": "手眼相机"}


def button(text: str, callback: Callable, kind: str = "") -> QPushButton:
    widget = QPushButton(text)
    widget.setProperty("kind", kind)
    widget.clicked.connect(callback)
    return widget


def heading(text: str, size: str = "section") -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setProperty("kind", size)
    return widget


def read_episode(
    source: SourceDataset, index: int
) -> tuple[Episode, np.ndarray, np.ndarray | None, list[dict]]:
    table = source.table(index)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    states = (
        np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        if "observation.state" in table.column_names
        else None
    )
    return source.episodes[index], actions, states, source.existing_labels(index)


class Workbench(QMainWindow):
    task_finished = Signal(int, object, object)
    export_progress = Signal(float, str)

    def __init__(self, data_dir: Path) -> None:
        super().__init__()
        QDir.setSearchPaths("icons", [str(Path(__file__).parent)])
        self.data_dir = data_dir
        self.settings = QSettings(str(data_dir / "settings.ini"), QSettings.Format.IniFormat)
        self.source: SourceDataset | None = None
        self.lineage: Lineage | None = None
        self.drafts: ReviewStore | None = None
        self.workspace_lock: QLockFile | None = None
        self.episode: Episode | None = None
        self.actions = np.empty((0, 0))
        self.states: np.ndarray | None = None
        self.labels: list[dict] = []
        self.edits = EpisodeEdits()
        self.frame: int | None = None
        self.requested = 0
        self.generation = 0
        self.playing = False
        self.opening = False
        self.exporting = False
        self.episode_request = 0
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lerobot-desktop")
        self._task_id = 0
        self._handlers: dict[int, tuple[Callable, Callable]] = {}
        self.task_finished.connect(self._finish_task)
        self.export_progress.connect(self._progress)
        self.reader = FrameReader()
        self.reader.decoded.connect(self._display_frame)
        self.reader.failed.connect(self._frame_error)
        self.reader.start()
        self.cameras: list[CameraView] = []
        self.setWindowTitle("LeRobot 数据工作台  ·  v0.3.2")
        self.setMinimumSize(1000, 590)
        self.resize(1480, 940)
        self.scanning = False
        self.stop_scan = Event()
        self.checks = {}
        self.missing: dict[int, list[list[int]]] = {}
        self.indexed = False
        self.legacy_labels = False
        self.rows = {}
        self.edit_target = None
        self.full_camera = None
        self.last_play = 0
        self.check_view = False
        self._closing = False
        self.history_flags = (False, False)
        self.jump_range = None
        try:
            self.library = validate_library(
                json.loads(self.settings.value("library", json.dumps(DEFAULT_LABELS)))
            )
        except (ValueError, TypeError):
            self.library = DEFAULT_LABELS
        self._build()
        self._refresh_controls()

    def _build(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(10, 8, 10, 6)
        layout.setSpacing(9)
        self.top = QWidget()
        toolbar = QHBoxLayout(self.top)
        toolbar.setContentsMargins(2, 0, 2, 0)
        toolbar.setSpacing(7)
        icon = QLabel()
        icon.setPixmap(self.windowIcon().pixmap(31, 31))
        toolbar.addWidget(icon)
        toolbar.addWidget(heading("LeRobot  数据工作台", "title"))
        toolbar.addWidget(heading("v0.3.2   │", "muted"))
        self.source_text = heading("打开本地 LeRobot v3 数据集", "sub")
        self.source_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(self.source_text, 1)
        self.open_button = button("打开数据集", self._choose_source)
        self.split_button = button("拆分", self._split_dialog)
        self.merge_button = button("合并", self._merge_dialog)
        self.quality_button = button("质检", self._scan_dialog)
        self.gap_button = button("查漏标", self._gap_dialog, "soft")
        self.gap_button.setToolTip("检查所有 Episode 的子任务覆盖情况，支持定位与导出 CSV")
        self.light_button = button("轻量回传", self._light_dialog)
        self.export_button = button("导出训练集", self._export_dialog, "primary")
        for b in (
            self.open_button,
            self.quality_button,
            self.gap_button,
            self.split_button,
            self.merge_button,
            self.light_button,
            self.export_button,
        ):
            toolbar.addWidget(b)
        layout.addWidget(self.top)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(9)
        self.splitter.setChildrenCollapsible(False)
        self.left = self._episode_panel()
        self.center = self._media_panel()
        self.right = self._inspector()
        self.splitter.addWidget(self.left)
        self.splitter.addWidget(self.center)
        self.splitter.addWidget(self.right)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([188, 908, 323])
        if self.settings.contains("splitter"):
            self.splitter.restoreState(self.settings.value("splitter"))
        layout.addWidget(self.splitter, 1)
        status = QHBoxLayout()
        self.message = heading("就绪", "muted")
        self.message.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(160)
        self.progress.hide()
        self.cancel_scan = button("停止检查", self.stop_scan.set)
        self.cancel_scan.hide()
        self.draft_status = heading("", "accent")
        status.addWidget(self.message, 1)
        status.addWidget(self.progress)
        status.addWidget(self.cancel_scan)
        status.addWidget(self.draft_status)
        layout.addLayout(status)
        self.shortcuts = [
            QShortcut(QKeySequence.StandardKey.Open, self, self._choose_source),
            QShortcut(QKeySequence("Escape"), self, self._restore_view),
        ]
        bindings = {
            "Space": self.toggle_play,
            "Left": lambda: self.seek(self.requested - 1),
            "Right": lambda: self.seek(self.requested + 1),
            "I": lambda: self._set_endpoint("start"),
            "O": lambda: self._set_endpoint("end"),
            "Ctrl+Z": lambda: self._history(False),
            "Ctrl+Y": lambda: self._history(True),
        }
        for key, cb in bindings.items():
            self.shortcuts.append(QShortcut(QKeySequence(key), self, lambda fn=cb: self._shortcut(fn)))

    def _shortcut(self, callback: Callable) -> None:
        if not isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit, QSpinBox, QComboBox)):
            callback()

    def _episode_panel(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("surface")
        panel.setMinimumWidth(155)
        layout = QVBoxLayout(panel)
        layout.setSpacing(7)
        row = QHBoxLayout()
        row.addWidget(heading("Episode"), 1)
        self.review_count = heading("", "accent")
        row.addWidget(self.review_count)
        layout.addLayout(row)
        self.search = QLineEdit()
        self.search.setPlaceholderText("原始编号 / #卷内编号")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter_episodes)
        self.search.returnPressed.connect(self._first_search)
        layout.addWidget(self.search)
        self.filter = QComboBox()
        for key, name in [
            ("all", "全部记录"),
            *STATES.items(),
            ("changed", "有草稿编辑"),
            ("gaps", "子任务漏标"),
            ("qc", "质检提示"),
        ]:
            self.filter.addItem(name, key)
        self.filter.currentIndexChanged.connect(self._filter_episodes)
        self.filter.activated.connect(self._filter_gaps)
        layout.addWidget(self.filter)
        layout.addWidget(heading("原始    卷内     帧数    审核", "muted"))
        self.episode_list = QListWidget()
        self.episode_list.setObjectName("episodeList")
        self.episode_list.setUniformItemSizes(True)
        self.episode_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.episode_list.currentItemChanged.connect(self._select_episode)
        layout.addWidget(self.episode_list, 1)
        self.review_status = QComboBox()
        for key, name in STATES.items():
            self.review_status.addItem(name, key)
        self.review_status.activated.connect(self._review)
        self.review_status.setToolTip("修改当前 Episode 的审核状态")
        layout.addWidget(self.review_status)
        self.done_next = button("已检查  ·  下一条", self._done_next, "soft")
        layout.addWidget(self.done_next)
        return panel

    def _media_panel(self) -> QWidget:
        center = QWidget()
        layout = QVBoxLayout(center)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        view = QFrame()
        view.setObjectName("surface")
        view_layout = QVBoxLayout(view)
        view_layout.setSpacing(7)
        row = QHBoxLayout()
        self.episode_title = heading("双相机回放")
        self.task_text = heading("", "muted")
        self.task_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.sync = heading("", "accent")
        self.skip_mask = button("下一可见帧", self._next_visible)
        self.skip_mask.hide()
        row.addWidget(self.episode_title)
        row.addSpacing(5)
        row.addWidget(self.task_text, 1)
        row.addWidget(self.skip_mask)
        row.addWidget(self.sync)
        view_layout.addLayout(row)
        self.camera_layout = QGridLayout()
        self.camera_layout.setSpacing(8)
        view_layout.addLayout(self.camera_layout, 1)
        self.empty = QFrame()
        self.empty.setObjectName("empty")
        intro = QVBoxLayout(self.empty)
        intro.setAlignment(Qt.AlignmentFlag.AlignCenter)
        intro.addWidget(heading("回放双相机，逐帧核对动作", "title"), 0, Qt.AlignmentFlag.AlignCenter)
        intro.addWidget(
            heading("选择包含 meta、data 和 videos 的数据集文件夹", "muted"), 0, Qt.AlignmentFlag.AlignCenter
        )
        intro.addSpacing(12)
        self.welcome_open = button("打开数据集   Ctrl + O", self._choose_source, "primary")
        intro.addWidget(self.welcome_open, 0, Qt.AlignmentFlag.AlignCenter)
        self.camera_layout.addWidget(self.empty, 0, 0)
        controls = QHBoxLayout()
        controls.setSpacing(5)
        self.play_button = button("播放", self.toggle_play, "primary")
        self.back_button = button("‹", lambda: self.seek(self.requested - 1))
        self.next_button = button("›", lambda: self.seek(self.requested + 1))
        self.back_button.setToolTip("上一帧（←）")
        self.next_button.setToolTip("下一帧（→）")
        self.speed = QComboBox()
        for speed in (0.25, 0.5, 1, 1.5, 2):
            self.speed.addItem(f"{speed:g}×", speed)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self._change_speed)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.setAccessibleName("同步回放进度")
        self.timeline.valueChanged.connect(self.seek)
        self.position = heading("—", "mono")
        self.position.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.jump = QSpinBox()
        self.jump.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.jump.setPrefix("帧 ")
        self.jump.setToolTip("输入帧号后按回车")
        self.jump.editingFinished.connect(self._jump_finished)
        self.loop = button("循环", self._mode_changed)
        self.preview = button("跳过删帧", self._mode_changed)
        self.loop.setToolTip("播放时循环选定区间")
        self.preview.setToolTip("播放时跳过草稿中已删除的片段，暂停后仍可逐帧复核")
        for b in (self.loop, self.preview):
            b.setCheckable(True)
        for widget in (
            self.play_button,
            self.back_button,
            self.next_button,
            self.speed,
            self.timeline,
            self.position,
            self.jump,
            self.loop,
            self.preview,
        ):
            controls.addWidget(widget, 1 if widget == self.timeline else 0)
        view_layout.addLayout(controls)
        layout.addWidget(view, 1)
        self.plot_panel = QFrame()
        self.plot_panel.setObjectName("surface")
        pl = QVBoxLayout(self.plot_panel)
        pl.setContentsMargins(9, 6, 9, 5)
        pl.setSpacing(4)
        h = QHBoxLayout()
        h.addWidget(heading("动作与标注"), 1)
        h.addWidget(heading("点击定位   ·   拖动选区   ·   I / O 设起止点", "muted"))
        pl.addLayout(h)
        self.plot = ActionPlot()
        self.plot.frame_clicked.connect(self.seek)
        self.plot.range_selected.connect(self._select_range)
        self.plot.label_clicked.connect(self._open_track)
        self.plot.boundary_changed.connect(self._resize_label)
        pl.addWidget(self.plot)
        layout.addWidget(self.plot_panel)
        return center

    def _inspector(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(292)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QFrame()
        panel.setObjectName("surface")
        layout = QVBoxLayout(panel)
        layout.setSpacing(6)
        header = QHBoxLayout()
        header.addWidget(heading("当前帧数据"), 1)
        self.current_frame = heading("—", "mono")
        header.addWidget(self.current_frame)
        layout.addLayout(header)
        self.values = QTableWidget(0, 3)
        self.values.setHorizontalHeaderLabels(["关节", "动作", "关节状态"])
        self.values.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2):
            self.values.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.Fixed)
            self.values.setColumnWidth(col, 75)
        self.values.verticalHeader().hide()
        self.values.verticalHeader().setMinimumSectionSize(18)
        self.values.verticalHeader().setDefaultSectionSize(23)
        self.values.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.values.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        self.values.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.values.setShowGrid(False)
        self.values.setFixedHeight(145)
        self.values.cellClicked.connect(self._channel)
        self.values.setToolTip("点击关节名称可显示或隐藏对应曲线")
        layout.addWidget(self.values)
        header = QHBoxLayout()
        header.addWidget(heading("标注范围"), 1)
        self.manager_button = button("负责人纠错", self._correct_inherited, "soft")
        header.addWidget(self.manager_button)
        self.use_current = button("当前帧", lambda: self._set_endpoint("both"))
        self.lock_range = button("区间", self._range_mode)
        for b in (self.use_current, self.lock_range):
            b.setCheckable(True)
            header.addWidget(b)
        self.use_current.setChecked(True)
        layout.addLayout(header)
        self.start_frame, self.end_frame = QSpinBox(), QSpinBox()
        self.set_start = button("起点 I", lambda: self._set_endpoint("start"))
        self.set_end = button("终点 O", lambda: self._set_endpoint("end"))
        row = QHBoxLayout()
        for b, widget in ((self.set_start, self.start_frame), (self.set_end, self.end_frame)):
            row.addWidget(b)
            widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            widget.valueChanged.connect(self._manual_range)
            row.addWidget(widget, 1)
        layout.addLayout(row)
        self.range_text = heading("—", "accent")
        row = QHBoxLayout()
        self.range_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        row.addWidget(self.range_text, 1)
        self.current_missing = button("查漏标", lambda: self._tab(True))
        self.current_missing.setToolTip("当前 Episode 未标子任务的保留帧数，点击查看区间")
        self.current_missing.setObjectName("coverage")
        row.addWidget(self.current_missing)
        layout.addLayout(row)
        self.label_kind = QComboBox()
        for name, kind in (
            ("子任务", "subtask"),
            ("质检备注", "note"),
            ("语言事件", "event"),
            ("整条任务", "task"),
        ):
            self.label_kind.addItem(name, kind)
        self.label_kind.currentIndexChanged.connect(self._kind_changed)
        self.templates = QComboBox()
        self.templates.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.templates.activated.connect(self._template)
        self.manage = button("标签库", self._library)
        self._fill_templates()
        row = QHBoxLayout()
        row.addWidget(self.label_kind)
        row.addWidget(self.templates, 1)
        row.addWidget(self.manage)
        layout.addLayout(row)
        self.label_text = QLineEdit()
        self.label_text.setMaxLength(500)
        self.label_text.setClearButtonEnabled(True)
        self.label_text.textChanged.connect(self._refresh_controls)
        self.label_text.returnPressed.connect(self._add_label)
        row = QHBoxLayout()
        row.addWidget(self.label_text, 1)
        self.as_new = button("改为新增", self._new_label_mode)
        self.as_new.setToolTip("保留目前填写的文字和范围，退出对旧标签的编辑")
        row.addWidget(self.as_new)
        layout.addLayout(row)
        row = QHBoxLayout()
        self.label_button = button("添加标签", self._add_label, "primary")
        self.cut_range = button("删除选区", self._delete_selection, "danger")
        self.cut_frame = self.cut_range
        self.cut_all = button("删整条", self._delete_all, "danger")
        self.cut_all.setToolTip("删除整个 Episode，导出前可撤销")
        row.addWidget(self.label_button, 1)
        row.addWidget(self.cut_range)
        row.addWidget(self.cut_all)
        layout.addLayout(row)
        tools = QHBoxLayout()
        tools.setSpacing(4)
        self.edit_tab = button("编辑", lambda: self._tab(False))
        self.check_tab = button("质检", lambda: self._tab(True))
        self.undo_button = button("撤销", lambda: self._history(False))
        self.redo_button = button("重做", lambda: self._history(True))
        self.undo_button.setToolTip("撤销上一步  Ctrl+Z")
        self.redo_button.setToolTip("重做  Ctrl+Y")
        self.undo_item = button("移除", self._undo)
        self.undo_item.setToolTip("移除所选草稿编辑，不会删除源标签")
        for b in (self.edit_tab, self.check_tab):
            b.setCheckable(True)
        self.edit_tab.setChecked(True)
        for b in (self.edit_tab, self.check_tab, self.undo_button, self.redo_button, self.undo_item):
            tools.addWidget(b)
        layout.addLayout(tools)
        self.edit_list = QListWidget()
        self.edit_list.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.edit_list.setMinimumHeight(60)
        self.edit_list.setObjectName("editList")
        self.edit_list.currentItemChanged.connect(self._refresh_controls)
        self.edit_list.itemClicked.connect(self._locate)
        self.edit_list.itemActivated.connect(self._locate)
        layout.addWidget(self.edit_list, 1)
        self.help_line = heading("子任务写入语言列", "muted")
        self.help_line.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.help_line)
        scroll.setWidget(panel)
        return scroll

    def _submit(self, work: Callable, success: Callable, failure: Callable) -> None:
        self._task_id += 1
        task_id = self._task_id
        self._handlers[task_id] = (success, failure)

        def done(future: Future) -> None:
            if not future.cancelled():
                try:
                    value = future.result()
                except Exception as error:
                    LOGGER.exception("Desktop operation failed")
                    self.task_finished.emit(task_id, None, error)
                else:
                    self.task_finished.emit(task_id, value, None)

        self._executor.submit(work).add_done_callback(done)

    def _finish_task(self, task_id: int, value: object, error: Exception | None) -> None:
        if self._closing:
            return
        success, failure = self._handlers.pop(task_id)
        if error is None:
            success(value)
        else:
            failure(error)

    def _choose_source(self) -> None:
        if self.opening or self.exporting or self.scanning:
            return
        path = QFileDialog.getExistingDirectory(
            self, "打开 LeRobot v3 数据集", self.settings.value("recent/dataset", str(Path.home()))
        )
        if path:
            self.open_source(Path(path))

    def open_source(
        self, path: Path, repo_id: str | None = None, episode: int | None = None, frame: int = 0
    ) -> None:
        if self.opening or self.exporting or self.scanning:
            return
        self.pause()
        self._restore_view()
        self.episode_request += 1
        self.opening = True
        self._refresh_controls()
        self._status("正在读取数据集…")

        def ready(result: tuple[SourceDataset, Lineage]) -> None:
            source, lineage = result
            self.opening = False
            if self.source and self.source.signature == source.signature:
                self._status("数据集已打开")
                self._refresh_controls()
                return
            workspace = draft_folder(self.data_dir, source.root, source.signature)
            try:
                if self.data_dir.is_relative_to(source.root):
                    raise ValueError("应用数据目录必须位于源数据集之外。")
                workspace.mkdir(parents=True, exist_ok=True)
                workspace_lock = QLockFile(str(workspace / "editor.lock"))
                workspace_lock.setStaleLockTime(0)
                if not workspace_lock.tryLock(0):
                    raise ValueError("此数据集已在另一个窗口打开。关闭那个窗口后可以继续编辑。")
                drafts = ReviewStore(
                    draft_path(workspace, migrate=True),
                    source.signature,
                    {index: entry.length for index, entry in source.episodes.items()},
                    source.states,
                )
            except (OSError, ValueError, sqlite3.Error) as error:
                self._notice("打开数据集失败", error)
                self._refresh_controls()
                return
            if self.drafts:
                self.drafts.close()
            if self.workspace_lock:
                self.workspace_lock.unlock()
            self.workspace_lock, self.source, self.drafts = workspace_lock, source, drafts
            self.lineage = lineage
            self.checks = drafts.checks()
            self.missing.clear()
            self.indexed = self.legacy_labels = False
            self.episode = self.frame = None
            self.check_view = False
            self.jump_range = None
            self.rows.clear()
            self.filter.setCurrentIndex(0)
            self.settings.setValue("recent/dataset", str(source.root))
            self.settings.setValue("recent/repo_id", source.repo_id)
            self.source_text.setText(
                f"{source.repo_id}  ·  {len(source.episodes)} 条  ·  "
                f"{source.info['total_frames']:,} 帧  ·  {source.fps} FPS"
            )
            self.source_text.setToolTip(str(source.root))
            self._populate_cameras()
            self._populate_values()
            with QSignalBlocker(self.episode_list):
                self.episode_list.clear()
                for entry in source.episodes.values():
                    item = QListWidgetItem()
                    item.setData(DATA_ROLE, entry.index)
                    self.episode_list.addItem(item)
                    self.rows[entry.index] = item
                    self._update_row(entry.index)
                selected = list(source.episodes).index(episode) if episode in source.episodes else 0
                self.episode_list.setCurrentRow(selected)
            self.search.clear()
            self.episode_list.setFocus()
            if self.episode_list.currentItem():
                self.episode_list.scrollToItem(self.episode_list.currentItem())
            self._update_draft_status()
            if source.episodes:
                self._select_episode(self.episode_list.currentItem(), frame=frame)
            else:
                self.episode = self.frame = None
                self.edit_list.clear()
                self.plot.set_data(np.empty((0, 0)), source.fps)
                self.episode_title.setText("本份标注结果已删除全部片段")
                self.task_text.setText("此分卷仍可和其他分卷一起合并。")
                self.current_frame.setText("—")
                self.position.setText("—")
                self._redraw_edits()
                self._status("已打开空分卷")

        def failed(error: Exception) -> None:
            self.opening = False
            self._refresh_controls()
            self._notice("打开数据集失败", error)

        def load() -> tuple[SourceDataset, Lineage]:
            source = SourceDataset(path, repo_id or path.name)
            return source, read_lineage(source)

        self._submit(load, ready, failed)

    def _first_search(self) -> None:
        for row in self.rows.values():
            if not row.isHidden():
                self.episode_list.setCurrentItem(row)
                self.episode_list.setFocus()
                break

    def _filter_episodes(self, *args) -> None:
        if self.lineage:
            for i in self.rows:
                self._filter_row(i)
            if self.search.text().strip() and not self.opening:
                visible = next((row for row in self.rows.values() if not row.isHidden()), None)
                if visible is not None:
                    self.episode_list.setCurrentItem(visible)
                else:
                    self._status("没有匹配项，画面仍显示先前的 Episode。")

    def _filter_row(self, i: int) -> None:
        query = self.search.text().lower().strip().removeprefix("episode").strip()
        number = i if query.startswith("#") else self.lineage.clips[i].episode
        digits = query.removeprefix("#").strip()
        matches = not digits or (len(digits) < 20 and digits.isdecimal() and int(digits) == number)
        mode = self.filter.currentData()
        if mode in STATES:
            matches &= self.drafts.states[i] == mode
        elif mode == "changed":
            matches &= bool(self.drafts.counts.get(i, (0, 0, 0))[2])
        elif mode == "gaps" and self.indexed:
            matches &= i in self.missing
        elif mode == "qc":
            matches &= any(
                not k.startswith("_") and not k.endswith("已知遮罩") for k in self.checks.get(i, {})
            )
        self.rows[i].setHidden(not matches)

    def _update_row(self, i: int) -> None:
        row = self.rows[i]
        original = self.lineage.clips[i]
        state = self.drafts.states[i]
        symbol = {"pending": "·", "flag": "!", "done": "✓"}[state]
        edited = "*" if self.drafts.counts.get(i, (0, 0, 0))[2] else " "
        issues = any(not k.startswith("_") and not k.endswith("已知遮罩") for k in self.checks.get(i, {}))
        length = self.source.episodes[i].length
        row.setText(f"{original.episode:03}  {i:03}  {length:>4}  {symbol}{edited}")
        row.setToolTip(
            f"原始 Episode {original.episode}   ·   帧 {original.span.start}–{original.span.end - 1}"
            f"\n卷内 {i}   ·   {STATES[state]}"
            + ("   ·   有质检提示" if issues else "")
            + (f"\n子任务漏标 {len(self.missing[i])} 段" if i in self.missing else "")
        )
        row.setForeground(
            QColor("#f7be78" if state == "flag" or issues else "#61dfbb" if state == "done" else "#d4e0ef")
        )
        self._filter_row(i)

    def _populate_cameras(self) -> None:
        self.skip_mask.setVisible(bool(self.source.masks))
        while self.camera_layout.count():
            item = self.camera_layout.takeAt(0)
            item.widget().deleteLater()
        self.cameras.clear()
        count = len(self.source.camera_keys)
        for i, key in enumerate(self.source.camera_keys):
            view = CameraView()
            name = key.rsplit(".", 1)[-1]
            view.title = CAMERA_NAMES.get(name, name)
            view.expand.connect(self._enlarge)
            view.setObjectName(name)
            self.cameras.append(view)
            self.camera_layout.addWidget(view, i // 2, i % 2)
        self.sync.setText(f"{count} 路同步  ·  {self.source.fps} FPS")

    def _next_visible(self) -> None:
        if not self.episode or self.frame is None:
            return
        hidden = set().union(*(v.get(self.episode.index, ()) for v in self.source.masks.values()))
        for frame in range(self.frame + 1, self.episode.length):
            if frame not in hidden:
                self.seek(frame)
                return
        self._status("本条后面没有未遮罩帧。")

    def _enlarge(self, camera: CameraView) -> None:
        if self.full_camera:
            self._restore_view()
            return
        self.full_camera = camera
        self.saved_geometry = self.saveGeometry()
        self.saved_split = self.splitter.saveState()
        for widget in (self.left, self.right, self.top, self.plot_panel):
            widget.hide()
        for unit in self.cameras:
            unit.setVisible(unit == camera)
        self.camera_layout.addWidget(camera, 0, 0, 1, 2)
        self.showFullScreen()
        self.sync.setText("双击或 Esc 返回")

    def _restore_view(self) -> None:
        if not self.full_camera:
            if self.edit_target is not None:
                self._reset_target()
            return
        for widget in (self.left, self.right, self.top, self.plot_panel):
            widget.show()
        for i, unit in enumerate(self.cameras):
            self.camera_layout.addWidget(unit, i // 2, i % 2)
            unit.show()
        self.full_camera = None
        self.showNormal()
        self.restoreGeometry(self.saved_geometry)
        self.splitter.restoreState(self.saved_split)
        self.sync.setText(f"{len(self.cameras)} 路同步  ·  {self.source.fps} FPS")

    def _populate_values(self) -> None:
        names = list(dict.fromkeys(self.source.action_names + self.source.state_names))
        self.values.setRowCount(len(names))
        self.values.setFixedHeight(min(206, max(74, 31 + 23 * len(names))))
        self.muted_channels = set()
        for row, name in enumerate(names):
            channel = QTableWidgetItem(name.removesuffix(".pos"))
            channel.setToolTip(name + "   ·   单击切换曲线")
            if row < len(self.source.action_names):
                channel.setForeground(QColor(TRACE_COLORS[row % len(TRACE_COLORS)]))
            self.values.setItem(row, 0, channel)
            for col in (1, 2):
                item = QTableWidgetItem("—")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if col == 1:
                    font = QFont(self.values.font())
                    font.setBold(True)
                    item.setFont(font)
                else:
                    item.setForeground(QColor("#b9cbdd"))
                self.values.setItem(row, col, item)
        self.action_cells = {key: names.index(key) for key in self.source.action_names}
        self.state_cells = {key: names.index(key) for key in self.source.state_names}

    def _channel(self, row: int, col: int) -> None:
        if not self.episode or col or row >= len(self.source.action_names):
            return
        self.muted_channels.symmetric_difference_update({row})
        enabled = row not in self.muted_channels
        self.plot.set_channel(row, enabled)
        self.values.item(row, 0).setForeground(
            QColor(TRACE_COLORS[row % len(TRACE_COLORS)] if enabled else "#728499")
        )

    def _select_episode(
        self, item: QListWidgetItem | None, _previous=None, *, frame: int = 0, gap_end: int | None = None
    ) -> None:
        if self.opening or not self.source or item is None:
            return
        index, source = item.data(DATA_ROLE), self.source
        self.pause()
        self.episode = None
        self.frame = None
        self.edit_target = None
        self.label_text.clear()
        self.edit_list.clear()
        self._follow(True)
        self.loop.setChecked(False)
        self.current_frame.setText("—")
        self.position.setText("—")
        for row in range(self.values.rowCount()):
            self.values.item(row, 1).setText("—")
            self.values.item(row, 2).setText("—")
        original = self.lineage.clips[index]
        self.episode_title.setText(
            f"Episode {original.episode:03}"
            + (f"   ·   卷内 {index:03}" if self.lineage.review_part or index != original.episode else "")
        )
        self.episode_title.setToolTip(item.toolTip())
        self.task_text.clear()
        self.plot.set_data(np.empty((0, 0)), source.fps)
        for camera in self.cameras:
            camera.set_image(QImage())
        self._status(f"正在读取 episode {index}…")
        self._refresh_controls()
        self.episode_request += 1
        request = self.episode_request

        def ready(result: tuple[Episode, np.ndarray, np.ndarray | None, list[dict]]) -> None:
            if request != self.episode_request:
                return
            self.episode, self.actions, self.states, self.labels = result
            self.task_text.setText(" / ".join(self.episode.metadata["tasks"]))
            self.plot.set_data(self.actions, source.fps)
            for position in self.muted_channels:
                self.plot.set_channel(position, False)
            self.review_status.setCurrentIndex(self.review_status.findData(self.drafts.states[index]))
            self._update_draft_status()
            for widget in (self.timeline, self.jump, self.start_frame, self.end_frame):
                with QSignalBlocker(widget):
                    widget.setRange(0, self.episode.length - 1)
                    widget.setValue(frame)
            self._read_edits()
            if gap_end is None:
                self.seek(frame)
            else:
                self._locate_gap(frame, gap_end)

        def failed(error: Exception) -> None:
            if request == self.episode_request:
                self._refresh_controls()
                self.episode_title.setText(f"Episode {index}  ·  数据异常")
                self._notice("读取 episode 失败", error)

        self._submit(lambda: read_episode(source, index), ready, failed)

    def _set_timeline(self, frame: int) -> None:
        with QSignalBlocker(self.timeline), QSignalBlocker(self.jump):
            self.timeline.setValue(frame)
            if not self.jump.hasFocus():
                self.jump.setValue(frame)

    def seek(self, frame: int) -> None:
        if not self.episode or self.opening:
            return
        self.playing = False
        self.requested = min(self.episode.length - 1, max(0, frame))
        self._set_timeline(self.requested)
        self.generation = self.reader.request(self.episode, self.source.fps, self.requested)
        self._refresh_controls()

    def _jump_finished(self) -> None:
        if self.episode and self.jump.value() != self.requested:
            self.seek(self.jump.value())

    def pause(self) -> None:
        self.playing = False
        self.generation = self.reader.cancel()
        if self.frame is not None:
            self.requested = self.frame
            self._set_timeline(self.frame)
        self._refresh_controls()

    def _mode_changed(self) -> None:
        if self.playing:
            self.pause()
        if self.loop.isChecked() and self.use_current.isChecked():
            self._range_mode()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "plot"):
            self.plot.setMinimumHeight(max(139, min(265, int(self.height() * 0.247))))

    def _play_spans(self) -> list[Span]:
        if not self.episode:
            return []
        region = self._span() if self.loop.isChecked() else Span(0, self.episode.length)
        if region is None:
            return []
        parts = kept_spans(self.episode.length, self.edits.cuts) if self.preview.isChecked() else [region]
        return [x.intersection(region) for x in parts if x.intersects(region)]

    def _play_from(self, start: int, *, first: bool = False) -> None:
        pieces = self._play_spans()
        if not pieces:
            self.pause()
            self._status("当前播放范围没有可预览帧，请调整选区或关闭跳过删帧。")
            return
        piece = next((s for s in pieces if s.end > start), None)
        if piece is None:
            if not first and not self.loop.isChecked():
                self.pause()
                return
            piece = pieces[0]
            start = piece.start
        start = max(piece.start, start)
        self.last_play = piece.end - 1
        self.playing = True
        self.generation = self.reader.request(
            self.episode, self.source.fps, start, self.speed.currentData(), piece.end
        )
        self._refresh_controls()

    def toggle_play(self) -> None:
        if not self.episode or self.opening:
            return
        if self.playing:
            self.pause()
        else:
            if self.loop.isChecked() and (not self._span() or self._span().length < 2):
                self._status("循环播放需要至少两帧，请在曲线上拖动选择区间。")
                self.loop.setChecked(False)
                return
            self._play_from(self.requested + int(self.frame == self.requested), first=True)

    def _change_speed(self) -> None:
        if self.playing:
            self.pause()
            self.toggle_play()

    def _display_frame(self, generation: int, frame: int, images: list[QImage]) -> None:
        if generation != self.generation or self.episode is None or self._closing:
            return
        first = self.frame is None
        self.frame = self.requested = frame
        for camera, image, key in zip(self.cameras, images, self.source.camera_keys, strict=True):
            masks = self.source.masks.get(key, {}).get(self.episode.index, ())
            camera.masked = frame in masks
            camera.badge = f"已遮罩 {len(masks)} / {self.episode.length} 帧" if masks else ""
            if any(c.start <= frame < c.end for c in self.edits.cuts):
                camera.badge = "待删除"
            camera.set_image(image)
        self._set_timeline(frame)
        self.position.setText(f"{frame / self.source.fps:.3f} s")
        original = self.lineage.clips[self.episode.index]
        self.current_frame.setText(
            f"帧 {frame} / {self.episode.length - 1}"
            + (f"  原 {frame + original.span.start}" if original.span.start else "")
        )
        self._fill_column(1, self.action_cells, self.actions[frame])
        if self.states is not None:
            self._fill_column(2, self.state_cells, self.states[frame])
        self.plot.frame = frame
        if self.use_current.isChecked():
            self._write_range(frame, frame)
        self.plot.update()
        if first:
            self._status("画面与动作同步    ·    空格播放    ← → 逐帧    双击相机放大    Ctrl+Z 撤销")
        if self.playing and frame == self.last_play:
            self._play_from(frame + 1)
        elif not self.playing:
            self._refresh_controls()

    def _fill_column(self, column: int, cells: dict[str, int], vector: np.ndarray) -> None:
        for row, value in zip(cells.values(), vector, strict=True):
            self.values.item(row, column).setText(f"{value:.4f}" if np.isfinite(value) else "—")

    def _frame_error(self, generation: int, message: str) -> None:
        if generation == self.generation:
            self.playing = False
            if self.frame is not None:
                self.requested = self.frame
                self._set_timeline(self.frame)
            self._refresh_controls()
            self._status(f"无法读取相机帧：{message}")

    def _span(self) -> Span | None:
        if self.episode and self.start_frame.value() <= self.end_frame.value():
            return Span(self.start_frame.value(), self.end_frame.value() + 1)
        return None

    def _follow(self, value: bool) -> None:
        self.use_current.setChecked(value)
        self.lock_range.setChecked(not value)
        if value:
            self.loop.setChecked(False)

    def _range_mode(self) -> None:
        self._follow(False)
        self._redraw_edits()

    def _write_range(self, a: int, b: int) -> None:
        with QSignalBlocker(self.start_frame), QSignalBlocker(self.end_frame):
            self.start_frame.setValue(a)
            self.end_frame.setValue(b)
        self._redraw_edits()

    def _manual_range(self) -> None:
        if self.playing:
            self.pause()
        self._range_mode()

    def _select_range(self, a: int, b: int) -> None:
        if self.episode:
            self._follow(False)
            self._write_range(a, b)
            self.seek(a)

    def _set_endpoint(self, which: str) -> None:
        if self.frame is None or self.playing or self.requested != self.frame:
            return
        if which == "both" and self.edit_target is not None:
            self._reset_target()
        self._follow(which == "both")
        a, b = self.start_frame.value(), self.end_frame.value()
        if which in ("both", "start"):
            a = self.frame
            b = max(b, a)
        if which in ("both", "end"):
            b = self.frame
            a = min(a, b)
        self._write_range(a, b)

    def _redraw_edits(self) -> None:
        span = self._span()
        if span:
            removed = sum(s.intersection(span).length for s in self.edits.cuts if s.intersects(span))
            self.range_text.setText(
                f"{span.length} 帧   ·   {span.start / self.source.fps:.3f} – {(span.end - 1) / self.source.fps:.3f} 秒"
                + (f"   ·   待删 {removed}" if removed else "")
            )
        else:
            self.range_text.setText("请检查起止帧" if self.episode else "—")
        self.plot.selection = span
        self.plot.cuts = self.edits.cuts if self.episode else ()
        self.plot.update()
        self._refresh_controls()

    def _editable(self) -> bool:
        return bool(
            self.episode
            and not self.opening
            and not self.exporting
            and not self.playing
            and self.frame is not None
            and self.frame == self.requested
        )

    def _refresh_controls(self, *_args) -> None:
        ready = not (self.opening or self.exporting or self.scanning)
        have = self.episode is not None and not self.opening
        active = bool(self.source and self.source.episodes)
        editable = self._editable()
        self.open_button.setEnabled(ready)
        self.episode_list.setEnabled(not self.opening)
        self.split_button.setEnabled(ready and active)
        self.merge_button.setEnabled(ready)
        self.quality_button.setEnabled(ready and active)
        self.gap_button.setEnabled(ready and active)
        protected = self.lineage is not None and not self.lineage.review_part
        self.manager_button.setEnabled(bool(ready and editable and protected))
        self.manager_button.setToolTip(
            "验证本机管理密码后可修订、移除或恢复原有标签。"
            if protected
            else "普通分卷保护原标注。请在完整合并集打开负责人纠错。"
        )
        self.as_new.setVisible(self.edit_target is not None)
        self.as_new.setEnabled(editable)
        self.current_missing.setEnabled(have)
        self.current_missing.setVisible(have)
        self.export_button.setEnabled(ready and active)
        self.light_button.setVisible(bool(self.source and self.source.provenance.get("distribution")))
        self.light_button.setEnabled(ready)
        self.export_button.setText(
            "导出标注结果" if self.lineage and self.lineage.review_part else "导出训练集"
        )
        for w in (
            self.play_button,
            self.speed,
            self.timeline,
            self.jump,
            self.back_button,
            self.next_button,
            self.preview,
            self.loop,
        ):
            w.setEnabled(have)
        self.play_button.setText("暂停" if self.playing else "播放")
        for w in (
            self.use_current,
            self.lock_range,
            self.start_frame,
            self.end_frame,
            self.set_start,
            self.set_end,
        ):
            w.setEnabled(have and not self.playing)
        for w in (
            self.label_kind,
            self.label_text,
            self.templates,
            self.review_status,
            self.done_next,
            self.cut_all,
        ):
            w.setEnabled(editable)
        self.undo_button.setEnabled(editable and self.history_flags[0])
        self.redo_button.setEnabled(editable and self.history_flags[1])
        selected = self.edit_list.currentItem()
        self.undo_item.setEnabled(bool(editable and selected and selected.data(DATA_ROLE)))
        span = self._span()
        kind = self.label_kind.currentData()
        remaining = (
            0
            if not span
            else span.length - sum(c.intersection(span).length for c in self.edits.cuts if c.intersects(span))
        )
        self.cut_range.setEnabled(bool(editable and remaining))
        self.cut_range.setText("删当前帧" if self.use_current.isChecked() else "删选区")
        valid = bool(remaining and (kind != "event" or span.length == 1))
        if kind == "task":
            valid = bool(have and sum(c.length for c in self.edits.cuts) < self.episode.length)
        self.label_button.setEnabled(bool(editable and valid and self.label_text.text().strip()))
        dest = (
            "整条"
            if kind == "task"
            else (
                "—" if not span else (str(span.start) if span.length == 1 else f"{span.start}–{span.end - 1}")
            )
        )
        self.label_button.setText(("更新" if self.edit_target is not None else "添加") + f"标签  {dest}")
        self.label_button.setToolTip(
            "事件仅支持单帧。完全删除的范围不能新增标签。" if not valid else "回车确认"
        )

    def _update_draft_status(self) -> None:
        self.draft_status.setText(
            f"已保存  v{self.drafts.revision}    ·    删 {self.drafts.removed:,} 帧    ·    {self.drafts.labels:,} 个标签"
        )
        self.review_count.setText(f"{self.drafts.done}/{len(self.source.episodes)}")
        if self.episode:
            self.review_status.setCurrentIndex(
                self.review_status.findData(self.drafts.states[self.episode.index])
            )

    def _new_item(self, text: str, span: Span, edit: tuple | None = None, color: str = "") -> None:
        item = QListWidgetItem(text)
        item.setToolTip(text)
        if edit:
            item.setData(DATA_ROLE, edit)
        item.setData(DATA_ROLE + 1, (span.start, span.end - 1))
        if color:
            item.setForeground(QColor(color))
        self.edit_list.addItem(item)

    def _read_edits(self) -> None:
        i = self.episode.index
        self.edits = self.drafts.current(i)
        self.history_flags = (self.drafts.can_move(i, False), self.drafts.can_move(i, True))
        task = self.edits.task or " / ".join(self.episode.metadata["tasks"])
        self.task_text.setText(task)
        self.task_text.setToolTip(task)
        self.label_text.setPlaceholderText("输入标签或使用预设")
        self._kind_hint()
        self.plot.labels = [
            dict(x, edit=None) for x in corrected_rows(self.labels, self.edits.corrections)
        ] + [dict(x.json(), edit=j) for j, x in enumerate(self.edits.labels)]
        missing = gaps(self.episode.length, self.labels, self.edits)
        if missing:
            self.missing[i] = missing
        else:
            self.missing.pop(i, None)
        count = sum(b - a for a, b in missing)
        kept = self.episode.length - sum(c.length for c in self.edits.cuts)
        legacy = self.source.legacy_subtasks and any(
            r["kind"] == "subtask" and r["text"] in self.source.tasks.values() for r in self.labels
        )
        self.current_missing.setText(
            "全删" if not kept else f"漏标 {count:,} 帧" if count else "旧标待核" if legacy else "已全标"
        )
        self.current_missing.setToolTip(
            "旧版可能自动填充了主任务。请用原始数据集和草稿重新拆分。"
            if legacy
            else "当前 Episode 未标子任务的保留帧数，点击查看区间"
        )
        self.current_missing.setStyleSheet("color: #ffca83" if count or legacy else "color: #72e4c5")
        self._update_row(i)
        self._tab(self.check_view)
        self._redraw_edits()

    def _tab(self, checks: bool) -> None:
        self.check_view = checks
        self.edit_tab.setChecked(not checks)
        self.check_tab.setChecked(checks)
        self.edit_list.clear()
        if not self.episode:
            return
        if checks:
            for a, b in self.missing.get(self.episode.index, []):
                self._new_item(f"{a}–{b - 1}   子任务漏标  ·  {b - a} 帧", Span(a, b), color="#ffca83")
                self.edit_list.item(self.edit_list.count() - 1).setData(DATA_ROLE + 2, True)
            report = self.checks.get(self.episode.index, {})
            for title, spans in report.items():
                if title.startswith("_"):
                    continue
                for a, b in spans:
                    self._new_item(f"{a}–{b - 1}   {title}", Span(a, b), color="#f6bf79")
            if self.episode.index not in self.checks:
                self._new_item("点顶部「质检」扫描视频和动作", Span(0, 1))
            if not self.edit_list.count():
                self._new_item("未发现提示项", Span(0, 1))
        else:
            if self.edits.task:
                self._new_item(
                    f"整条任务   {self.edits.task}", Span(0, self.episode.length), ("task", 0), "#72e4c5"
                )
            for j, cut in enumerate(self.edits.cuts):
                self._new_item(f"{cut.start}–{cut.end - 1}   删除", cut, ("cuts", j), "#ff97a2")
            for label in sorted(self.plot.labels, key=lambda row: (row["edit"] is None, row["start"])):
                j = label["edit"]
                prefix = "已纠正 " if label.get("corrected") else "原有 " if j is None else ""
                a, b = label["start"], label["end"]
                text = f"{prefix}{a}–{b - 1}   {LABEL_NAMES[label['kind']]}   {label['text']}"
                self._new_item(
                    text,
                    Span(a, b),
                    ("labels", j) if j is not None else None,
                    "#9bacc0" if j is None else "#7de6cb",
                )
        self._refresh_controls()

    def _locate(self, item: QListWidgetItem) -> None:
        if not self.episode:
            return
        a, b = item.data(DATA_ROLE + 1)
        edit = item.data(DATA_ROLE)
        if item.data(DATA_ROLE + 2):
            self._locate_gap(a, b)
        elif edit and edit[0] == "labels":
            self._edit_label(edit[1])
        elif edit and edit[0] == "task":
            self.label_kind.setCurrentIndex(self.label_kind.findData("task"))
            self.label_text.setText(self.edits.task)
            self._select_range(a, b)
        else:
            self._reset_target()
            self._select_range(a, b)

    def _open_track(self, i: int) -> None:
        row = self.plot.labels[i]
        if row["edit"] is not None:
            self._edit_label(row["edit"])
        else:
            self._reset_target()
            self._select_range(row["start"], row["end"] - 1)

    def _edit_label(self, j: int) -> None:
        label = self.edits.labels[j]
        self._select_range(label.span.start, label.span.end - 1)
        self.label_kind.setCurrentIndex(self.label_kind.findData(label.kind))
        self.edit_target = j
        self.label_text.setText(label.text)
        self._kind_hint()

    def _new_label_mode(self) -> None:
        self.edit_target = None
        self._kind_hint()
        self._refresh_controls()
        self.label_text.setFocus()

    def _reset_target(self) -> None:
        self.edit_target = None
        self.label_text.clear()
        self.templates.setCurrentIndex(0)
        self._kind_hint()

    def _fill_templates(self) -> None:
        self.templates.clear()
        self.templates.addItem("常用标签")
        for title, value in self.library:
            self.templates.addItem(title, value)

    def _template(self, i: int) -> None:
        if i > 0:
            self.label_text.setText(self.templates.itemData(i))
            self.label_text.setToolTip(self.templates.itemData(i))

    def _library(self) -> None:
        dialog = LabelLibrary(self, self.library)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.library = dialog.values()
            self.settings.setValue("library", json.dumps(self.library, ensure_ascii=False))
            self.settings.sync()
            self._fill_templates()

    def _kind_changed(self) -> None:
        self.edit_target = None
        self._kind_hint()
        self._refresh_controls()

    def _kind_hint(self) -> None:
        kind = self.label_kind.currentData()
        hints = {
            "subtask": "子任务写入语言列，标准 π0.5 使用整条任务。",
            "task": "修改整条任务将更新训练用 task 指令。",
            "event": "单帧语言事件，选择一帧后添加。",
            "note": "质检备注仅供审核，不写入训练指令。",
        }
        self.help_line.setText(
            "更新会替换旧标签。可点「改为新增」保留旧段。" if self.edit_target is not None else hints[kind]
        )

    def _manager_auth(self) -> bool:
        if not self.manager_button.isEnabled():
            return False
        try:
            dialog = PasswordDialog(self, ManagerPassword(self.data_dir))
            result = dialog.exec()
            dialog.deleteLater()
            return result == QDialog.DialogCode.Accepted
        except (OSError, ValueError, sqlite3.Error) as error:
            self._notice("管理密码验证失败", error)
            return False

    def _correct_inherited(self) -> None:
        if not self.manager_button.isEnabled() or not self._ready_to_write():
            return
        originals = [label for row in self.labels if (label := inherited_label(row)) is not None]
        if not originals:
            QMessageBox.information(
                self,
                "当前条没有可纠正的原标签",
                "在「编辑」列表里可以直接修改本机草稿。已导出或合并的原有子任务、质检备注和普通语言事件可在此纠错。",
            )
            return
        if not self._manager_auth():
            return
        dialog = CorrectionDialog(self, originals)
        dialog.exec()
        dialog.deleteLater()
        self._status("负责人纠错已上锁。已保存的修改可撤销，导出新数据集后生效。")

    def _save_edits(
        self, edits: dict, message: str, status: str | None = None, *, manager: bool = False
    ) -> bool:
        if not self._editable():
            return False
        i = self.episode.index
        try:
            if manager and self.lineage.review_part:
                raise ValueError("请在完整数据集中纠错。")
            if not manager:
                updated = parse_edits(edits, self.episode.length)
                inherited = corrected_rows(self.labels, self.edits.corrections)
                for label in set(updated.labels).difference(self.edits.labels):
                    if label.kind == "subtask" and any(
                        row["kind"] == "subtask" and label.span.intersects(Span(row["start"], row["end"]))
                        for row in inherited
                    ):
                        raise ValueError(
                            "与受保护的原标签重叠。请在空白处添加，或由负责人在完整数据集中纠错。"
                        )
            self.drafts.write(i, edits, status, manager=manager)
        except (ValueError, OSError, sqlite3.Error) as exc:
            self._notice("无法保存草稿", exc)
            return False
        self._changed(message)
        return True

    def _changed(self, message: str) -> None:
        self._reset_target()
        self._read_edits()
        self._update_draft_status()
        self._status(message)
        for camera, key in zip(self.cameras, self.source.camera_keys, strict=True):
            masks = self.source.masks.get(key, {}).get(self.episode.index, ())
            camera.badge = (
                "待删除"
                if any(s.start <= self.frame < s.end for s in self.edits.cuts)
                else f"已遮罩 {len(masks)} / {self.episode.length} 帧"
                if masks
                else ""
            )
            camera.update()

    def _review(self) -> None:
        self._save_edits(self.edits.json(), "审核状态已保存", self.review_status.currentData())

    def _done_next(self) -> None:
        row = self.episode_list.currentRow()
        if self._save_edits(self.edits.json(), "审核状态已保存", "done"):
            for k in range(row + 1, self.episode_list.count()):
                if not self.episode_list.item(k).isHidden():
                    self.episode_list.setCurrentRow(k)
                    return
            self._status("已到当前列表最后一条。")

    def _history(self, redo: bool) -> None:
        if self._editable():
            try:
                protected = self.drafts.protected_move(self.episode.index, redo)
                if protected and not self._manager_auth():
                    return
                self.drafts.move(self.episode.index, redo, manager=protected)
                self._changed("已重做" if redo else "已撤销")
            except (ValueError, sqlite3.Error) as exc:
                self._notice("草稿历史", exc)

    def _delete_all(self) -> None:
        if self._editable():
            self._delete(Span(0, self.episode.length))

    def _delete_selection(self) -> None:
        if self._span() and self._editable():
            self._delete(self._span())

    def _delete(self, span: Span) -> None:
        affected = sum(Span(r["start"], r["end"]).intersects(span) for r in self.plot.labels)
        if affected or span.length == self.episode.length or span.length > 1:
            if (
                QMessageBox.question(
                    self,
                    "确认标记删除",
                    f"标记删除第 {span.start}–{span.end - 1} 帧？"
                    f"\n涉及 {affected} 个标签。导出仅保留未删部分，草稿中可以撤销。"
                    "\n连续片段会分别成为新的 Episode。",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                != QMessageBox.StandardButton.Yes
            ):
                return
        edits = self.edits.json()
        edits["cuts"].append(span.json())
        self._save_edits(edits, "已标记删除。勾选「跳过删帧」可预览。")

    def _resize_label(self, j: int, a: int, b: int) -> None:
        if not self._editable():
            self._status("请在暂停后调整草稿标签。")
            return
        edits = self.edits.json()
        value = edits["labels"][j]
        value.update(start=a, end=b + 1)
        if self._check_span(Span(a, b + 1), value["kind"]) and self._save_edits(edits, "标签范围已更新"):
            self._select_range(a, b)

    def _check_span(self, span: Span, kind: str) -> bool:
        left = span.length - sum(c.intersection(span).length for c in self.edits.cuts if c.intersects(span))
        if not left:
            self._status("该范围将全部删除，请先恢复帧。")
            return False
        if kind == "event" and any(
            x.get("style") == "interjection" and x["start"] == span.start
            for x in corrected_rows(self.labels, self.edits.corrections)
        ):
            self._status("此帧已有原始语言干预事件，不能覆盖。")
            return False
        if left != span.length and kind != "task":
            return (
                QMessageBox.question(self, "选区内有删帧", f"只有 {left} 帧会保留标签。继续保存？")
                == QMessageBox.StandardButton.Yes
            )
        return True

    def _add_label(self) -> None:
        if not self._editable() or not self.label_button.isEnabled():
            return
        edits = self.edits.json()
        kind = self.label_kind.currentData()
        text = self.label_text.text().strip()
        if kind == "task":
            edits["task"] = text
        else:
            span = self._span()
            if not span or not self._check_span(span, kind):
                return
            label = {**span.json(), "kind": kind, "text": text}
            if self.edit_target is None:
                edits["labels"].append(label)
            else:
                edits["labels"][self.edit_target] = label
        if self._save_edits(edits, "标签已保存"):
            self.episode_list.setFocus()

    def _undo(self) -> None:
        item = self.edit_list.currentItem()
        if item and item.data(DATA_ROLE):
            key, i = item.data(DATA_ROLE)
            edits = self.edits.json()
            if key == "task":
                edits["task"] = ""
            else:
                edits[key].pop(i)
            self._save_edits(edits, "已移除草稿编辑")

    def _locate_gap(self, a: int, b: int) -> None:
        self._reset_target()
        self.label_kind.setCurrentIndex(self.label_kind.findData("subtask"))
        self._select_range(a, b)
        self._status(f"已选中第 {a}–{b} 帧，可直接补标子任务。")

    def _with_subtasks(self, then: Callable[[], None]) -> None:
        if self.indexed:
            then()
            return
        if not self.gap_button.isEnabled():
            return
        source = self.source
        self.scanning = True
        self.stop_scan.clear()
        self.cancel_scan.show()
        self.progress.setValue(0)
        self.progress.show()
        self._refresh_controls()

        def finish() -> None:
            self.scanning = False
            self.cancel_scan.hide()
            self.progress.hide()
            self._refresh_controls()

        def failed(error: Exception) -> None:
            finish()
            if self.filter.currentData() == "gaps" and not self.indexed:
                self.filter.setCurrentIndex(0)
            if isinstance(error, InterruptedError):
                self._status("已停止子任务检查。")
            else:
                self._notice("子任务检查失败", error)

        def ready(index: dict) -> None:
            try:
                # The user may have edited a draft while the worker read the source.
                self.missing = missing_subtasks(source, index, self.drafts.snapshot())
                tasks = set(source.tasks.values())
                self.legacy_labels = bool(
                    source.legacy_subtasks
                    and any(row["text"] in tasks for labels in index.values() for row in labels)
                )
            except (ValueError, sqlite3.Error) as error:
                failed(error)
                return
            self.indexed = True
            for i in self.rows:
                self._update_row(i)
            finish()
            self._status(self._coverage_summary())
            then()

        self._submit(lambda: index_subtasks(source, self.stop_scan, self.export_progress.emit), ready, failed)

    def _coverage_summary(self) -> str:
        total = self.source.info["total_frames"] - self.drafts.removed
        missing = gap_count(self.missing)
        if not total:
            return "没有待导出的帧"
        if self.legacy_labels:
            return f"已识别 {missing:,} 帧漏标。旧版可能有自动填充，请用原始草稿核对。"
        return (
            f"子任务已标 {total - missing:,} / {total:,} 帧   ·   {len(self.missing)} 条漏标 {missing:,} 帧"
            if missing
            else f"子任务已覆盖全部 {total:,} 帧"
        )

    def _filter_gaps(self, *_args) -> None:
        if self.filter.currentData() == "gaps":
            if not self.indexed and not self.gap_button.isEnabled():
                self.filter.setCurrentIndex(0)
                return
            self._with_subtasks(self._select_missing)

    def _select_missing(self) -> None:
        if self.filter.currentData() == "gaps":
            self._first_search()
            self._tab(True)
            self._status(self._coverage_summary())

    def _gap_dialog(self) -> None:
        if self.gap_button.isEnabled():
            if self.playing:
                self.pause()
            self._with_subtasks(self._show_gaps)

    def _show_gaps(self) -> None:
        if self.playing:
            self.pause()
        dialog = SubtaskDialog(
            self,
            self.missing,
            self.lineage,
            self.source.fps,
            self.source.info["total_frames"] - self.drafts.removed,
            self.legacy_labels,
        )
        choice = dialog.exec()
        filter_only = dialog.filter_only
        row = dialog.table.currentIndex().row()
        target = dialog.model.ranges[row] if row >= 0 else None
        dialog.deleteLater()
        if choice != QDialog.DialogCode.Accepted or not self._ready_to_write():
            return
        self.search.clear()
        if filter_only:
            self.filter.setCurrentIndex(self.filter.findData("gaps"))
            self._select_missing()
            return
        if target is None:
            return
        i, a, b = target
        self.filter.setCurrentIndex(0)
        with QSignalBlocker(self.episode_list):
            self.episode_list.setCurrentItem(self.rows[i])
            self.episode_list.scrollToItem(self.rows[i])
        self._tab(True)
        if self.episode and self.episode.index == i:
            self._locate_gap(a, b - 1)
        else:
            self._select_episode(self.rows[i], frame=a, gap_end=b - 1)

    def _scan_dialog(self) -> None:
        if not self.quality_button.isEnabled():
            return
        self.pause()
        dialog = CheckDialog(self)
        if self.episode is None:
            dialog.mode.setCurrentIndex(1)
            dialog.mode.setEnabled(False)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            indices = (
                list(self.source.episodes)
                if dialog.mode.currentIndex() or not self.episode
                else [self.episode.index]
            )
            self.begin_scan(indices, dialog.limits())

    def begin_scan(self, indices: list[int], limits: Limits) -> None:
        if self.exporting or self.opening or self.scanning:
            return
        self.scanning = True
        self.stop_scan.clear()
        self.cancel_scan.show()
        self.progress.setValue(0)
        self.progress.show()
        self._refresh_controls()
        source = self.source

        def finish() -> None:
            self.scanning = False
            self.cancel_scan.hide()
            self.progress.hide()
            self._refresh_controls()

        def ready(results: dict) -> None:
            finish()
            try:
                self.drafts.save_checks(results)
            except sqlite3.Error as exc:
                self._notice("无法保存质检结果", exc)
                return
            self.checks.update(results)
            count = 0
            for i, report in results.items():
                self._update_row(i)
                count += sum(
                    len(v) for k, v in report.items() if not k.startswith("_") and not k.endswith("已知遮罩")
                )
            self._tab(True)
            self._status(
                f"已检查 {len(results)} 条，发现 {count} 个提示区间。点右侧记录定位，左侧可筛选「质检提示」。"
            )

        def failed(exc: Exception) -> None:
            finish()
            if isinstance(exc, InterruptedError):
                self._status("已停止本次质检，原结果保留。")
            else:
                self._notice("质检失败", exc)

        self._submit(
            lambda: scan(source, indices, limits, self.stop_scan, self.export_progress.emit), ready, failed
        )

    def _light_dialog(self) -> None:
        if not self.light_button.isEnabled():
            return
        self.pause()
        if not self._ready_to_write():
            return
        if not self.indexed:
            self._with_subtasks(self._light_dialog)
            return
        if self.missing or self.legacy_labels:
            answer = QMessageBox.question(
                self,
                "子任务检查",
                self._coverage_summary() + "\n保留当前标注并继续回传？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._show_gaps()
                return
        destination = Path(self._destination()) / (self._name("-review") + ".lrreview.json")
        filename = QFileDialog.getSaveFileName(
            self, "另存轻量回传文件", str(destination), "轻量回传 (*.lrreview.json)"
        )[0]
        if filename:
            path = Path(filename)
            if not path.name.lower().endswith(".lrreview.json"):
                path = path.with_name(path.name + ".lrreview.json")
            try:
                write_return(self.source, self.drafts.snapshot(), path)
                self._status(f"已写入轻量回传文件   {path}")
                QMessageBox.information(
                    self,
                    "轻量回传已保存",
                    f"只需发回这个文件。\n{path}\n已检查 {self.drafts.done}/{len(self.source.episodes)} 条。",
                )
            except (OSError, ValueError) as error:
                self._notice("无法保存回传文件", error)

    def begin_return_merge(
        self, folder: Path, name: str, paths: list[Path], allow_partial: bool = False
    ) -> None:
        if not self.merge_button.isEnabled() or not self.source:
            return
        source, snapshot = self.source, self.drafts.snapshot()

        def work() -> dict:
            from ..returns import restore_returns

            return restore_returns(
                source, snapshot, paths, folder, name, self.export_progress.emit, allow_partial=allow_partial
            )

        self._start_write(folder, "核对分发基线与回传范围…", "回传合并失败", work, self._export_ready)

    def _name(self, suffix: str) -> str:
        value = self.source.repo_id.rsplit("/", 1)[-1] if self.source else "lerobot"
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-_") or "lerobot"
        return stem[: 80 - len(suffix)] + suffix

    def _ready_to_write(self) -> bool:
        if self.label_text.text().strip():
            if (
                self.edit_target is not None
                and self.edits.labels[self.edit_target].text == self.label_text.text().strip()
            ):
                return True
            QMessageBox.information(
                self, "尚有未确认的标签", "请先确认标签或清空输入框，再进行导出、拆分或回传。"
            )
            return False
        return True

    def _destination(self) -> str:
        default = self.source.root.parent if self.source else Path.home()
        return self.settings.value("recent/export", str(default))

    def _split_dialog(self) -> None:
        if not self.split_button.isEnabled() or not self._ready_to_write():
            return
        self.pause()
        dialog = SplitDialog(self, tuple(self.source.episodes), self._name("-parts"), self._destination())
        if dialog.exec() == QDialog.DialogCode.Accepted:
            folder, name = dialog.destination.value()
            self.begin_split(folder, name, dialog.groups)

    def _merge_dialog(self) -> None:
        if not self.merge_button.isEnabled() or not self._ready_to_write():
            return
        self.pause()
        dialog = MergeDialog(self, self._name("-merged"), self._destination())
        if dialog.exec() == QDialog.DialogCode.Accepted:
            folder, name = dialog.destination.value()
            if dialog.lightweight:
                self.begin_return_merge(folder, name, dialog.paths(), dialog.partial.isChecked())
            else:
                self.begin_merge(folder, name, dialog.paths(), dialog.partial.isChecked())

    def begin_split(self, folder: Path, name: str, ranges: list[tuple[int, ...]]) -> None:
        if not self.split_button.isEnabled():
            return
        source, snapshot = self.source, self.drafts.snapshot()

        def work() -> dict:
            from ..partition import split_dataset

            return split_dataset(source, snapshot, ranges, folder, name, self.export_progress.emit)

        def ready(result: dict) -> None:
            self._status(f"已拆分 {len(result['parts'])} 份，共 {result['frames']:,} 帧")
            self._show_split(result)

        self._start_write(folder, "正在准备拆分…", "拆分失败", work, ready)

    def begin_merge(self, folder: Path, name: str, paths: list[Path], allow_partial: bool = False) -> None:
        if not self.merge_button.isEnabled():
            return

        def inspect() -> tuple[list[SourceDataset], dict[str, dict]]:
            parts = [SourceDataset(path, path.name) for path in paths]
            drafts = {}
            for part in parts:
                snapshot = local_snapshot(self.data_dir, part.root, part.signature, part.states)
                if snapshot:
                    drafts[part.signature] = snapshot
            return parts, drafts

        def choose(result: tuple[list[SourceDataset], dict[str, dict]]) -> None:
            parts, drafts = result
            if drafts:
                prompt = QMessageBox(self)
                prompt.setWindowTitle("合并前核对本机草稿")
                prompt.setTextFormat(Qt.TextFormat.PlainText)
                prompt.setText(f"{len(drafts)} 份分卷有本机草稿。仅合并文件会忽略这些修改。")
                details = []
                for part in parts:
                    if (draft := drafts.get(part.signature)) is not None:
                        rows = list(draft["episodes"].values())
                        labels = sum(len(p.get("labels", [])) + bool(p.get("task")) for p in rows)
                        cuts = sum(s["end"] - s["start"] for p in rows for s in p.get("cuts", []))
                        details.append(
                            f"{part.root.name}\n草稿 v{draft['revision']}    ·    {labels} 个标签    ·    待删 {cuts} 帧"
                        )
                prompt.setInformativeText("\n\n".join(details[:4]) + "\n\n合并只生成新目录，原文件保持不变。")
                if len(details) > 4:
                    prompt.setDetailedText("\n".join(details))
                include = prompt.addButton("带入本机草稿", QMessageBox.ButtonRole.AcceptRole)
                files = prompt.addButton("仅合并文件", QMessageBox.ButtonRole.ActionRole)
                cancel = prompt.addButton("取消", QMessageBox.ButtonRole.RejectRole)
                prompt.setDefaultButton(include)
                prompt.setEscapeButton(cancel)
                prompt.exec()
                if prompt.clickedButton() == files:
                    drafts = {}
                elif prompt.clickedButton() != include:
                    self._status("已取消合并，未写入文件。")
                    return

            def work() -> dict:
                from ..partition import merge_dataset

                return merge_dataset(
                    parts,
                    folder,
                    name,
                    self.export_progress.emit,
                    allow_partial=allow_partial,
                    local_drafts=drafts,
                )

            self._start_write(folder, "正在合并分卷…", "合并失败", work, self._export_ready)

        self._start_write(folder, "正在核对分卷来源与本机草稿…", "合并失败", inspect, choose)

    def _export_dialog(self) -> None:
        if not self.export_button.isEnabled() or not self._ready_to_write():
            return
        self.pause()
        if not self.indexed:
            self._with_subtasks(self._export_dialog)
            return
        dialog = QDialog(self)
        review = self.lineage.review_part
        dialog.setWindowTitle("导出标注结果" if review else "导出训练集")
        dialog.setMinimumWidth(480)
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        name = QLineEdit(self._name("-reviewed" if review else "-edited"))
        name.setMaxLength(80)
        folder = QLineEdit(self._destination())
        folder.setReadOnly(True)
        chooser = QHBoxLayout()
        chooser.addWidget(folder, 1)

        def browse() -> None:
            selection = QFileDialog.getExistingDirectory(dialog, "选择导出位置", folder.text())
            if selection:
                folder.setText(selection)

        chooser.addWidget(button("选择…", browse))
        form.addRow("新数据集名称", name)
        form.addRow("导出位置", chooser)
        layout.addLayout(form)
        layout.addWidget(
            heading(
                f"草稿版本 {self.drafts.revision}  ·  已检查 {self.drafts.done}/{len(self.source.episodes)} 条",
                "accent",
            )
        )
        coverage = heading(self._coverage_summary(), "accent")
        layout.addWidget(coverage)
        if self.missing or self.legacy_labels:
            coverage.setStyleSheet("color: #ffca83")
            inspect = button("返回查看漏标区间", lambda: dialog.done(2))
            layout.addWidget(inspect)
        description = (
            "把导出的分卷文件夹交给合并人。标签和原始顺序都记录在里面。"
            if review
            else "保留的连续片段会自动形成 episode，源数据保持只读。"
        )
        help_text = heading(description, "muted")
        help_text.setWordWrap(True)
        layout.addWidget(help_text)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(
            "保留空白并导出" if self.missing else "开始导出"
        )
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        name.selectAll()
        choice = dialog.exec()
        if choice == 2:
            self._show_gaps()
        elif choice == QDialog.DialogCode.Accepted:
            self.begin_export(Path(folder.text()), name.text().strip())

    def begin_export(self, folder: Path, name: str) -> None:
        if not self.source or not self.drafts or self.exporting or self.opening or self.scanning:
            return
        source = self.source
        try:
            folder = folder.resolve(strict=True)
            if not folder.is_dir() or folder.is_relative_to(source.root):
                raise ValueError("请选择源数据集之外的导出目录。")
        except (OSError, ValueError) as error:
            self._notice("无法导出", error)
            return
        snapshot = self.drafts.snapshot()

        def work() -> dict:
            from ..export import export_dataset

            return export_dataset(source, snapshot, folder, name, self.export_progress.emit)

        self._start_write(folder, "正在准备导出…", "导出失败", work, self._export_ready)

    def _start_write(
        self,
        folder: Path,
        message: str,
        error_title: str,
        work: Callable,
        success: Callable,
    ) -> None:
        if self.source and folder.resolve().is_relative_to(self.source.root):
            self._notice(error_title, ValueError("请在当前源数据集之外选择导出位置。"))
            return
        self.pause()
        self.exporting = True
        self.progress.setValue(0)
        self.progress.show()
        self._status(message, force=True)
        self.settings.setValue("recent/export", str(folder))
        self._refresh_controls()

        def ready(result: dict) -> None:
            self._finish_export()
            success(result)

        def failed(error: Exception) -> None:
            self._finish_export()
            self._notice(error_title, error)

        self._submit(work, ready, failed)

    def _export_ready(self, result: dict) -> None:
        self._status(f"已生成 {result['episodes']} 条 episode、{result['frames']:,} 帧")
        self._show_export(result)

    def _progress(self, fraction: float, text: str) -> None:
        self.progress.setValue(round(fraction * 1000))
        self._status(text, force=True)

    def _finish_export(self) -> None:
        self.exporting = False
        self.progress.hide()
        self._refresh_controls()

    def _show_split(self, result: dict) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("拆分完成")
        dialog.setMinimumWidth(540)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            heading(f"{len(result['parts'])} 份 · {result['episodes']} 条 episode · {result['frames']:,} 帧")
        )
        layout.addWidget(heading("请分发完整文件夹。轻量回收前保留原数据集与当前草稿。", "muted"))
        listing = QListWidget()
        for part in result["parts"]:
            listing.addItem(
                f"{part['folder']}  ·  episode {part['episode_start']}–{part['episode_end']}"
                f"  ·  子任务未标 {part['unlabeled_frames']:,} 帧"
            )
        layout.addWidget(listing)
        buttons = QHBoxLayout()
        buttons.addWidget(
            button("打开分卷目录", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(result["root"])))
        )
        buttons.addStretch()
        buttons.addWidget(button("完成", dialog.accept, "primary"))
        layout.addLayout(buttons)
        dialog.exec()

    def _show_export(self, result: dict) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("导出完成")
        dialog.setMinimumWidth(530)
        layout = QVBoxLayout(dialog)
        layout.addWidget(heading(f"{result['episodes']} 条 episode  ·  {result['frames']:,} 帧"))
        if result.get("unlabeled_frames"):
            warning = heading(
                f"子任务未标 {result['unlabeled_frames']:,} 帧，已保留空白。打开结果点「查漏标」可定位。"
            )
            warning.setStyleSheet("color: #ffca83")
            layout.addWidget(warning)
        if result.get("revision") is not None:
            layout.addWidget(heading(f"已写入草稿版本 {result['revision']}   ·   原始数据保持只读", "accent"))
        arguments = f'--dataset.repo_id="{result["repo_id"]}"\n--dataset.root="{result["root"]}"'
        if result.get("missing_frames"):
            layout.addWidget(
                heading(
                    f"已按原始顺序合并收到的分卷，还有 {result['missing_frames']:,} 帧的范围未收齐。", "muted"
                )
            )
        if not result["frames"]:
            layout.addWidget(heading("此分卷的帧均已删除。请将整个文件夹交给合并人。", "muted"))
        details = QPlainTextEdit(arguments if result["frames"] else result["root"])
        details.setReadOnly(True)
        details.setMaximumHeight(90)
        layout.addWidget(details)
        buttons = QHBoxLayout()
        if result["frames"]:
            buttons.addWidget(
                button("复制训练参数", lambda: QApplication.clipboard().setText(arguments.replace("\n", " ")))
            )
        buttons.addWidget(
            button("打开导出文件夹", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(result["root"])))
        )
        buttons.addStretch()
        buttons.addWidget(button("完成", dialog.accept, "primary"))
        layout.addLayout(buttons)
        dialog.exec()

    def _status(self, text: str, *, force: bool = False) -> None:
        if not (self.exporting or self.scanning) or force:
            self.message.setText(text)
            self.message.setToolTip(text)

    def _notice(self, title: str, error: Exception) -> None:
        self._status(title)
        QMessageBox.warning(self, title, str(error))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.exporting:
            self._status("正在写入数据集，请在完成后关闭窗口。", force=True)
            event.ignore()
            return
        self._closing = True
        self.stop_scan.set()
        self._restore_view()
        self.settings.setValue("splitter", self.splitter.saveState())
        self._executor.shutdown(wait=True, cancel_futures=True)
        if self.drafts:
            self.drafts.close()
        self.reader.close()
        if self.workspace_lock:
            self.workspace_lock.unlock()
        self.settings.sync()
        event.accept()
