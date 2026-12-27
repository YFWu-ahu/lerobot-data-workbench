"""Run the LeRobot workbench as a native application."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from .window import Workbench


def main() -> int:
    parser = argparse.ArgumentParser(description="LeRobot v3 数据工作台 Windows 桌面版")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--repo-id")
    parser.add_argument("--episode", type=int)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--app-data", type=Path)
    args = parser.parse_args()
    app = QApplication([sys.argv[0]])
    # Share the v0.3 draft directory and lock so existing manual work survives this patch.
    app.setApplicationName("LeRobotPostprocess-v0.3")
    app.setApplicationVersion("0.3.2")
    app.setOrganizationName("LeRobot")
    app.setStyle("Fusion")
    assets = Path(__file__).parent
    app.setStyleSheet((assets / "theme.qss").read_text(encoding="utf-8"))
    if (assets / "app.ico").is_file():
        app.setWindowIcon(QIcon(str(assets / "app.ico")))
    data_dir = args.app_data or Path(
        QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    )
    data_dir = data_dir.resolve()
    if args.dataset and data_dir.is_relative_to(args.dataset.resolve()):
        parser.error("应用数据目录必须位于源数据集之外。")
    data_dir.mkdir(parents=True, exist_ok=True)
    if sys.stdout is None or sys.stderr is None:
        stream = (data_dir / "desktop.log").open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream
    logging.basicConfig(
        filename=data_dir / "workbench.log",
        encoding="utf-8",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    def report_exception(kind: type, value: Exception, traceback: object) -> None:
        logging.error("Desktop exception", exc_info=(kind, value, traceback))
        sys.__excepthook__(kind, value, traceback)

    sys.excepthook = report_exception
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_CACHE"] = str(data_dir / "validation-cache")
    os.environ.setdefault("OMP_NUM_THREADS", "4")

    window = Workbench(data_dir)
    window.setWindowIcon(app.windowIcon())
    bounds = window.screen().availableGeometry()
    window.resize(min(window.width(), bounds.width() - 32), min(window.height(), bounds.height() - 42))
    window.show()
    if args.dataset:
        QTimer.singleShot(0, lambda: window.open_source(args.dataset, args.repo_id, args.episode, args.frame))
    else:
        recent = window.settings.value("recent/dataset", "")
        if recent and Path(recent).is_dir():
            repo_id = window.settings.value("recent/repo_id", "")
            QTimer.singleShot(
                0, lambda: window.open_source(Path(recent), repo_id or None, args.episode, args.frame)
            )
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
