"""Per-dataset transactional desktop drafts. The source dataset is always read-only."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from .edits import EpisodeEdits, parse_edits

STATES = {"pending": "未检查", "done": "已检查", "flag": "需复核"}
DEFAULT_LABELS = [
    ("接近方块", "Approach the cube"),
    ("对准方块", "Align with the cube"),
    ("抓取方块", "Grasp the cube"),
    ("抬起方块", "Lift the cube"),
    ("移向盒子", "Move the cube to the box"),
    ("释放方块", "Release the cube"),
    ("机械臂复位", "Return to the initial position"),
]


def validate_library(rows: object) -> list[tuple[str, str]]:
    if not isinstance(rows, list) or len(rows) > 2000:
        raise ValueError("标签库应为不超过 2000 行的列表。")
    out = []
    for row in rows:
        if (
            not isinstance(row, (list, tuple))
            or len(row) != 2
            or not all(isinstance(value, str) and 0 < len(value.strip()) <= 500 for value in row)
        ):
            raise ValueError("每行都要填写显示名称及写入内容，最多 500 字。")
        out.append((row[0].strip(), row[1].strip()))
    if len({r[0] for r in out}) != len(out):
        raise ValueError("标签名称不能重复。")
    return out


def library_file(path: Path) -> list[tuple[str, str]]:
    if path.stat().st_size > 10_000_000:
        raise ValueError("标签库文件太大。")
    return validate_library(json.loads(path.read_text(encoding="utf-8-sig")))


def write_new_json(path: Path, data: object) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def draft_folder(data_dir: Path, root: Path, signature: str) -> Path:
    key = hashlib.sha256(os.path.normcase(str(root)).encode("utf-8")).hexdigest()[:16]
    return data_dir / "drafts" / key / signature[:16]


def draft_path(folder: Path, *, migrate: bool = False) -> Path:
    """Fork once so v0.3.1 cannot silently discard new correction records."""
    current = folder / "review-v032.sqlite"
    old = folder / "review.sqlite"
    if current.exists() or not old.is_file():
        return current
    if not migrate:
        return old
    # Caller holds editor.lock. SQLite backup includes committed transactions from the WAL.
    staging = folder / f".upgrade-{uuid4().hex}.sqlite"
    try:
        with (
            closing(sqlite3.connect(old.as_uri() + "?mode=ro", uri=True)) as src,
            closing(sqlite3.connect(staging)) as dest,
        ):
            src.backup(dest)
            dest.execute("PRAGMA journal_mode=DELETE")
            if dest.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise ValueError("旧草稿校验失败，未更改原工作区。")
        staging.rename(current)
    finally:
        staging.unlink(missing_ok=True)
    return current


def local_snapshot(data_dir: Path, root: Path, signature: str, states: dict[str, str]) -> dict | None:
    """Read a consistent, committed snapshot of an exact local part version for opt-in merging."""
    path = draft_path(draft_folder(data_dir, root, signature))
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        db.execute("BEGIN")
        stored, rev = db.execute("SELECT source,rev FROM meta WHERE id=1").fetchone()
        if stored != signature:
            raise ValueError(f"{root.name} 的本机草稿与数据集版本不匹配。")
        current = dict(states)
        edits = {}
        for ep, raw, state, edited in db.execute("SELECT ep,payload,status,edited FROM items"):
            current[str(ep)] = state
            if edited:
                edits[str(ep)] = json.loads(raw)
        if not edits and all(states.get(k, "pending") == v for k, v in current.items()):
            return None
        return {"source": signature, "revision": rev, "episodes": edits, "states": current}


class ReviewStore:
    def __init__(self, path: Path, signature: str, lengths: dict[int, int], initial: dict) -> None:
        self.signature = signature
        self.lengths = lengths
        self.initial = {int(k): value for k, value in initial.items()}
        if any(i not in lengths or value not in STATES for i, value in self.initial.items()):
            raise ValueError("审核状态与 episode 清单不符。")
        self.db = sqlite3.connect(path, timeout=2)
        try:
            self.db.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=FULL;
                CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY, source TEXT, rev INTEGER);
                CREATE TABLE IF NOT EXISTS items (
                    ep INTEGER PRIMARY KEY, payload TEXT, status TEXT, removed INTEGER, labels INTEGER, edited INTEGER);
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY, ep INTEGER, before_json TEXT, after_json TEXT, undone INTEGER);
                CREATE INDEX IF NOT EXISTS history_ep ON history(ep,undone,id);
                CREATE TABLE IF NOT EXISTS checks (ep INTEGER PRIMARY KEY, result TEXT);
            """)
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO meta VALUES(1,?,0)", (signature,))
                stored, self.revision = self.db.execute("SELECT source,rev FROM meta WHERE id=1").fetchone()
                if signature != stored:
                    raise ValueError("工作区与数据集版本不匹配。")
            self.states = {i: self.initial.get(i, "pending") for i in lengths}
            self.counts = {}
            self.removed = self.labels = 0
            for ep, status, removed, labels, edited in self.db.execute(
                "SELECT ep,status,removed,labels,edited FROM items"
            ):
                self.states[ep] = status
                self.counts[ep] = (removed, labels, edited)
                self.removed += removed
                self.labels += labels
            self.done = sum(v == "done" for v in self.states.values())
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self.db.close()

    def current(self, ep: int) -> EpisodeEdits:
        row = self.db.execute("SELECT payload FROM items WHERE ep=?", (ep,)).fetchone()
        return parse_edits(json.loads(row[0]), self.lengths[ep]) if row else EpisodeEdits()

    def _value(self, ep: int, edits: EpisodeEdits, status: str) -> str:
        return json.dumps([edits.json(), status], ensure_ascii=False)

    def write(self, ep: int, payload: dict, status: str | None = None, *, manager: bool = False) -> None:
        now = parse_edits(payload, self.lengths[ep])
        old = self.current(ep)
        if now.corrections != old.corrections and not manager:
            raise ValueError("修改原有标签需要验证负责人密码。")
        current = self.states[ep]
        if status is None:
            status = "pending" if current == "done" and old != now else current
        if status not in STATES:
            raise ValueError("未知审核状态。")
        if now == old and status == current:
            return
        before = self._value(ep, old, current)
        after = self._value(ep, now, status)
        with self.db:
            self.db.execute("DELETE FROM history WHERE ep=? AND undone=1", (ep,))
            self.db.execute("INSERT INTO history VALUES(NULL,?,?,?,0)", (ep, before, after))
            counts = self._write(ep, now, status)
        self._commit(ep, status, counts)

    def _write(self, ep: int, edits: EpisodeEdits, status: str) -> tuple[int, int, int]:
        counts = (
            sum(x.length for x in edits.cuts),
            len(edits.labels) + bool(edits.task) + len(edits.corrections),
            int(bool(edits.task or edits.cuts or edits.labels or edits.corrections)),
        )
        self.db.execute(
            "INSERT OR REPLACE INTO items VALUES(?,?,?,?,?,?)",
            (ep, json.dumps(edits.json(), ensure_ascii=False), status, *counts),
        )
        self.db.execute("UPDATE meta SET rev=rev+1 WHERE id=1")
        return counts

    def _commit(self, ep: int, status: str, counts: tuple[int, int, int]) -> None:
        old = self.counts.get(ep, (0, 0, 0))
        self.removed += counts[0] - old[0]
        self.labels += counts[1] - old[1]
        self.done += int(status == "done") - int(self.states[ep] == "done")
        self.counts[ep] = counts
        self.states[ep] = status
        self.revision += 1

    def _entry(self, ep: int, redo: bool) -> tuple | None:
        sql = (
            "SELECT id,after_json FROM history WHERE ep=? AND undone=1 ORDER BY id ASC LIMIT 1"
            if redo
            else "SELECT id,before_json FROM history WHERE ep=? AND undone=0 ORDER BY id DESC LIMIT 1"
        )
        return self.db.execute(sql, (ep,)).fetchone()

    def can_move(self, ep: int, redo: bool) -> bool:
        return self._entry(ep, redo) is not None

    def protected_move(self, ep: int, redo: bool) -> bool:
        entry = self._entry(ep, redo)
        if not entry:
            return False
        payload, _ = json.loads(entry[1])
        return parse_edits(payload, self.lengths[ep]).corrections != self.current(ep).corrections

    def move(self, ep: int, redo: bool, *, manager: bool = False) -> None:
        entry = self._entry(ep, redo)
        if entry is None:
            return
        if not manager and self.protected_move(ep, redo):
            raise ValueError("撤销或重做负责人纠错需要验证管理密码。")
        payload, status = json.loads(entry[1])
        edits = parse_edits(payload, self.lengths[ep])
        with self.db:
            self.db.execute("UPDATE history SET undone=? WHERE id=?", (int(not redo), entry[0]))
            counts = self._write(ep, edits, status)
        self._commit(ep, status, counts)

    def snapshot(self) -> dict:
        return {
            "source": self.signature,
            "revision": self.revision,
            "states": {str(i): state for i, state in self.states.items()},
            "episodes": {
                str(i): json.loads(raw)
                for i, raw in self.db.execute("SELECT ep,payload FROM items WHERE edited=1")
            },
        }

    def save_checks(self, checks: dict[int, dict]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO checks VALUES(?,?)",
                ((i, json.dumps(r, ensure_ascii=False)) for i, r in checks.items()),
            )

    def checks(self) -> dict[int, dict]:
        return {i: json.loads(raw) for i, raw in self.db.execute("SELECT ep,result FROM checks")}
