"""Local, per-Windows-user approval for correcting inherited annotations."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import time
from contextlib import closing
from pathlib import Path


class ManagerPassword:
    """Keep only a salted verifier in the local application profile, separate from datasets."""

    def __init__(self, data_dir: Path) -> None:
        self.path = data_dir / "manager.sqlite"

    @staticmethod
    def _derive(password: str, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 600_000, dklen=32)

    def configured(self) -> bool:
        if not self.path.is_file():
            return False
        with closing(sqlite3.connect(self.path, timeout=3)) as db:
            if db.execute("SELECT COUNT(*) FROM manager WHERE id=1").fetchone()[0] != 1:
                raise ValueError("管理密码记录异常，已锁定纠错。请检查本机工作区。")
        return True

    def authorize(self, password: str, *, setup: bool = False, new_password: str | None = None) -> None:
        """Verify or change the password. Setup is an atomic first-use operation."""
        if new_password is not None and (not 8 <= len(new_password) <= 128 or not new_password.strip()):
            raise ValueError("管理密码需为 8–128 个字符，不能全是空格。")
        if setup and new_password is None:
            raise ValueError("请设置管理密码。")
        if not setup and not self.path.is_file():
            raise ValueError("本机管理密码未设置。")
        with closing(sqlite3.connect(self.path, timeout=3)) as db:
            db.execute("BEGIN IMMEDIATE")
            if setup:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS manager (id INTEGER PRIMARY KEY, salt BLOB NOT NULL, "
                    "verifier BLOB NOT NULL, failures INTEGER NOT NULL, retry_at INTEGER NOT NULL)"
                )
            record = db.execute("SELECT salt,verifier,failures,retry_at FROM manager WHERE id=1").fetchone()
            if setup:
                if record is not None:
                    raise ValueError("管理密码已经设置，请重新打开窗口验证。")
            else:
                if record is None:
                    raise ValueError("管理密码记录异常。")
                salt, verifier, failures, retry_at = record
                now = int(time.time())
                if retry_at > now:
                    raise ValueError(f"请在 {retry_at - now} 秒后再试。")
                if not hmac.compare_digest(self._derive(password, salt), verifier):
                    failures += 1
                    wait = 30 if failures >= 5 else 0
                    db.execute(
                        "UPDATE manager SET failures=?,retry_at=? WHERE id=1",
                        (0 if wait else failures, now + wait),
                    )
                    db.commit()
                    raise ValueError("连续验证失败，请 30 秒后再试。" if wait else "管理密码不正确。")
            if new_password is not None:
                salt = secrets.token_bytes(16)
                db.execute(
                    "INSERT OR REPLACE INTO manager VALUES (1,?,?,0,0)",
                    (salt, self._derive(new_password, salt)),
                )
            else:
                db.execute("UPDATE manager SET failures=0,retry_at=0 WHERE id=1")
            db.commit()
