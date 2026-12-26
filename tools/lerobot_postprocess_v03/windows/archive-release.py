"""Write and check a portable Windows release archive."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from time import sleep
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile


def runtime_files(bundle: Path) -> Iterator[Path]:
    packages = bundle / "runtime" / "packages"
    torch = packages / "torch"
    for directory, subdirectories, files in os.walk(bundle, onerror=_raise):
        folder = Path(directory)
        subdirectories[:] = sorted(
            name
            for name in subdirectories
            if name != "__pycache__"
            and not (folder == torch and name == "include")
            # Installer-generated CLI wrappers contain the build machine's Python path.
            and not (folder == packages and name == "bin")
        )
        for name in sorted(files):
            if folder.name.endswith(".dist-info") and name in {"direct_url.json", "uv_cache.json"}:
                continue
            if folder == bundle / "runtime/packages/pyarrow/tests/data/parquet" and name.endswith(".parquet"):
                continue
            if folder == torch / "lib" and name.endswith(".lib"):
                continue
            if not name.endswith((".pyc", ".pyi")):
                yield folder / name


def _raise(error: OSError) -> None:
    raise error


def portable_record(record: Path, members: set[Path]) -> bytes:
    """Keep wheel metadata consistent with the files shipped in this ZIP."""
    result = io.StringIO(newline="")
    writer = csv.writer(result, lineterminator="\n")
    packages = record.parent.parent
    with record.open(encoding="utf-8", newline="") as records:
        for row in csv.reader(records):
            if row and packages / row[0] in members:
                writer.writerow(row)
    return result.getvalue().encode("utf-8")


def write_member(archive: ZipFile, file: Path, name: str) -> None:
    for attempt in range(8):
        before = len(archive.infolist())
        try:
            archive.write(file, name)
            return
        except OSError as error:
            if (
                getattr(error, "winerror", None) not in {8, 1450, 1455, 1816}
                or len(archive.infolist()) != before
                or attempt == 7
            ):
                raise
            sleep(0.5 * (attempt + 1))


def archive_release(bundle: Path, target: Path) -> None:
    bundle = bundle.resolve(strict=True)
    target = target.resolve()
    checksum = target.with_suffix(target.suffix + ".sha256")
    if not bundle.is_dir() or target.is_relative_to(bundle) or target.exists() or checksum.exists():
        raise ValueError("Choose a new release ZIP path outside the application folder.")
    temporary = target.with_name(f".{target.stem}-{uuid4().hex}.part")
    try:
        with ZipFile(
            temporary, "x", compression=ZIP_DEFLATED, compresslevel=1, strict_timestamps=False
        ) as archive:
            files = list(runtime_files(bundle))
            members = set(files)
            for file in files:
                name = file.relative_to(bundle.parent).as_posix()
                if file.name == "RECORD" and file.parent.name.endswith(".dist-info"):
                    archive.writestr(name, portable_record(file, members))
                else:
                    write_member(archive, file, name)
        with ZipFile(temporary) as archive:
            names = set(archive.namelist())
            required = (
                "LeRobotPostprocess.exe",
                "runtime/python.exe",
                "runtime/pythonw.exe",
                "runtime/app/tools/lerobot_postprocess_v03/desktop/theme.qss",
                "使用说明.txt",
            )
            if not all(f"{bundle.name}/{file}" in names for file in required):
                raise ValueError("The release archive is missing an application file.")
            if any(
                "private-validation/" in name
                or "/runtime/packages/bin/" in name
                or name.endswith((".dist-info/direct_url.json", ".dist-info/uv_cache.json"))
                or name.endswith(("/draft.json", ".sqlite", ".lrreview.json", ".mp4", ".parquet"))
                for name in names
            ):
                raise ValueError("The release archive includes a private workspace.")
        with temporary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        temporary.rename(target)
        checksum.write_text(f"{digest}  {target.name}\n", encoding="ascii")
        print(f"{target} ({target.stat().st_size / (1024 * 1024):.1f} MiB)")
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    archive_release(Path(sys.argv[1]), Path(sys.argv[2]))
