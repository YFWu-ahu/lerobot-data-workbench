"""Frame-range edits, persistent drafts, and annotation time alignment."""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

PERSISTENT = "language_persistent"
EVENTS = "language_events"


@dataclass(frozen=True, order=True)
class Span:
    """Start frame included, end frame excluded."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start

    def intersects(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end

    def intersection(self, other: Span) -> Span:
        return Span(max(self.start, other.start), min(self.end, other.end))

    def json(self) -> dict[str, int]:
        return {"start": self.start, "end": self.end}


@dataclass(frozen=True)
class Label:
    span: Span
    kind: str
    text: str

    def json(self) -> dict[str, int | str]:
        return {**self.span.json(), "kind": self.kind, "text": self.text}


@dataclass(frozen=True)
class EpisodeEdits:
    cuts: tuple[Span, ...] = ()
    labels: tuple[Label, ...] = ()
    task: str = ""

    def json(self) -> dict:
        return {
            "cuts": [cut.json() for cut in self.cuts],
            "labels": [label.json() for label in self.labels],
            "task": self.task,
        }


class Conflict(ValueError):
    """A draft changed after the editor last read it."""


def _span(value: object, length: int) -> Span:
    if not isinstance(value, dict):
        raise ValueError("帧范围格式无效。")
    start, end = value.get("start"), value.get("end")
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= length:
        raise ValueError(f"帧范围必须在 0 到 {length - 1} 之间。")
    return Span(start, end)


def parse_edits(payload: object, length: int) -> EpisodeEdits:
    if not isinstance(payload, dict):
        raise ValueError("草稿格式无效。")
    raw_cuts, raw_labels = payload.get("cuts", []), payload.get("labels", [])
    if not isinstance(raw_cuts, list) or not isinstance(raw_labels, list):
        raise ValueError("草稿必须包含帧范围和标签列表。")
    if len(raw_cuts) > 50000 or len(raw_labels) > 50000:
        raise ValueError("单条 episode 的编辑项过多。")
    cuts: list[Span] = []
    for span in sorted(_span(value, length) for value in raw_cuts):
        if cuts and span.start <= cuts[-1].end:
            cuts[-1] = Span(cuts[-1].start, max(cuts[-1].end, span.end))
        else:
            cuts.append(span)
    labels = []
    for value in raw_labels:
        span = _span(value, length)
        kind, text = value.get("kind"), value.get("text")
        if kind not in ("subtask", "note", "event") or not isinstance(text, str) or not text.strip():
            raise ValueError("请选择标签类型并填写内容。")
        if len(text.strip()) > 500:
            raise ValueError("标签内容最多 500 个字符。")
        if kind == "event" and span.length != 1:
            raise ValueError("语言事件需要选择一帧。")
        labels.append(Label(span, kind, text.strip()))
    for kind, name in (("subtask", "子任务"), ("event", "语言事件")):
        spans = sorted(label.span for label in labels if label.kind == kind)
        if any(first.intersects(second) for first, second in zip(spans, spans[1:])):
            raise ValueError(f"同一帧只能有一个新建的{name}。")
    task = payload.get("task", "")
    if not isinstance(task, str) or len(task.strip()) > 500:
        raise ValueError("整条任务描述需为不超过 500 字的文本。")
    return EpisodeEdits(tuple(cuts), tuple(labels), task.strip())


def kept_spans(length: int, cuts: tuple[Span, ...]) -> list[Span]:
    pieces, start = [], 0
    for cut in cuts:
        if start < cut.start:
            pieces.append(Span(start, cut.start))
        start = cut.end
    if start < length:
        pieces.append(Span(start, length))
    return pieces


class DraftStore:
    def __init__(self, path: Path, dataset_signature: str, lengths: dict[int, int]) -> None:
        self.path = path
        self.lengths = lengths
        self._lock = Lock()
        self._data: dict[str, Any] = {"source": dataset_signature, "revision": 0, "episodes": {}}
        if path.is_file():
            self._data = json.loads(path.read_text(encoding="utf-8"))
            if self._data.get("source") != dataset_signature:
                raise ValueError("这个草稿属于源数据的另一个版本，请使用不同的工作目录。")
            for key, value in self._data["episodes"].items():
                parse_edits(value, self.lengths[int(key)])

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def save(self, index: int, revision: int, payload: object) -> dict:
        edits = parse_edits(payload, self.lengths[index])
        with self._lock:
            if type(revision) is not int or revision != self._data["revision"]:
                raise Conflict("这个草稿已在其他窗口更新。请刷新后再试。")
            result = copy.deepcopy(self._data)
            key = str(index)
            if edits.cuts or edits.labels or edits.task:
                result["episodes"][key] = edits.json()
            else:
                result["episodes"].pop(key, None)
            result["revision"] += 1
            fd, filename = tempfile.mkstemp(prefix=".draft-", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(result, stream, ensure_ascii=False, indent=2)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(filename, self.path)
            finally:
                Path(filename).unlink(missing_ok=True)
            self._data = result
            return copy.deepcopy(result)


def summarize_draft(snapshot: dict, lengths: dict[int, int]) -> dict:
    episodes = {}
    for key, payload in snapshot["episodes"].items():
        length = lengths[int(key)]
        edits = parse_edits(payload, length)
        episodes[key] = {
            "removed": sum(cut.length for cut in edits.cuts),
            "labels": len(edits.labels),
            "clips": len(kept_spans(length, edits.cuts)),
        }
    return {
        "revision": snapshot["revision"],
        "episodes": episodes,
        "removed": sum(value["removed"] for value in episodes.values()),
        "labels": sum(value["labels"] for value in episodes.values()),
        "output_episodes": len(lengths) - len(episodes) + sum(value["clips"] for value in episodes.values()),
    }


def persistent_timeline(rows_by_frame: list[list[dict] | None]) -> list[dict]:
    """Unify replicated persistent atoms without changing their contents."""
    unique: dict[str, dict] = {}
    # Large v3 datasets repeat the timeline for each frame. Usually this loop only compares lists.
    previous = None
    for rows in rows_by_frame:
        if rows == previous:
            continue
        previous = rows
        for row in rows or ():
            unique[json.dumps(row, sort_keys=True, ensure_ascii=False)] = row
    return sorted(unique.values(), key=lambda row: float(row["timestamp"]))


def _label_frame(row: dict, timestamps: list[float]) -> int:
    value = float(row["timestamp"])
    if not math.isfinite(value):
        raise ValueError("源语言标注包含无效的时间戳。")
    return bisect_left(timestamps, value)


def _identity(row: dict) -> tuple:
    return row.get("style"), row.get("role"), row.get("camera")


def _subtask_row(text: str) -> dict:
    return {"role": "assistant", "content": text, "style": "subtask", "camera": None, "tool_calls": None}


def rebase_language(
    timeline: list[dict],
    events: list[list[dict] | None],
    timestamps: list[float],
    tasks: list[str],
    span: Span,
    fps: int,
    labels: tuple[Label, ...],
) -> tuple[list[dict], list[list[dict]]]:
    """Keep language targets within the exported clip and overlay manual edits."""
    timed = [(_label_frame(row, timestamps), row) for row in timeline]
    manual = [label for label in labels if label.kind == "subtask" and label.span.intersects(span)]
    prior: dict[tuple, list[dict]] = {}
    output = []
    for frame, row in timed:
        if manual and row.get("style") == "subtask":
            continue
        identity = _identity(row)
        if frame < span.start:
            previous = prior.get(identity)
            if previous and previous[0]["timestamp"] == row["timestamp"]:
                previous.append(row)
            else:
                prior[identity] = [row]
        elif frame < span.end:
            if frame == span.start:
                prior.pop(identity, None)
            output.append({**row, "timestamp": (frame - span.start) / fps})
    for rows in prior.values():
        output.extend({**row, "timestamp": 0.0} for row in rows)

    if manual:
        # An explicit interval overrides the original subtask only inside that interval.
        # Resume an earlier subtask, or the frame's episode task, at its end.
        original = [(frame, row) for frame, row in timed if row.get("style") == "subtask"]
        positions = {frame: row for frame, row in original}
        overrides = {
            i: label.text
            for label in manual
            for i in range(max(span.start, label.span.start), min(span.end, label.span.end))
        }
        active = next((row for frame, row in reversed(original) if frame < span.start), None)
        past: dict | None = None
        for frame in range(span.start, span.end):
            active = positions.get(frame, active)
            row = (
                _subtask_row(overrides[frame])
                if frame in overrides
                else (active or _subtask_row(tasks[frame]))
            )
            row = {key: value for key, value in row.items() if key != "timestamp"}
            if row != past:
                output.append({**row, "timestamp": (frame - span.start) / fps})
                past = row

    output.sort(key=lambda row: (row["timestamp"], str(row.get("style")), str(row.get("role"))))
    frame_events = [list(row or ()) for row in events[span.start : span.end]]
    for label in labels:
        if label.kind != "event" or not label.span.intersects(span):
            continue
        matching = frame_events[label.span.start - span.start]
        if any(row.get("style") == "interjection" for row in matching):
            raise ValueError(f"第 {label.span.start} 帧已有语言干预事件，保留已有标签。")
        matching.append(
            {
                "role": "user",
                "content": label.text,
                "style": "interjection",
                "camera": None,
                "tool_calls": None,
            }
        )
    return output, frame_events
