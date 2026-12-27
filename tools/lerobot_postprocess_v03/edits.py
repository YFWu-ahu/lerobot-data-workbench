"""Frame-range edits, persistent drafts, and annotation time alignment."""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from bisect import bisect_left
from collections import Counter
from collections.abc import Iterator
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
class Correction:
    """An edit to one specific inherited annotation. None means remove only that annotation."""

    original: Label
    replacement: Label | None

    def json(self) -> dict:
        return {
            "original": self.original.json(),
            "replacement": self.replacement.json() if self.replacement else None,
        }


@dataclass(frozen=True)
class EpisodeEdits:
    cuts: tuple[Span, ...] = ()
    labels: tuple[Label, ...] = ()
    task: str = ""
    corrections: tuple[Correction, ...] = ()

    def json(self) -> dict:
        return {
            "cuts": [cut.json() for cut in self.cuts],
            "labels": [label.json() for label in self.labels],
            "task": self.task,
            **({"corrections": [c.json() for c in self.corrections]} if self.corrections else {}),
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


def _parse_label(value: dict, length: int, *, original: bool = False) -> Label:
    span = _span(value, length)
    kind, text = value.get("kind"), value.get("text")
    if kind not in ("subtask", "note", "event") or not isinstance(text, str) or not text.strip():
        raise ValueError("请选择标签类型并填写内容。")
    if not original and len(text.strip()) > 500:
        raise ValueError("标签内容最多 500 个字符。")
    if kind == "event" and span.length != 1:
        raise ValueError("语言事件需要选择一帧。")
    return Label(span, kind, text if original else text.strip())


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
    labels = [_parse_label(value, length) for value in raw_labels]
    changes = payload.get("corrections", [])
    if not isinstance(changes, list) or len(changes) > 50000:
        raise ValueError("纠错记录格式无效。")
    corrections = {}
    for change in changes:
        if not isinstance(change, dict) or "replacement" not in change:
            raise ValueError("纠错记录缺少标签信息。")
        before = _parse_label(change.get("original"), length, original=True)
        raw = change["replacement"]
        after = _parse_label(raw, length) if raw is not None else None
        if before in corrections or (after and before.kind != after.kind):
            raise ValueError("纠错记录重复或标签类型不匹配。")
        corrections[before] = Correction(before, after)
    for kind, name in (("subtask", "子任务"), ("event", "语言事件")):
        spans = sorted(label.span for label in labels if label.kind == kind)
        if any(first.intersects(second) for first, second in zip(spans, spans[1:], strict=False)):
            raise ValueError(f"同一帧只能有一个新建的{name}。")
    task = payload.get("task", "")
    if not isinstance(task, str) or len(task.strip()) > 500:
        raise ValueError("整条任务描述需为不超过 500 字的文本。")
    return EpisodeEdits(tuple(cuts), tuple(labels), task.strip(), tuple(corrections.values()))


def inherited_label(row: dict) -> Label | None:
    """Leave structured annotations (e.g. tools, VQA) outside the plain-text editor."""
    if row["kind"] == "event" and (row.get("style") != "interjection" or row.get("structured")):
        return None
    if not (row.get("text") or "").strip():
        return None
    return Label(Span(row["start"], row["end"]), row["kind"], row["text"])


def corrected_rows(rows: list[dict], changes: tuple[Correction, ...]) -> list[dict]:
    if not changes:
        return rows
    mapping = {c.original: c.replacement for c in changes}
    result = []
    for row in rows:
        key = inherited_label(row)
        if key not in mapping:
            result.append(row)
        elif (replacement := mapping[key]) is not None:
            result.append({**row, **replacement.json(), "corrected": True})
    return sorted(result, key=lambda r: (r["start"], r["end"]))


def check_corrections(rows: list[dict], edits: EpisodeEdits) -> None:
    if not edits.corrections:
        return
    keys = Counter(inherited_label(row) for row in rows)
    if any(keys[c.original] != 1 for c in edits.corrections):
        raise ValueError("原标签已变化或存在重复，无法唯一定位。为保护其他标注，本次未修改。")
    effective = corrected_rows(rows, edits.corrections)
    for kind in ("subtask", "event"):
        intervals = sorted(
            (r["start"], r["end"], bool(r.get("corrected")))
            for r in effective
            if r["kind"] == kind and inherited_label(r)
        )
        for left, right in zip(intervals, intervals[1:], strict=False):
            if left[1] > right[0] and (left[2] or right[2]):
                raise ValueError("与相邻的原标签重叠，请先缩短相邻标签，或调整本次范围。")


def revise_label(
    rows: list[dict], edits: EpisodeEdits, original: Label, replacement: Label | None, length: int
) -> dict:
    """Build one undoable revision, keeping earlier corrections to other source labels."""
    changes = {c.original: c for c in edits.corrections}
    if replacement == original:
        changes.pop(original, None)
    else:
        changes[original] = Correction(original, replacement)
    payload = {**edits.json(), "corrections": [c.json() for c in changes.values()]}
    updated = parse_edits(payload, length)
    check_corrections(rows, updated)
    if (
        replacement
        and replacement.kind != "note"
        and any(
            label.kind == replacement.kind and label.span.intersects(replacement.span)
            for label in edits.labels
        )
    ):
        raise ValueError("与本机草稿标签重叠，请先调整或移除对应的草稿标签。")
    return updated.json()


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
            if edits.cuts or edits.labels or edits.task or edits.corrections:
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


def subtask_runs(
    rows_by_frame: list[list[dict] | None], timestamps: list[float]
) -> Iterator[tuple[Span, dict]]:
    """Resolve each sample like LeRobot active_at, including frames with no matching atom.

    A full episode timeline may be replicated in every row. A bounded annotation
    may also only occur in the samples it covers. Never union those rows across
    time: doing so would lose the end of the last interval and every internal gap.
    """
    previous = None
    start = 0
    for frame, (rows, now) in enumerate(zip(rows_by_frame, timestamps, strict=True)):
        active = None
        for row in rows or ():
            if row.get("style") != "subtask":
                continue
            at = row["timestamp"]
            if not math.isfinite(at):
                raise ValueError("子任务包含无效的时间戳。")
            if at <= now and (active is None or at > active["timestamp"]):
                active = row
        if active is not None and not (active.get("content") or "").strip():
            active = None
        if active != previous:
            if previous is not None:
                yield Span(start, frame), previous
            start, previous = frame, active
    if previous is not None:
        yield Span(start, len(timestamps)), previous


def _overlay_subtasks(
    rows: list[list[dict] | None],
    timestamps: list[float],
    span: Span,
    fps: int,
    labels: tuple[Label, ...],
    shared: list[dict],
    corrections: tuple[Correction, ...],
) -> list[list[dict]]:
    """Keep one active subtask per covered sample and none in the gaps."""
    selected: list[dict | None] = [None] * span.length

    def put(interval: Span, atom: dict) -> None:
        if interval.intersects(span):
            part = interval.intersection(span)
            selected[part.start - span.start : part.end - span.start] = [atom] * part.length

    mapping = {c.original: c.replacement for c in corrections}
    for interval, atom in subtask_runs(rows, timestamps):
        key = Label(interval, "subtask", atom["content"])
        if key not in mapping:
            put(interval, atom)
        elif (change := mapping[key]) is not None:
            put(change.span, {**atom, "content": change.text})
    for label in labels:
        if label.kind == "subtask":
            put(label.span, _subtask_row(label.text))

    result = []
    sample = shared
    previous = None
    for frame, current in enumerate(selected):
        # Identity preserves adjacent, separately entered labels with identical text.
        if current is not previous:
            sample = shared
            if current is not None:
                atom = {**current, "timestamp": frame / fps}
                sample = sorted([*shared, atom], key=lambda row: row["timestamp"])
            previous = current
        result.append(sample)
    return result


def rebase_language(
    rows: list[list[dict] | None],
    events: list[list[dict] | None],
    timestamps: list[float],
    span: Span,
    fps: int,
    labels: tuple[Label, ...],
    corrections: tuple[Correction, ...] = (),
) -> tuple[list[list[dict]], list[list[dict]]]:
    """Rebase shared timelines separately from bounded subtask intervals."""
    timeline = persistent_timeline(rows)
    prior: dict[tuple, list[dict]] = {}
    output = []
    for row in timeline:
        if row.get("style") == "subtask":
            continue
        frame = _label_frame(row, timestamps)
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
    for group in prior.values():
        output.extend({**row, "timestamp": 0.0} for row in group)

    output.sort(key=lambda row: (row["timestamp"], str(row.get("style")), str(row.get("role"))))
    frame_events = [list(row or ()) for row in events[span.start : span.end]]
    # Remove all old positions before inserting replacements. A move may cross a cut.
    revised_events = []
    for change in corrections:
        old = change.original
        if old.kind != "event":
            continue
        event = next(
            row
            for row in events[old.span.start] or ()
            if row.get("style") == "interjection"
            and not row.get("tool_calls")
            and row.get("content") == old.text
        )
        if old.span.intersects(span):
            frame_events[old.span.start - span.start].remove(event)
        new = change.replacement
        if new and new.span.intersects(span):
            revised_events.append((new.span.start - span.start, {**event, "content": new.text}))
    for position, event in revised_events:
        frame_events[position].append(event)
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
    return _overlay_subtasks(rows, timestamps, span, fps, labels, output, corrections), frame_events
