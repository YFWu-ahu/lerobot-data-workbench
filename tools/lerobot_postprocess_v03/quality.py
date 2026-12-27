"""Read-only frame checks. Thresholds are review hints, never automatic edits."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from threading import Event

import numpy as np

from .edits import EpisodeEdits, Span, corrected_rows, parse_edits
from .media import read_frames
from .source import SourceDataset


@dataclass(frozen=True)
class Limits:
    jump: float = 25
    difference: float = 30
    still: float = 0.1
    duration: float = 1.0


def runs(mask: np.ndarray, minimum: int = 1) -> list[list[int]]:
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [[int(a), int(b)] for a, b in edges.reshape(-1, 2) if b - a >= minimum]


def gaps(length: int, existing: list[dict], edits: EpisodeEdits) -> list[list[int]]:
    missing = np.ones(length, dtype=bool)
    for label in corrected_rows(existing, edits.corrections):
        if label["kind"] == "subtask" and ("text" not in label or (label["text"] or "").strip()):
            missing[label["start"] : label["end"]] = False
    for span in (*edits.cuts, *(label.span for label in edits.labels if label.kind == "subtask")):
        missing[span.start : span.end] = False
    return runs(missing)


def index_subtasks(
    source: SourceDataset, stop: Event, progress: Callable[[float, str], None]
) -> dict[int, list[dict]]:
    """Read only source labels. Draft changes can then be applied without a rescan."""
    source.verify_unchanged()
    index = {}
    total = len(source.episodes)
    for n, i in enumerate(source.episodes, 1):
        if stop.is_set():
            raise InterruptedError("已停止子任务检查")
        index[i] = source.subtasks(i)
        if n % max(1, total // 100) == 0 or n == total:
            progress(n / total, f"正在检查子任务  {n}/{total}")
    source.verify_unchanged()
    return index


def missing_subtasks(
    source: SourceDataset, index: dict[int, list[dict]], snapshot: dict
) -> dict[int, list[list[int]]]:
    """Compute uncovered intervals of kept frames, including wholly unlabelled episodes."""
    if snapshot.get("source") != source.signature:
        raise ValueError("子任务检查与当前数据集不匹配。")
    missing = {}
    for i, episode in source.episodes.items():
        edits = parse_edits(snapshot["episodes"].get(str(i), {}), episode.length)
        spans = gaps(episode.length, index[i], edits)
        if spans:
            missing[i] = spans
    return missing


def gap_count(missing: dict[int, list[list[int]]]) -> int:
    return sum(b - a for spans in missing.values() for a, b in spans)


def _video_check(source: SourceDataset, index: int, key: str, stop: Event) -> dict:
    ep = source.episodes[index]
    seg = ep.videos[key]
    black = np.zeros(ep.length, dtype=bool)
    duplicate = black.copy()
    known = black.copy()
    for frame in source.masks.get(key, {}).get(index, ()):
        known[frame] = True
    previous = None
    count = 0
    for i, frame in enumerate(read_frames(seg.path, source.fps, [Span(seg.start, seg.end)])):
        if stop.is_set():
            raise InterruptedError("已停止质检")
        # Compare visible luma only. Do not include the decoder's stride padding.
        plane = (
            frame.reformat(format="yuv420p").planes[0] if frame.format.name != "yuv420p" else frame.planes[0]
        )
        y = np.frombuffer(plane, dtype=np.uint8).reshape(-1, plane.line_size)[: frame.height, : frame.width]
        black[i] = y.max() <= 16
        if previous is not None and not black[i]:
            duplicate[i] = np.array_equal(y, previous)
        previous = y.copy()
        count += 1
    if count != ep.length:
        raise ValueError(f"相机帧数 {count} 与表格 {ep.length} 不一致。")
    return {
        "疑似黑帧": runs(black & ~known),
        "已知遮罩": runs(known),
        "遮罩记录与画面不符": runs(known & ~black),
        "疑似重复帧": runs(duplicate),
    }


def inspect_episode(source: SourceDataset, i: int, limits: Limits, stop: Event) -> dict:
    ep = source.episodes[i]
    issues = {}
    try:
        table = source.table(i)
        action = np.asarray(table["action"].to_pylist(), dtype=float)
        delta = np.abs(np.diff(action, axis=0)).max(axis=1)
        issues["动作突变"] = runs(np.r_[False, delta > limits.jump])
        n = max(1, round(source.fps * limits.duration) - 1)
        issues["静止段"] = [[a, b] for a, b in runs(delta <= limits.still, n)]
        for span in issues["静止段"]:
            span[1] += 1
        invalid = ~np.isfinite(action).all(axis=1)
        if "observation.state" in table.column_names:
            state = np.asarray(table["observation.state"].to_pylist(), dtype=float)
            invalid |= ~np.isfinite(state).all(axis=1)
            common = [
                (j, source.state_names.index(name))
                for j, name in enumerate(source.action_names)
                if name in source.state_names
            ]
            if common:
                deviations = np.stack([np.abs(action[:, a] - state[:, s]) for a, s in common], axis=1)
                issues["动作与状态偏差"] = runs(deviations.max(axis=1) > limits.difference)
            else:
                issues["关节名称不匹配，未对比状态"] = [[0, ep.length]]
        issues["数值异常"] = runs(invalid)
        existing = source.existing_labels(i)
        issues["_labels"] = [[x["start"], x["end"]] for x in existing if x["kind"] == "subtask"]
    except Exception as exc:
        issues[f"时序或数据异常 · {exc}"] = [[0, ep.length]]
    for key in source.camera_keys:
        try:
            for title, spans in _video_check(source, i, key, stop).items():
                issues[f"{key.rsplit('.', 1)[-1]} · {title}"] = spans
        except InterruptedError:
            raise
        except Exception as exc:
            issues[f"{key} 解码或帧数异常 · {exc}"] = [[0, ep.length]]
    return {name: spans for name, spans in issues.items() if spans or name.startswith("_")}


def scan(
    source: SourceDataset,
    indices: list[int],
    limits: Limits,
    stop: Event,
    progress: Callable[[float, str], None],
) -> dict[int, dict]:
    source.verify_unchanged()
    result = {}
    for n, i in enumerate(indices):
        if stop.is_set():
            raise InterruptedError("已停止质检")
        progress(n / len(indices), f"质检 {n + 1}/{len(indices)}   ·   Episode {i}")
        result[i] = inspect_episode(source, i, limits, stop)
    source.verify_unchanged()
    progress(1.0, "质检已完成")
    return result
