"""Portable, data-free reviewer returns and preflight shared by the desktop and exporter."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from .edits import EpisodeEdits, Label, Span, kept_spans, parse_edits
from .lineage import Lineage, joined_coverage, read_lineage
from .review import STATES, write_new_json
from .source import SourceDataset

FORMAT = "lerobot-review/1"


def _digest(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def assignment(source: SourceDataset, snapshot: dict, indices: Sequence[int]) -> dict:
    baseline = {
        str(i): [
            snapshot["episodes"].get(str(i), {}),
            snapshot.get("states", source.states).get(str(i), "pending"),
        ]
        for i in indices
    }
    return {"parent": source.signature, "indices": list(indices), "baseline": _digest(baseline)}


def write_return(source: SourceDataset, snapshot: dict, path: Path) -> None:
    source.verify_unchanged()
    if path.resolve().is_relative_to(source.root) or snapshot["source"] != source.signature:
        raise ValueError("请在当前分卷之外另存回传文件。")
    dist = source.provenance.get("distribution")
    if not dist:
        raise ValueError("请从 v0.3 的原始分发卷进行轻量回传。")
    if any(payload.get("corrections") for payload in snapshot["episodes"].values()):
        raise ValueError("分卷回传不能携带负责人纠错记录。")
    data = {
        "format": FORMAT,
        "lineage": read_lineage(source).json(),
        "distribution": dist,
        "revision": snapshot["revision"],
        "episodes": snapshot["episodes"],
        "states": snapshot["states"],
    }
    write_new_json(path, {**data, "checksum": _digest(data)})


@dataclass(frozen=True)
class Receipt:
    path: Path
    lineage: Lineage
    frames: int
    revision: int | None
    done: int
    total: int
    patch: dict | None = None


def inspect_receipt(path: Path) -> Receipt:
    lightweight = path.is_file()
    file = path if lightweight else path / "meta" / "postprocess.json"
    if not file.is_file():
        raise ValueError(f"{path.name} 缺少分卷来源记录。")
    if file.stat().st_size > 128 * 1024**2:
        raise ValueError("回传清单过大。")
    raw = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "lineage" not in raw:
        raise ValueError("分卷或回传文件格式不正确。")
    if lightweight and (raw.get("format") != FORMAT or raw.pop("checksum", None) != _digest(raw)):
        raise ValueError(f"{path.name} 的回传格式或完整性校验失败。")
    lengths = {c["episode"]: c["end"] - c["start"] for c in raw["lineage"]["clips"]}
    if list(lengths) != list(range(len(lengths))):
        raise ValueError("分卷 episode 编号不连续。")
    meta = SimpleNamespace(
        root=path, provenance=raw, episodes={i: SimpleNamespace(length=n) for i, n in lengths.items()}
    )
    lineage = read_lineage(meta, required=True)
    frames = sum(lengths.values())
    states = raw.get("states" if lightweight else "review_states", {})
    keys = {str(i) for i in lengths}
    if not isinstance(states, dict) or any(k not in keys or v not in STATES for k, v in states.items()):
        raise ValueError("无效的审核状态。")
    if lightweight:
        if not isinstance(raw.get("episodes"), dict) or not isinstance(raw.get("distribution"), dict):
            raise ValueError("缺少分发记录。")
        if set(states) != {str(i) for i in lengths}:
            raise ValueError("回传文件缺失审核状态。")
        for key, value in raw["episodes"].items():
            if key not in states:
                raise ValueError("回传包含未分配的 episode。")
            edits = parse_edits(value, lengths[int(key)])
            if edits.corrections:
                raise ValueError("回传包含未经授权的原标签纠错。")
            frames -= sum(c.length for c in edits.cuts)
    elif json.loads((path / "meta/info.json").read_text(encoding="utf-8"))["total_frames"] != frames:
        raise ValueError("分卷帧数和来源记录不符。")
    return Receipt(
        path,
        lineage,
        frames,
        raw.get("revision" if lightweight else "draft_revision"),
        sum(v == "done" for v in states.values()),
        len(lengths),
        raw if lightweight else None,
    )


def preflight(items: Sequence[Receipt], partial: bool) -> tuple[tuple[Span, ...], int]:
    if not items:
        raise ValueError("请添加审核结果。")
    origin = items[0].lineage.origin
    if any(r.lineage.origin != origin for r in items):
        raise ValueError("分卷来自不同的原始数据集。")
    if any((r.patch is None) != (items[0].patch is None) for r in items):
        raise ValueError("请分别合并完整分卷与轻量回传。")
    covered = joined_coverage(origin, (s for r in items for s in r.lineage.coverage))
    missing = origin.frames - sum(span.length for span in covered)
    if missing and not partial:
        pos = 0
        for span in covered:
            if span.start > pos:
                break
            pos = span.end
        raise ValueError(f"尚缺 {missing:,} 帧的分配范围，首处在{origin.location(pos)}。")
    if not sum(r.frames for r in items):
        raise ValueError("全部分卷均已删空，无法生成训练集。")
    return covered, missing


def _overlay(base: EpisodeEdits, edits: EpisodeEdits, start: int) -> EpisodeEdits:
    def shift(span: Span) -> Span:
        return Span(span.start + start, span.end + start)

    labels = list(base.labels)
    for label in edits.labels:
        span = shift(label.span)
        if label.kind == "subtask":
            remaining = []
            for old in labels:
                if old.kind != label.kind or not old.span.intersects(span):
                    remaining.append(old)
                    continue
                for a, b in [(old.span.start, span.start), (span.end, old.span.end)]:
                    if a < b:
                        remaining.append(Label(Span(a, b), old.kind, old.text))
            labels = remaining
        labels.append(Label(span, label.kind, label.text))
    return EpisodeEdits(
        tuple(shift(c) for c in edits.cuts), tuple(labels), edits.task or base.task, base.corrections
    )


def restore_returns(
    source: SourceDataset,
    snapshot: dict,
    paths: list[Path],
    folder: Path,
    name: str,
    progress,
    *,
    allow_partial: bool = False,
) -> dict:
    from .export import Clip, materialize, planned_clips, schedule

    source.verify_unchanged()
    if snapshot["source"] != source.signature:
        raise ValueError("草稿不匹配。")
    parent = read_lineage(source)
    reviews = [inspect_receipt(p) for p in paths]
    coverage, missing = preflight(reviews, allow_partial)
    sequence = []
    for review in reviews:
        patch = review.patch
        if not patch or review.lineage.origin != parent.origin:
            raise ValueError("请打开分发时的完整数据集并选择相应回传文件。")
        dist = patch["distribution"]
        indices = tuple(dist.get("indices", []))
        if not indices or any(type(i) is not int or i not in source.episodes for i in indices):
            raise ValueError("回传范围不属于当前数据集。")
        if assignment(source, snapshot, indices) != dist:
            raise ValueError("分发时的源数据或草稿已有变化。请打开原工作区，恢复分发时的草稿后重试。")
        expected = parent.for_part(indices)
        bases = list(planned_clips(source, snapshot, expected))
        if (
            expected.coverage != review.lineage.coverage
            or {i: c.original for i, c in enumerate(bases)} != review.lineage.clips
        ):
            raise ValueError("回传的原始帧映射与分发记录不匹配。")
        for index, base in enumerate(bases):
            changes = parse_edits(patch["episodes"].get(str(index), {}), base.length)
            combined = _overlay(base.edits, changes, base.span.start)
            for keep in kept_spans(base.length, changes.cuts):
                span = Span(base.span.start + keep.start, base.span.start + keep.end)
                sequence.append(
                    Clip(
                        source,
                        base.episode,
                        span,
                        combined,
                        base.original.slice(keep),
                        status=patch["states"][str(index)],
                    )
                )
    lineage = Lineage(parent.origin, coverage, {}, bool(missing))
    clips = schedule(sorted(sequence, key=lambda c: parent.origin.position(c.original).start))
    result = materialize([source], clips, lineage, folder, name, progress, sum(r.frames for r in reviews))
    result["missing_frames"] = missing
    return result
