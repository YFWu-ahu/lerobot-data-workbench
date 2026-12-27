"""Split data for review and combine returned parts in original frame order."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .edits import EVENTS, PERSISTENT, Span
from .export import Progress, export_dataset, materialize, planned_clips, schedule, staged_output
from .lineage import Lineage, joined_coverage, ordered_ranges, read_lineage
from .returns import assignment
from .source import SourceDataset


def split_dataset(
    source: SourceDataset,
    snapshot: dict,
    ranges: Sequence[tuple[int, ...]],
    export_root: Path,
    name: str,
    progress: Progress,
) -> dict:
    original = read_lineage(source)
    groups = ordered_ranges(ranges)
    parts = [(indices, original.for_part(indices)) for indices in groups]
    width = max(3, len(str(max(source.episodes))))
    index = []
    with staged_output(export_root, name, (source,)) as (staging, target):
        for number, (indices, part) in enumerate(parts):
            suffix = f"-{indices[0]:0{width}}-{indices[-1]:0{width}}"
            part_name = name[: 80 - len(suffix)] + suffix

            def advance(fraction: float, text: str, number: int = number) -> None:
                progress((number + fraction) / len(parts), f"分卷 {number + 1}/{len(parts)} · {text}")

            advance(0, f"episode {indices[0]}–{indices[-1]}")
            out = export_dataset(
                source,
                snapshot,
                staging,
                part_name,
                advance,
                part=part,
                distribution=assignment(source, snapshot, indices),
            )
            index.append(
                {
                    "folder": part_name,
                    "episode_start": indices[0],
                    "episode_end": indices[-1],
                    "episodes": out["episodes"],
                    "frames": out["frames"],
                    "unlabeled_frames": out["unlabeled_frames"],
                }
            )
        (staging / "split-index.json").write_text(
            json.dumps(
                {
                    "source_repo_id": source.repo_id,
                    "parts": index,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        source.verify_unchanged()
    return {
        "root": str(target),
        "parts": index,
        "episodes": sum(part["episodes"] for part in index),
        "frames": sum(part["frames"] for part in index),
        "unlabeled_frames": sum(part["unlabeled_frames"] for part in index),
    }


def _missing(covered: tuple[Span, ...], total: int) -> list[Span]:
    gaps, previous = [], 0
    for span in covered:
        if span.start > previous:
            gaps.append(Span(previous, span.start))
        previous = span.end
    if previous < total:
        gaps.append(Span(previous, total))
    return gaps


def _check_formats(parts: Sequence[SourceDataset]) -> None:
    first = parts[0]
    expected = {key: value for key, value in first.features.items() if key not in (PERSISTENT, EVENTS)}
    for part in parts[1:]:
        features = {key: value for key, value in part.features.items() if key not in (PERSISTENT, EVENTS)}
        if (
            part.fps != first.fps
            or part.info.get("robot_type") != first.info.get("robot_type")
            or features != expected
            or part.info.get("tools") != first.info.get("tools")
        ):
            raise ValueError(f"分卷 {part.root.name} 的相机、动作、帧率或任务定义与其他分卷不一致。")


def merge_dataset(
    parts: Sequence[SourceDataset],
    export_root: Path,
    name: str,
    progress: Progress,
    *,
    allow_partial: bool = False,
    local_drafts: dict[str, dict] | None = None,
) -> dict:
    if len(parts) < 2:
        raise ValueError("请至少选择两份要合并的数据集。")
    opened = [(part, read_lineage(part, required=True)) for part in parts]
    opened.sort(key=lambda entry: entry[1].coverage[0].start)
    origin = opened[0][1].origin
    for part, lineage in opened:
        if lineage.origin != origin:
            raise ValueError(f"分卷 {part.root.name} 来自另一个原始数据集。")
    coverage = joined_coverage(origin, (span for _, lineage in opened for span in lineage.coverage))
    missing = _missing(coverage, origin.frames)
    if missing and not allow_partial:
        span = missing[0]
        raise ValueError(
            f"缺少从{origin.location(span.start)}到{origin.location(span.end - 1)}的分卷。"
            "请补齐分卷，或选择仅合并已收到的分卷。"
        )
    ordered_parts = [part for part, _ in opened]
    _check_formats(ordered_parts)
    clips = []
    selected = local_drafts or {}
    if set(selected).difference(part.signature for part in ordered_parts):
        raise ValueError("本机草稿所属的分卷不在本次合并列表中。")
    for part, lineage in opened:
        snapshot = selected.get(part.signature)
        if snapshot is not None and snapshot.get("source") != part.signature:
            raise ValueError(f"{part.root.name} 的本机草稿与分卷指纹不匹配。")
        clips.extend(planned_clips(part, snapshot or {"episodes": {}}, lineage))
    if not clips:
        raise ValueError("收到的分卷没有保留帧，无法合并成训练集。")
    sequence = schedule(sorted(clips, key=lambda clip: origin.position(clip.original).start))
    lineage = Lineage(origin, coverage, {}, bool(missing))
    result = materialize(
        ordered_parts,
        sequence,
        lineage,
        export_root,
        name,
        progress,
        sum(part.info["total_frames"] for part in ordered_parts),
    )
    result["missing_frames"] = sum(span.length for span in missing)
    return result
