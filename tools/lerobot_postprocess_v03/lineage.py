"""Track the original frame ranges assigned to each review dataset."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from .edits import Span

if TYPE_CHECKING:
    from .source import SourceDataset


@dataclass(frozen=True)
class OriginalClip:
    episode: int
    span: Span

    def slice(self, span: Span) -> OriginalClip:
        return OriginalClip(self.episode, Span(self.span.start + span.start, self.span.start + span.end))


@dataclass(frozen=True)
class Origin:
    fingerprint: str
    repo_id: str
    lengths: dict[int, int]

    @cached_property
    def offsets(self) -> dict[int, int]:
        offsets = {}
        position = 0
        for index, frames in self.lengths.items():
            offsets[index] = position
            position += frames
        return offsets

    @cached_property
    def frames(self) -> int:
        return sum(self.lengths.values())

    def position(self, clip: OriginalClip) -> Span:
        offset = self.offsets[clip.episode]
        return Span(offset + clip.span.start, offset + clip.span.end)

    @cached_property
    def _positions(self) -> tuple[list[int], list[int]]:
        return list(self.offsets), list(self.offsets.values())

    def episode_at(self, frame: int) -> int:
        indices, offsets = self._positions
        return indices[bisect_right(offsets, frame) - 1]

    def location(self, frame: int) -> str:
        index = self.episode_at(frame)
        return f"原始 episode {index} 第 {frame - self.offsets[index]} 帧"


def joined_coverage(origin: Origin, spans: Iterable[Span]) -> tuple[Span, ...]:
    merged: list[Span] = []
    for span in sorted(spans):
        if not 0 <= span.start < span.end <= origin.frames:
            raise ValueError("原始帧范围超出数据集。")
        if merged and span.start < merged[-1].end:
            raise ValueError(f"分卷覆盖范围重叠，起于{origin.location(span.start)}。")
        if merged and span.start == merged[-1].end:
            merged[-1] = Span(merged[-1].start, span.end)
        else:
            merged.append(span)
    if not merged:
        raise ValueError("分卷缺少分配范围。")
    return tuple(merged)


def ordered_ranges(ranges: Sequence[tuple[int, ...]]) -> list[tuple[int, ...]]:
    if not ranges or any(not episodes for episodes in ranges):
        raise ValueError("请至少填写一段 episode 范围。")
    ordered = sorted(ranges, key=lambda episodes: episodes[0])
    if any(first[-1] >= second[0] for first, second in zip(ordered, ordered[1:])):
        raise ValueError("拆分范围有重叠。每条 episode 只能分到一份。")
    return ordered


def episode_ranges(indices: Sequence[int], text: str) -> list[tuple[int, ...]]:
    """Interpret inclusive displayed episode numbers, including single-episode selections."""
    positions = {index: position for position, index in enumerate(indices)}
    ranges = []
    for field in re.split(r"[,，、;；\n]+", text):
        if not field.strip():
            continue
        match = re.fullmatch(r"\s*(\d+)(?:\s*[-–—~～至]\s*(\d+))?\s*", field)
        if not match:
            raise ValueError(f"范围格式无效：{field}。例如 0-30, 31-69。")
        start, end = int(match[1]), int(match[2] or match[1])
        if start not in positions or end not in positions or start > end:
            raise ValueError(f"范围 {start}–{end} 的两端需要是当前数据集的有效 episode。")
        ranges.append(tuple(indices[positions[start] : positions[end] + 1]))
    return ordered_ranges(ranges)


@dataclass(frozen=True)
class Lineage:
    origin: Origin
    coverage: tuple[Span, ...]
    clips: dict[int, OriginalClip]
    review_part: bool

    def for_part(self, selected: tuple[int, ...]) -> Lineage:
        indices = list(self.clips)
        first = indices.index(selected[0])
        stop = first + len(selected)
        if tuple(indices[first:stop]) != selected:
            raise ValueError("每个分卷需要选择连续的 episode 范围。")
        # Assign previously deleted frames between clips to the preceding part.
        start = self.origin.position(self.clips[selected[0]]).start if first else self.coverage[0].start
        end = (
            self.origin.position(self.clips[indices[stop]]).start
            if stop < len(indices)
            else self.coverage[-1].end
        )
        window = Span(start, end)
        coverage = tuple(span.intersection(window) for span in self.coverage if span.intersects(window))
        return Lineage(self.origin, coverage, {index: self.clips[index] for index in selected}, True)

    def json(self) -> dict:
        return {
            "version": 1,
            "origin": {
                "fingerprint": self.origin.fingerprint,
                "repo_id": self.origin.repo_id,
                "episodes": [
                    {"index": index, "frames": frames} for index, frames in self.origin.lengths.items()
                ],
            },
            "coverage": [span.json() for span in self.coverage],
            "clips": [
                {"episode": local, "source_episode": clip.episode, **clip.span.json()}
                for local, clip in self.clips.items()
            ],
            "review_part": self.review_part,
        }


def _natural(value: object) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("分卷编号或帧范围无效。")
    return value


def _span(row: dict) -> Span:
    return Span(_natural(row["start"]), _natural(row["end"]))


def read_lineage(source: SourceDataset, *, required: bool = False) -> Lineage:
    lengths = {index: episode.length for index, episode in source.episodes.items()}
    if "lineage" not in source.provenance:
        if required or not lengths:
            raise ValueError(f"{source.root.name} 缺少分卷来源记录。请选择由工作台拆分或导出的分卷。")
        origin = Origin(source.signature, source.repo_id, lengths)
        clips = {index: OriginalClip(index, Span(0, frames)) for index, frames in lengths.items()}
        return Lineage(origin, (Span(0, origin.frames),), clips, False)
    try:
        raw = source.provenance["lineage"]
        if raw["version"] != 1 or type(raw["review_part"]) is not bool:
            raise ValueError("分卷来源记录的版本无效。")
        identity = raw["origin"]
        fingerprint, repo_id = identity["fingerprint"], identity["repo_id"]
        if not isinstance(fingerprint, str) or not fingerprint or not isinstance(repo_id, str) or not repo_id:
            raise ValueError("原始数据集身份无效。")
        entries = [(_natural(row["index"]), _natural(row["frames"])) for row in identity["episodes"]]
        origin_lengths = dict(sorted(entries))
        if not entries or len(entries) != len(origin_lengths) or not all(origin_lengths.values()):
            raise ValueError("原始 episode 清单无效。")
        origin = Origin(fingerprint, repo_id, origin_lengths)
        coverage = joined_coverage(origin, (_span(row) for row in raw["coverage"]))
        clips = {}
        for row in raw["clips"]:
            index, original = _natural(row["episode"]), _natural(row["source_episode"])
            span = _span(row)
            if index in clips or not 0 <= span.start < span.end <= origin.lengths[original]:
                raise ValueError("分卷的原始片段无效。")
            clips[index] = OriginalClip(original, span)
        if clips.keys() != lengths.keys():
            raise ValueError("来源记录与当前 episode 清单不一致。")
        starts = [span.start for span in coverage]
        previous_end = 0
        for index, frames in lengths.items():
            clip = clips[index]
            position = origin.position(clip)
            section = bisect_right(starts, position.start) - 1
            if (
                position.length != frames
                or position.start < previous_end
                or section < 0
                or position.end > coverage[section].end
            ):
                raise ValueError("分卷片段的长度、顺序或范围不一致。")
            previous_end = position.end
        return Lineage(origin, coverage, {index: clips[index] for index in lengths}, raw["review_part"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{source.root.name} 的分卷来源记录无效：{error}") from error
