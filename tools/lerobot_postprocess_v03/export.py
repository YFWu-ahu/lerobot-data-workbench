"""Materialize an editor draft as a new, independently usable LeRobot v3 dataset."""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import chain, groupby, pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets import LeRobotDataset, write_stats
from lerobot.datasets.compute_stats import (
    aggregate_stats,
    auto_downsample_height_width,
    compute_episode_stats,
    get_feature_stats,
    sample_indices,
)
from lerobot.datasets.io_utils import write_tasks
from lerobot.datasets.language import (
    language_events_arrow_type,
    language_feature_info,
    language_persistent_arrow_type,
)

from .edits import (
    EVENTS,
    PERSISTENT,
    EpisodeEdits,
    Label,
    Span,
    check_corrections,
    kept_spans,
    parse_edits,
    rebase_language,
    subtask_runs,
)
from .lineage import Lineage, OriginalClip, read_lineage
from .media import export_video, read_frames
from .source import Episode, SourceDataset

LOGGER = logging.getLogger(__name__)
Progress = Callable[[float, str], None]


@dataclass(frozen=True)
class Clip:
    source: SourceDataset
    episode: Episode
    span: Span
    edits: EpisodeEdits
    original: OriginalClip
    index: int = 0
    from_index: int = 0
    status: str = "pending"

    @property
    def length(self) -> int:
        return self.span.length

    @property
    def whole(self) -> bool:
        return self.span == Span(0, self.episode.length)


def planned_clips(source: SourceDataset, snapshot: dict, lineage: Lineage) -> Iterator[Clip]:
    for index, original in lineage.clips.items():
        episode = source.episodes[index]
        raw = snapshot["episodes"].get(str(index), {})
        edits = parse_edits(raw, episode.length)
        if edits.corrections:
            if source.provenance.get("lineage", {}).get("review_part") or source.provenance.get(
                "distribution"
            ):
                raise ValueError("分卷不允许直接修订原标签，请在完整数据集中进行负责人纠错。")
            check_corrections(source.existing_labels(index), edits)
        for span in kept_spans(episode.length, edits.cuts):
            state = snapshot.get("states", source.states).get(str(index), "pending")
            yield Clip(source, episode, span, edits, original.slice(span), status=state)


def schedule(clips: Iterable[Clip]) -> list[Clip]:
    sequence, offset = [], 0
    for clip in clips:
        sequence.append(replace(clip, index=len(sequence), from_index=offset))
        offset += clip.length
    return sequence


def _safe_output(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("数据集路径模板指向导出目录之外。")
    return path


def validate_name(name: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
        raise ValueError("导出名称使用 1–80 个英文字母、数字、下划线或连字符。")


@contextmanager
def staged_output(
    export_root: Path,
    name: str,
    sources: Sequence[SourceDataset],
) -> Iterator[tuple[Path, Path]]:
    validate_name(name)
    export_root = export_root.resolve(strict=True)
    target = _safe_output(export_root, name)
    if any(target.is_relative_to(source.root) for source in sources):
        raise ValueError("请选择源数据集之外的导出目录。")
    if target.exists():
        raise ValueError(f"导出目录已存在：{name}。请选择新名称。")
    staging = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=export_root))
    try:
        yield staging, target
        if os.name == "nt":
            # Windows rename fails if the destination already exists, even for empty directories.
            staging.rename(target)
        else:
            target.mkdir()
            try:
                staging.replace(target)
            except OSError:
                target.rmdir()
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _language_array(rows: list[list[dict] | None], column: str) -> pa.ListArray:
    """Keep one Arrow-compatible schema, including on shards with no labels."""
    type_ = language_persistent_arrow_type() if column == PERSISTENT else language_events_arrow_type()
    fields = list(type_.value_type)
    offsets, flat = [0], []
    for row in rows:
        flat.extend(row or ())
        offsets.append(len(flat))
    arrays = []
    for field in fields:
        values = [row.get(field.name) for row in flat]
        if field.name != "tool_calls":
            arrays.append(pa.array(values, type=field.type))
            continue
        # pa.array cannot directly construct lists of nested JSON extension values.
        # Construct the JSON strings and wrap their Arrow storage before making lists.
        tool_offsets, tool_json = [0], []
        for calls in values:
            tool_json.extend(
                item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                for item in calls or ()
            )
            tool_offsets.append(len(tool_json))
        storage = pa.array(tool_json, type=pa.string())
        if isinstance(field.type.value_type, pa.BaseExtensionType):
            storage = pa.ExtensionArray.from_storage(field.type.value_type, storage)
        arrays.append(
            pa.ListArray.from_arrays(
                pa.array(tool_offsets, type=pa.int32()),
                storage,
                mask=pa.array([value is None for value in values], type=pa.bool_()),
            )
        )
    return pa.ListArray.from_arrays(
        pa.array(offsets, type=pa.int32()),
        pa.StructArray.from_arrays(arrays, fields=fields),
        mask=pa.array([row is None for row in rows], type=pa.bool_()),
    )


def _column(table: pa.Table, name: str) -> list:
    return table[name].to_pylist() if name in table.column_names else [[] for _ in range(len(table))]


def _replace(table: pa.Table, name: str, array: pa.Array) -> pa.Table:
    position = table.schema.get_field_index(name)
    if position < 0:
        return table.append_column(name, array)
    return table.set_column(position, name, array)


def edited_table(clip: Clip, language: bool, tasks: dict[str, int]) -> tuple[pa.Table, list[str]]:
    source = clip.source
    original = source.table(clip.episode.index)
    table = original.slice(clip.span.start, clip.length).replace_schema_metadata(None)
    clip_tasks = [clip.edits.task or source.tasks[key] for key in table["task_index"].to_pylist()]
    table = _replace(
        table, "task_index", pa.array([tasks[t] for t in clip_tasks], type=table["task_index"].type)
    )
    if language:
        if (
            clip.whole
            and not any(label.kind != "note" for label in clip.edits.labels)
            and not any(c.original.kind != "note" for c in clip.edits.corrections)
        ):
            persistent, events = _column(table, PERSISTENT), _column(table, EVENTS)
        else:
            persistent, events = rebase_language(
                _column(original, PERSISTENT),
                _column(original, EVENTS),
                original["timestamp"].to_pylist(),
                clip.span,
                source.fps,
                clip.edits.labels,
                clip.edits.corrections,
            )
        table = _replace(table, PERSISTENT, _language_array(persistent, PERSISTENT))
        table = _replace(table, EVENTS, _language_array(events, EVENTS))
    frames = np.arange(clip.length)
    for key, values in {
        "episode_index": np.full(clip.length, clip.index),
        "frame_index": frames,
        "timestamp": frames / source.fps,
        "index": frames + clip.from_index,
    }.items():
        table = _replace(table, key, pa.array(values, type=table[key].type))
    return table, list(dict.fromkeys(clip_tasks))


def _video_shards(source: SourceDataset, root: Path, clips: list[Clip], progress: Progress) -> list[dict]:
    groups: dict[tuple[str, Path], list[Clip]] = {}
    for clip in clips:
        for camera, segment in clip.episode.videos.items():
            groups.setdefault((camera, segment.path), []).append(clip)
    result: list[dict] = [{} for _ in clips]
    camera_files: Counter[str] = Counter()
    for step, ((camera, before), members) in enumerate(groups.items()):
        members.sort(key=lambda clip: (clip.episode.videos[camera].start, clip.span.start))
        chunk, file = _shard_indices(source, camera_files[camera])
        camera_files[camera] += 1
        relative = source.info["video_path"].format(video_key=camera, chunk_index=chunk, file_index=file)
        output = _safe_output(root, relative)
        ranges = []
        offset = 0
        for clip in members:
            original_start = clip.episode.videos[camera].start
            ranges.append(Span(original_start + clip.span.start, original_start + clip.span.end))
            field = f"videos/{camera}"
            result[clip.index].update(
                {
                    f"{field}/chunk_index": chunk,
                    f"{field}/file_index": file,
                    f"{field}/from_timestamp": offset / source.fps,
                    f"{field}/to_timestamp": (offset + clip.length) / source.fps,
                }
            )
            offset += clip.length
        status = f"同步导出相机分片 {step + 1}/{len(groups)} · {camera.removeprefix('observation.images.')}"

        def update(fraction: float, step: int = step, status: str = status) -> None:
            progress(0.04 + 0.65 * (step + fraction) / len(groups), status)

        update(0)
        export_video(before, output, ranges, source.fps, source.features[camera].get("info", {}), update)
    return result


def _shard_indices(source: SourceDataset, shard: int) -> tuple[int, int]:
    return divmod(shard, int(source.info.get("chunks_size", 1000)))


def _camera_stats(source: SourceDataset, root: Path, clip: Clip, video: dict, camera: str) -> dict:
    old = {
        key.split("/")[-1]: np.asarray(value)
        for key, value in clip.episode.metadata.items()
        if key.startswith(f"stats/{camera}/") and value is not None
    }
    if clip.whole and {"min", "max", "mean", "std", "count", "q01", "q99"} <= old.keys():
        return old
    field = f"videos/{camera}"
    path = _safe_output(
        root,
        source.info["video_path"].format(
            video_key=camera,
            chunk_index=video[f"{field}/chunk_index"],
            file_index=video[f"{field}/file_index"],
        ),
    )
    start = round(video[f"{field}/from_timestamp"] * source.fps)
    ranges = [Span(start + i, start + i + 1) for i in sample_indices(clip.length)]
    images = np.stack(
        [
            auto_downsample_height_width(frame.to_ndarray(format="rgb24").transpose(2, 0, 1))
            for frame in read_frames(path, source.fps, ranges)
        ]
    )
    stats = get_feature_stats(images, axis=(0, 2, 3), keepdims=True)
    return {
        key: np.array([clip.length]) if key == "count" else np.squeeze(value / 255.0, axis=0)
        for key, value in stats.items()
    }


def _episode_stats(source: SourceDataset, root: Path, clip: Clip, table: pa.Table, video: dict) -> dict:
    arrays = {
        name: np.asarray(table[name].to_pylist())
        for name, feature in source.features.items()
        if feature["dtype"] not in {"video", "image", "string", "language"} and name in table.column_names
    }
    if any(not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError(f"episode {clip.episode.index} 的保留帧含 NaN 或无穷值。")
    stats = compute_episode_stats(arrays, source.features)
    stats.update({camera: _camera_stats(source, root, clip, video, camera) for camera in source.camera_keys})
    return stats


def _tabular_shards(
    source: SourceDataset,
    root: Path,
    clips: list[Clip],
    videos: list[dict],
    language: bool,
    progress: Progress,
    task_ids: dict[str, int],
) -> tuple[list[dict], list[dict], int]:
    metadata: list[dict] = [{} for _ in clips]
    statistics: list[dict] = [{} for _ in clips]
    labeled_frames = 0
    done = 0
    # The dataset reader concatenates Parquet shards by filename, so write them in episode order.
    runs = groupby(clips, key=lambda clip: clip.episode.data_path)
    for shard, (_, group) in enumerate(runs):
        chunk, file = _shard_indices(source, shard)
        relative = source.info["data_path"].format(chunk_index=chunk, file_index=file)
        target = _safe_output(root, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        first_clip = next(group)
        first, tasks = edited_table(first_clip, language, task_ids)
        with pq.ParquetWriter(target, first.schema, compression="snappy") as writer:
            for clip in chain((first_clip,), group):
                table, clip_tasks = (
                    (first, tasks) if clip is first_clip else edited_table(clip, language, task_ids)
                )
                # All frames in a clip occupy one row group, as in the native v3 writer.
                table = table.select(first.column_names)
                if language:
                    labeled_frames += sum(
                        interval.length
                        for interval, _ in subtask_runs(
                            table[PERSISTENT].to_pylist(), table["timestamp"].to_pylist()
                        )
                    )
                writer.write_table(table, row_group_size=clip.length)
                stats = _episode_stats(source, root, clip, table, videos[clip.index])
                statistics[clip.index] = stats
                row = {
                    key: value for key, value in clip.episode.metadata.items() if not key.startswith("stats/")
                }
                row.update(videos[clip.index])
                row.update(
                    {
                        "episode_index": clip.index,
                        "tasks": clip_tasks,
                        "length": clip.length,
                        "dataset_from_index": clip.from_index,
                        "dataset_to_index": clip.from_index + clip.length,
                        "data/chunk_index": chunk,
                        "data/file_index": file,
                        "meta/episodes/chunk_index": 0,
                        "meta/episodes/file_index": 0,
                    }
                )
                row.update(
                    {
                        f"stats/{feature}/{key}": value.tolist()
                        for feature, values in stats.items()
                        for key, value in values.items()
                    }
                )
                metadata[clip.index] = row
                done += 1
                progress(0.69 + 0.23 * done / len(clips), f"写入动作、标签与统计 {done}/{len(clips)}")
    return metadata, statistics, labeled_frames


def _review_labels(sources: Sequence[SourceDataset], clips: list[Clip]) -> list[dict]:
    by_episode: dict[tuple[SourceDataset, int], list[Label]] = {}
    for source in sources:
        for old in source.review_labels:
            by_episode.setdefault((source, old["episode"]), []).append(
                Label(Span(old["start"], old["end"]), "note", old["text"])
            )
    output = []
    for clip in clips:
        changes = {c.original: c.replacement for c in clip.edits.corrections}
        notes = by_episode.get((clip.source, clip.episode.index), [])
        labels = [changes.get(note, note) for note in notes] + list(clip.edits.labels)
        for label in labels:
            if label is not None and label.kind == "note" and label.span.intersects(clip.span):
                span = label.span.intersection(clip.span)
                output.append(
                    {
                        "episode": clip.index,
                        "start": span.start - clip.span.start,
                        "end": span.end - clip.span.start,
                        "text": label.text,
                    }
                )
    return output


def _write_metadata(
    sources: Sequence[SourceDataset],
    folder: Path,
    info: dict,
    clips: list[Clip],
    metadata: list[dict],
    statistics: list[dict],
    lineage: Lineage,
    revision: int | None,
    task_ids: dict[str, int],
    distribution: dict | None,
) -> None:
    source = sources[0]
    episodes = folder / "meta" / "episodes" / "chunk-000"
    episodes.mkdir(parents=True)
    keys = dict.fromkeys(key for episode in metadata for key in episode)
    columns = {key: [row.get(key) for row in metadata] for key in keys}
    if not metadata:
        columns = {"episode_index": pa.array([], type=pa.int64())}
    pq.write_table(pa.table(columns), episodes / "file-000.parquet")
    if {v: k for k, v in task_ids.items()} == source.tasks:
        shutil.copy2(source.tasks_path, folder / "meta" / "tasks.parquet")
    else:
        write_tasks(
            pd.DataFrame(
                {"task_index": list(task_ids.values())}, index=pd.Index(list(task_ids), name="task")
            ),
            folder,
        )
    info.update(
        total_episodes=len(clips),
        total_frames=sum(clip.length for clip in clips),
        total_tasks=len(task_ids),
        splits={"train": f"0:{len(clips)}"},
    )
    if "total_videos" in info:
        info["total_videos"] = len(list((folder / "videos").rglob("*.mp4")))
    (folder / "meta" / "info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_stats(aggregate_stats(statistics) if statistics else {}, folder)
    source_slots = {part: i for i, part in enumerate(sources)}
    provenance = {
        "postprocess_version": "0.3.2",
        "subtask_encoding": "per_sample",
        "legacy_subtasks": any(part.legacy_subtasks for part in sources),
        "source_repo_id": source.repo_id,
        "source_fingerprint": source.signature,
        "draft_revision": revision,
        "clips": [
            {
                "episode": clip.index,
                "source_episode": clip.episode.index,
                "source": source_slots[clip.source],
                **clip.span.json(),
            }
            for clip in clips
        ],
        "sources": [{"repo_id": part.repo_id, "fingerprint": part.signature} for part in sources],
        "review_labels": _review_labels(sources, clips),
        "review_states": {str(c.index): c.status for c in clips},
        "masks": {
            key: {
                str(c.index): [
                    f - c.span.start
                    for f in c.source.masks.get(key, {}).get(c.episode.index, ())
                    if c.span.start <= f < c.span.end
                ]
                for c in clips
            }
            for key in source.camera_keys
            if any(key in part.masks for part in sources)
        },
        "distribution": distribution,
        "lineage": lineage.json(),
    }
    (folder / "meta" / "postprocess.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _verify_export(source: SourceDataset, root: Path, repo_id: str, clips: list[Clip]) -> None:
    indices = {0, len(clips) - 1}
    for index, clip in enumerate(clips):
        if not clip.whole or clip.edits.labels or clip.edits.corrections:
            indices.add(index)
            if (
                index + 1 < len(clips)
                and clips[index + 1].source is clip.source
                and clips[index + 1].episode.index == clip.episode.index
            ):
                indices.add(index + 1)
            break
    for index, (left, right) in enumerate(pairwise(clips)):
        if left.source is not right.source:
            indices.update((index, index + 1))
            break
    selected = sorted(indices)
    dataset = LeRobotDataset(
        repo_id,
        root=root,
        episodes=selected,
        video_backend="pyav",
        delta_timestamps={"action": [0.0, 1 / source.fps]},
    )
    offset = 0
    for index in selected:
        clip = clips[index]
        for position in {0, clip.length - 1}:
            item = dataset[offset + position]
            original = clip.source.table(clip.episode.index)["action"][clip.span.start + position].as_py()
            if int(item["episode_index"]) != index or int(item["frame_index"]) != position:
                raise ValueError("训练读取校验失败：episode 或帧索引错位。")
            if not np.array_equal(
                item["action"][0].numpy(), np.asarray(original, dtype=item["action"].numpy().dtype)
            ):
                raise ValueError("训练读取校验失败：导出的动作与源动作不一致。")
            if any(key not in item for key in source.camera_keys):
                raise ValueError("训练读取校验失败：导出的相机不完整。")
        offset += clip.length


def export_dataset(
    source: SourceDataset,
    snapshot: dict,
    export_root: Path,
    name: str,
    progress: Progress,
    *,
    part: Lineage | None = None,
    distribution: dict | None = None,
) -> dict:
    if snapshot.get("source") != source.signature:
        raise ValueError("该草稿不属于当前数据集。")
    lineage = part or read_lineage(source)
    clips = schedule(planned_clips(source, snapshot, lineage))
    input_frames = sum(source.episodes[index].length for index in lineage.clips)
    return materialize(
        (source,),
        clips,
        lineage,
        export_root,
        name,
        progress,
        input_frames,
        snapshot["revision"],
        distribution,
    )


def materialize(
    sources: Sequence[SourceDataset],
    clips: list[Clip],
    lineage: Lineage,
    export_root: Path,
    name: str,
    progress: Progress,
    input_frames: int,
    revision: int | None = None,
    distribution: dict | None = None,
) -> dict:
    if not clips and not lineage.review_part:
        raise ValueError("草稿已删除所有帧，无法导出空训练集。")
    source = sources[0]
    for part in sources:
        part.verify_unchanged()
    output_lineage = Lineage(
        lineage.origin,
        lineage.coverage,
        {clip.index: clip.original for clip in clips},
        lineage.review_part,
    )
    info = copy.deepcopy(source.info)
    language = any(key in part.features for part in sources for key in (PERSISTENT, EVENTS)) or any(
        label.kind != "note" for clip in clips for label in clip.edits.labels
    )
    if language:
        info["features"].update(language_feature_info())
    owner = lineage.origin.repo_id
    task_ids = dict.fromkeys(task for part in sources for task in part.tasks.values())
    task_ids.update(dict.fromkeys(c.edits.task for c in clips if c.edits.task))
    task_ids = {task: index for index, task in enumerate(task_ids)}
    repo_id = f"{owner.split('/')[0]}/{name}" if "/" in owner else name
    with staged_output(export_root, name, sources) as (staging, target):
        videos = _video_shards(source, staging, clips, progress)
        metadata, statistics, labeled_frames = _tabular_shards(
            source, staging, clips, videos, language, progress, task_ids
        )
        _write_metadata(
            sources,
            staging,
            info,
            clips,
            metadata,
            statistics,
            output_lineage,
            revision,
            task_ids,
            distribution,
        )
        if clips:
            progress(0.94, "用 LeRobotDataset 验证动作窗口和相机")
            _verify_export(source, staging, repo_id, clips)
        for part in sources:
            part.verify_unchanged()
    return {
        "root": str(target),
        "repo_id": repo_id,
        "episodes": info["total_episodes"],
        "frames": info["total_frames"],
        "removed": input_frames - info["total_frames"],
        "revision": revision,
        "language": language,
        "unlabeled_frames": info["total_frames"] - labeled_frames,
    }
