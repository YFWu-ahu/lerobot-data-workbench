"""Read LeRobot v3 episodes without copying, unpacking, or rewriting the source."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .edits import EVENTS, PERSISTENT, subtask_runs


@dataclass(frozen=True)
class VideoSegment:
    path: Path
    chunk: int
    file: int
    start: int
    end: int


@dataclass(frozen=True)
class Episode:
    index: int
    length: int
    data_path: Path
    videos: dict[str, VideoSegment]
    metadata: dict[str, Any]


class SourceDataset:
    """Only reads the local Parquet/MP4 storage backend supported by v3."""

    def __init__(self, root: Path, repo_id: str) -> None:
        self.root = root.resolve(strict=True)
        self.repo_id = repo_id
        self.info_path = self.path("meta/info.json")
        self.info = json.loads(self.info_path.read_text(encoding="utf-8"))
        self.features = self.info["features"]
        self.fps = int(self.info["fps"])
        if self.info["codebase_version"] != "v3.0" or not self.info.get("video_path"):
            raise ValueError("需要本地 LeRobot v3 Parquet/MP4 数据集。")
        if self.fps < 1 or self.fps != self.info["fps"]:
            raise ValueError("需要整数 FPS 的恒定帧率数据集。")
        if any(
            value["dtype"] == "image"
            or (value["dtype"] == "video" and value.get("info", {}).get("video.is_depth_map"))
            or (value["dtype"] == "video" and value.get("info", {}).get("has_audio"))
            for value in self.features.values()
        ):
            raise ValueError("目前支持 RGB 视频；嵌入图像、深度视频和带音轨的视频不在处理范围内。")
        self.camera_keys = tuple(key for key, value in self.features.items() if value["dtype"] == "video")
        if (
            not self.camera_keys
            or "action" not in self.features
            or len(self.features["action"]["shape"]) != 1
        ):
            raise ValueError("数据集需含至少一路 RGB 相机，以及一维 action 向量。")
        self.action_names = self._names("action")
        self.state_names = self._names("observation.state")
        self.tasks_path = self.path("meta/tasks.parquet")
        task_rows = pq.read_table(self.tasks_path).to_pylist()
        self.tasks = {int(row["task_index"]): str(row["task"]) for row in task_rows}
        metadata_paths = sorted((self.root / "meta" / "episodes").glob("*/*.parquet"))
        if not metadata_paths:
            raise ValueError("未找到 meta/episodes 下的 episode 元数据。")
        rows = [
            row
            for path in metadata_paths
            for row in pq.read_table(self.path(path.relative_to(self.root))).to_pylist()
        ]
        self.episodes = {int(row["episode_index"]): self._episode(row) for row in rows}
        self.episodes = dict(sorted(self.episodes.items()))
        if len(self.episodes) != len(rows) or len(rows) != self.info["total_episodes"]:
            raise ValueError("episode 元数据缺失或者包含重复的 episode_index。")
        if sum(ep.length for ep in self.episodes.values()) != self.info["total_frames"]:
            raise ValueError("episode 长度之和与 meta/info.json 的总帧数不同。")
        provenance = self.root / "meta" / "postprocess.json"
        self.provenance = (
            json.loads(self.path("meta/postprocess.json").read_text(encoding="utf-8"))
            if provenance.is_file()
            else {}
        )
        if not isinstance(self.provenance, dict):
            raise ValueError("meta/postprocess.json 中的分卷记录格式无效。")
        self.review_labels = self.provenance.get("review_labels", [])
        self.states = self.provenance.get("review_states", {})
        self.masks: dict[str, dict[int, tuple[int, ...]]] = {}
        self.files = {
            self.info_path,
            self.tasks_path,
            *(self.path(path.relative_to(self.root)) for path in metadata_paths),
            *(ep.data_path for ep in self.episodes.values()),
            *(v.path for ep in self.episodes.values() for v in ep.videos.values()),
        }
        if provenance.is_file():
            self.files.add(self.path("meta/postprocess.json"))
        if (self.root / "meta" / "stats.json").is_file():
            self.files.add(self.path("meta/stats.json"))
        if (self.root / "masking_report.json").is_file():
            report = self.path("masking_report.json")
            self.files.add(report)
            data = json.loads(report.read_text(encoding="utf-8"))
            camera = data.get("camera")
            if camera in self.camera_keys and data.get("selected_local_frame_indices_by_episode"):
                self._add_mask(camera, data["selected_local_frame_indices_by_episode"])
        for camera, mapping in self.provenance.get("masks", {}).items():
            self._add_mask(camera, mapping)
        self.signature = self._fingerprint()

    def _add_mask(self, camera: str, mapping: dict) -> None:
        if camera not in self.camera_keys or not isinstance(mapping, dict):
            raise ValueError("遮罩记录的相机无效。")
        converted = {}
        for key, frames in mapping.items():
            i = int(key)
            if i not in self.episodes or any(
                type(f) is not int or not 0 <= f < self.episodes[i].length for f in frames
            ):
                raise ValueError("遮罩记录与帧范围不一致。")
            converted[i] = tuple(sorted(set(frames)))
        self.masks[camera] = converted

    def path(self, relative: str | Path) -> Path:
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"引用的文件不在本地数据集内：{relative}")
        return path

    def _names(self, key: str) -> list[str]:
        if key not in self.features:
            return []
        feature = self.features[key]
        count = feature["shape"][0]
        names = feature.get("names")
        if key == "observation.state" and len(feature["shape"]) != 1:
            raise ValueError("仅支持一维 observation.state。")
        return (
            list(names)
            if (
                isinstance(names, (tuple, list))
                and len(names) == count
                and all(isinstance(n, str) for n in names)
                and len(set(names)) == count
            )
            else [f"{key}[{i}]" for i in range(count)]
        )

    def _episode(self, row: dict[str, Any]) -> Episode:
        index, length = int(row["episode_index"]), int(row["length"])
        if length < 1 or index < 0:
            raise ValueError(f"episode {index} 的帧数或编号无效。")
        data = self.path(
            self.info["data_path"].format(
                chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
            )
        )
        videos = {}
        for camera in self.camera_keys:
            key = f"videos/{camera}"
            chunk, file = int(row[f"{key}/chunk_index"]), int(row[f"{key}/file_index"])
            start = round(row[f"{key}/from_timestamp"] * self.fps)
            end = round(row[f"{key}/to_timestamp"] * self.fps)
            if start < 0 or end - start != length:
                raise ValueError(f"episode {index} 的 {camera} 视频范围与数据行不一致。")
            path = self.path(
                self.info["video_path"].format(video_key=camera, chunk_index=chunk, file_index=file)
            )
            videos[camera] = VideoSegment(path, chunk, file, start, end)
        return Episode(index, length, data, videos, row)

    def _fingerprint(self) -> str:
        digest = hashlib.sha256(str(self.root).encode())
        for path in sorted(self.files):
            info = path.stat()
            digest.update(f"{path.relative_to(self.root)}:{info.st_size}:{info.st_mtime_ns}\n".encode())
        return digest.hexdigest()

    def verify_unchanged(self) -> None:
        if self._fingerprint() != self.signature:
            raise ValueError("源数据在打开后发生变化，请重新载入数据集再导出。")

    @property
    def legacy_subtasks(self) -> bool:
        """Older exports could synthesize task text without recording its origin."""
        return bool(
            self.provenance.get("legacy_subtasks")
            or (self.provenance.get("lineage") and not self.provenance.get("subtask_encoding"))
        )

    @lru_cache(maxsize=8)
    def table(self, index: int) -> pa.Table:
        episode = self.episodes[index]
        table = pq.read_table(episode.data_path, filters=[("episode_index", "=", index)])
        if len(table) != episode.length or not np.array_equal(
            table["frame_index"].to_numpy(), np.arange(episode.length)
        ):
            raise ValueError(f"episode {index} 的数据帧不连续。")
        if not np.allclose(
            table["timestamp"].to_numpy(), np.arange(episode.length) / self.fps, rtol=0, atol=2e-5
        ):
            raise ValueError(f"episode {index} 的时间戳未与 {self.fps} FPS 帧网格对齐。")
        return table

    def subtasks(self, index: int, table: pa.Table | None = None) -> list[dict]:
        """Read only language and frame metadata when scanning for gaps."""
        if table is None:
            if PERSISTENT not in self.features:
                return []
            episode = self.episodes[index]
            table = pq.read_table(
                episode.data_path,
                columns=["frame_index", "timestamp", PERSISTENT],
                filters=[("episode_index", "=", index)],
            )
            if len(table) != episode.length or not np.array_equal(
                table["frame_index"].to_numpy(), np.arange(episode.length)
            ):
                raise ValueError(f"Episode {index} 的数据帧不连续，无法核对子任务。")
            if not np.allclose(
                table["timestamp"].to_numpy(), np.arange(episode.length) / self.fps, rtol=0, atol=2e-5
            ):
                raise ValueError(f"Episode {index} 的时间戳异常，无法核对子任务。")
        if PERSISTENT not in table.column_names:
            return []
        return [
            {**interval.json(), "text": atom["content"], "kind": "subtask"}
            for interval, atom in subtask_runs(table[PERSISTENT].to_pylist(), table["timestamp"].to_pylist())
        ]

    def existing_labels(self, index: int) -> list[dict]:
        table = self.table(index)
        labels = [
            dict(start=row["start"], end=row["end"], text=row["text"], kind="note")
            for row in self.review_labels
            if row["episode"] == index
        ]
        labels.extend(self.subtasks(index, table))
        if EVENTS in table.column_names:
            for frame, rows in enumerate(table[EVENTS].to_pylist()):
                for row in rows or ():
                    labels.append(
                        dict(
                            start=frame,
                            end=frame + 1,
                            text=row.get("content") or row.get("style") or "语言事件",
                            kind="event",
                            style=row.get("style"),
                            **(
                                {"structured": True}
                                if row.get("tool_calls") or not row.get("content")
                                else {}
                            ),
                        )
                    )
        return sorted(labels, key=lambda label: (label["start"], label["end"]))
