"""Regression checks for mixed shards, edit isolation, and training boundaries."""

from __future__ import annotations

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.io_utils import write_tasks
from lerobot.datasets.language import language_feature_info
from lerobot.datasets.language_render import active_at
from lerobot.datasets.utils import DEFAULT_DATA_PATH, DEFAULT_VIDEO_PATH
from lerobot.utils.constants import DEFAULT_FEATURES

from .edits import Conflict, DraftStore, kept_spans, parse_edits
from .export import EVENTS, PERSISTENT, _language_array, export_dataset
from .lineage import episode_ranges, read_lineage
from .partition import merge_dataset, split_dataset
from .source import SourceDataset


def _fixture(root: Path, episode_count: int = 2) -> None:
    cameras = ("observation.images.fixed", "observation.images.handeye")
    width, height, fps, length = 48, 32, 10, 4 * episode_count
    rgb = {
        "dtype": "video",
        "shape": [height, width, 3],
        "names": ["height", "width", "channels"],
        "info": {
            "video.fps": fps,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.crf": 0,
            "video.g": 30,
            "video.preset": "veryfast",
            "video.width": width,
            "video.height": height,
            "video.channels": 3,
            "has_audio": False,
        },
    }
    numeric = {"dtype": "float32", "shape": [2], "names": ["one.pos", "two.pos"]}
    features = {
        **DEFAULT_FEATURES,
        "action": numeric,
        "observation.state": numeric,
        **{camera: rgb for camera in cameras},
        **language_feature_info(),
    }
    metadata = []
    actions = pa.array([[float(i), 10.0] for i in range(length)], type=pa.list_(pa.float32(), 2))
    persistent = {
        "role": "assistant",
        "style": "subtask",
        "timestamp": 0.0,
        "camera": None,
        "content": "Preserve this label",
        "tool_calls": None,
    }
    existing_event = {
        "role": "user",
        "style": "interjection",
        "content": "Original event",
        "camera": None,
        "tool_calls": None,
    }
    table = pa.table(
        {
            "action": actions,
            "observation.state": actions,
            "episode_index": [i // 4 for i in range(length)],
            "frame_index": list(range(4)) * episode_count,
            "index": list(range(length)),
            "task_index": [0] * length,
            "timestamp": pa.array([i / fps for i in range(4)] * episode_count, type=pa.float32()),
            PERSISTENT: _language_array([[]] * 4 + [[persistent]] * 4 + [[]] * (length - 8), PERSISTENT),
            EVENTS: _language_array([[]] * 6 + [[existing_event]] + [[]] * (length - 7), EVENTS),
        }
    )
    data = root / DEFAULT_DATA_PATH.format(chunk_index=0, file_index=0)
    data.parent.mkdir(parents=True)
    pq.write_table(table, data, row_group_size=4)
    for i in range(episode_count):
        episode = {
            "episode_index": i,
            "length": 4,
            "tasks": ["fixture"],
            "dataset_from_index": i * 4,
            "dataset_to_index": (i + 1) * 4,
            "data/chunk_index": 0,
            "data/file_index": 0,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for camera in cameras:
            prefix = f"videos/{camera}"
            episode.update(
                {
                    f"{prefix}/chunk_index": 0,
                    f"{prefix}/file_index": 0,
                    f"{prefix}/from_timestamp": i * 4 / fps,
                    f"{prefix}/to_timestamp": (i + 1) * 4 / fps,
                }
            )
        metadata.append(episode)
    for camera_index, camera in enumerate(cameras):
        path = root / DEFAULT_VIDEO_PATH.format(video_key=camera, chunk_index=0, file_index=0)
        path.parent.mkdir(parents=True)
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=fps, options={"crf": "0", "g": "30"})
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            for i in range(length):
                image = np.full((height, width, 3), 12 + i * 20 % 220 + camera_index * 8, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                frame.pts, frame.time_base = i, Fraction(1, fps)
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    episodes = root / "meta" / "episodes" / "chunk-000"
    episodes.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(metadata), episodes / "file-000.parquet")
    write_tasks(pd.DataFrame({"task_index": [0]}, index=pd.Index(["fixture"], name="task")), root)
    (root / "meta" / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": fps,
                "robot_type": "so101",
                "data_path": DEFAULT_DATA_PATH,
                "video_path": DEFAULT_VIDEO_PATH,
                "total_episodes": episode_count,
                "total_frames": length,
                "total_tasks": 1,
                "splits": {"train": f"0:{episode_count}"},
                "features": features,
            }
        )
    )


class PostprocessTest(unittest.TestCase):
    def test_partial_subtask_survives_split_reedit_and_reverse_merge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            _fixture(base / "source")
            source = SourceDataset(base / "source", "fixture")
            label = {"start": 1, "end": 2, "kind": "subtask", "text": "fixture"}
            draft = {"source": source.signature, "revision": 1, "episodes": {"0": {"labels": [label]}}}

            def quiet(_fraction: float, _message: str) -> None:
                pass

            out = split_dataset(source, draft, [(0,), (1,)], base, "split", quiet)
            self.assertEqual([r["unlabeled_frames"] for r in out["parts"]], [3, 0])
            a, b = [SourceDataset(Path(out["root"]) / row["folder"], row["folder"]) for row in out["parts"]]
            self.assertEqual(a.subtasks(0), [label])
            extra = {"start": 3, "end": 4, "kind": "subtask", "text": "finish"}
            review = {"source": a.signature, "revision": 1, "episodes": {"0": {"labels": [extra]}}}
            revised = export_dataset(a, review, base, "reviewed", quiet)
            returned = SourceDataset(Path(revised["root"]), "reviewed")
            result = merge_dataset([b, returned], base, "merged", quiet)
            merged = SourceDataset(Path(result["root"]), "merged")
            self.assertEqual(result["unlabeled_frames"], 2)
            self.assertEqual(merged.tasks, source.tasks)
            self.assertEqual(merged.subtasks(0), [label, extra])
            self.assertEqual(merged.existing_labels(1), source.existing_labels(1))
            tab = merged.table(0)
            for frame, text in enumerate([None, "fixture", None, "finish"]):
                rows = tab[PERSISTENT][frame].as_py()
                active = active_at(tab["timestamp"][frame].as_py(), persistent=rows, style="subtask")
                self.assertEqual(active["content"] if active else None, text)
                if text is None:
                    self.assertEqual(rows, [])
            source.verify_unchanged()

    def test_stale_draft_and_merged_cuts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = DraftStore(Path(tmp) / "draft.json", "fixture", {0: 9})
            result = store.save(0, 0, {"cuts": [{"start": 4, "end": 5}, {"start": 5, "end": 7}]})
            cuts = parse_edits(result["episodes"]["0"], 9).cuts
            self.assertEqual([(x.start, x.end) for x in kept_spans(9, cuts)], [(0, 4), (7, 9)])
            with self.assertRaises(Conflict):
                store.save(0, 0, {"cuts": []})

    def test_cut_remaps_actions_and_preserves_other_episode_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            original = base / "original"
            _fixture(original)
            source = SourceDataset(original, "test/source")
            old_files = {path: path.read_bytes() for path in source.files}
            edits = {
                "cuts": [{"start": 1, "end": 2}],
                "labels": [
                    {"start": 2, "end": 3, "kind": "subtask", "text": "New subtask"},
                    {"start": 2, "end": 4, "kind": "note", "text": "Review"},
                    {"start": 3, "end": 4, "kind": "event", "text": "New event"},
                ],
            }
            exports = base / "exports"
            exports.mkdir()
            result = export_dataset(
                source,
                {"source": source.signature, "revision": 1, "episodes": {"0": edits}},
                exports,
                "modified",
                lambda *_: None,
            )
            derived = SourceDataset(Path(result["root"]), result["repo_id"])
            self.assertEqual([ep.length for ep in derived.episodes.values()], [1, 2, 4])
            self.assertEqual(
                derived.table(2)[PERSISTENT].to_pylist(), source.table(1)[PERSISTENT].to_pylist()
            )
            self.assertEqual(derived.table(2)[EVENTS].to_pylist(), source.table(1)[EVENTS].to_pylist())
            self.assertEqual(
                [row["content"] for row in derived.table(1)[PERSISTENT][0].as_py()],
                ["New subtask"],
            )
            self.assertEqual(derived.table(1)[PERSISTENT][1].as_py(), [])
            self.assertEqual(derived.existing_labels(1)[0]["end"], 1)
            self.assertEqual(derived.tasks, source.tasks)
            self.assertEqual(result["unlabeled_frames"], 2)
            self.assertEqual(derived.table(1)[EVENTS][1].as_py()[0]["content"], "New event")
            self.assertEqual(derived.review_labels, [{"episode": 1, "start": 0, "end": 2, "text": "Review"}])
            dataset = LeRobotDataset(
                result["repo_id"],
                root=derived.root,
                video_backend="pyav",
                delta_timestamps={"action": [0.0, 0.1]},
            )
            self.assertEqual(dataset[0]["action"][:, 0].tolist(), [0.0, 0.0])
            self.assertEqual(dataset[1]["action"][:, 0].tolist(), [2.0, 3.0])
            self.assertTrue(dataset[0]["pad.time.action"][1].item())
            self.assertGreater(
                float(dataset[1]["observation.images.fixed"].mean()),
                float(dataset[0]["observation.images.fixed"].mean()),
            )
            self.assertEqual({path: path.read_bytes() for path in source.files}, old_files)

    def test_review_parts_merge_in_original_order_with_cuts_and_labels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            original = base / "original"
            _fixture(original, episode_count=4)
            source = SourceDataset(original, "test/source")
            original_fingerprint = source.signature

            def progress(_fraction: float, _message: str) -> None:
                pass

            groups = episode_ranges(tuple(source.episodes), "3，2\n0–1")
            self.assertEqual(groups, [(0, 1), (2,), (3,)])
            with self.assertRaisesRegex(ValueError, "重叠"):
                episode_ranges(tuple(source.episodes), "0-2,2-3")
            result = split_dataset(
                source,
                {"source": source.signature, "revision": 0, "episodes": {}},
                groups,
                base,
                "assignments",
                progress,
            )
            paths = [Path(result["root"]) / part["folder"] for part in result["parts"]]
            # People can rename their copies. Local episode indices start at zero in each copy.
            renamed = base / "reviewer-one"
            paths[0].rename(renamed)
            first, second, third = [SourceDataset(path, path.name) for path in (renamed, *paths[1:])]
            self.assertEqual(read_lineage(third).clips[0].episode, 3)

            def review(part: SourceDataset, name: str, edits: dict) -> SourceDataset:
                output = export_dataset(
                    part,
                    {"source": part.signature, "revision": 1, "episodes": {"0": edits}},
                    base,
                    name,
                    progress,
                )
                return SourceDataset(Path(output["root"]), output["repo_id"])

            reviewed = review(
                first,
                "z-return",
                {
                    "cuts": [{"start": 1, "end": 2}],
                    "labels": [
                        {"start": 2, "end": 3, "kind": "subtask", "text": "Reviewer subtask"},
                        {"start": 2, "end": 4, "kind": "note", "text": "Reviewer note"},
                    ],
                },
            )
            deleted = review(second, "y-return", {"cuts": [{"start": 0, "end": 4}]})
            final_part = review(
                third,
                "a-return",
                {
                    "labels": [{"start": 1, "end": 2, "kind": "event", "text": "Reviewer event"}],
                },
            )
            self.assertEqual(deleted.info["total_frames"], 0)
            with self.assertRaisesRegex(ValueError, "缺少.*episode 2"):
                merge_dataset([final_part, reviewed], base, "incomplete", progress)
            with self.assertRaisesRegex(ValueError, "重叠"):
                merge_dataset([first, reviewed], base, "duplicate", progress)
            partial = merge_dataset([final_part, reviewed], base, "partial", progress, allow_partial=True)
            self.assertEqual(partial["missing_frames"], 4)
            self.assertFalse((base / "incomplete").exists())

            result = merge_dataset([final_part, deleted, reviewed], base, "merged", progress)
            self.assertEqual((result["episodes"], result["frames"], result["missing_frames"]), (4, 11, 0))
            merged = SourceDataset(Path(result["root"]), result["repo_id"])
            self.assertEqual([clip.episode for clip in read_lineage(merged).clips.values()], [0, 0, 1, 3])
            self.assertEqual(
                [
                    value[0]
                    for index in merged.episodes
                    for value in merged.table(index)["action"].to_pylist()
                ],
                [0, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15],
            )
            self.assertEqual(merged.table(2)[PERSISTENT].to_pylist(), source.table(1)[PERSISTENT].to_pylist())
            self.assertEqual(merged.table(2)[EVENTS].to_pylist(), source.table(1)[EVENTS].to_pylist())
            self.assertEqual(merged.table(3)[EVENTS][1].as_py()[0]["content"], "Reviewer event")
            self.assertEqual(
                merged.review_labels, [{"episode": 1, "start": 0, "end": 2, "text": "Reviewer note"}]
            )
            dataset = LeRobotDataset(
                merged.repo_id,
                root=merged.root,
                video_backend="pyav",
                delta_timestamps={"action": [0.0, 0.1]},
            )
            self.assertTrue(dataset[0]["pad.time.action"][1].item())
            self.assertEqual(int(dataset[7]["episode_index"]), 3)
            self.assertEqual(dataset[7]["action"][0, 0].item(), 12)
            self.assertEqual(source.signature, original_fingerprint)
            source.verify_unchanged()


if __name__ == "__main__":
    unittest.main()
