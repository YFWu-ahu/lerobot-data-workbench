"""Desktop storage and portable review contract tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from threading import Event

import numpy as np

from .edits import EpisodeEdits, Span, parse_edits
from .lineage import read_lineage
from .partition import split_dataset
from .quality import Limits, gaps, runs, scan
from .returns import inspect_receipt, preflight, restore_returns, write_return
from .review import ReviewStore, validate_library
from .source import SourceDataset
from .test_postprocess import _fixture


def ignore(*args) -> None:
    pass


class ReviewTest(unittest.TestCase):
    def test_database_durable_undo_and_branches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "draft.db"
            db = ReviewStore(path, "id", {0: 5, 1: 10}, {})
            db.write(0, {"task": "Open box"}, "done")
            db.write(1, {"cuts": [{"start": 3, "end": 7}]}, "flag")
            db.write(0, {"task": "Close box"})
            self.assertEqual((db.labels, db.done, db.removed), (1, 0, 4))
            db.move(0, False)
            self.assertEqual(db.current(0).task, "Open box")
            db.close()
            db = ReviewStore(path, "id", {0: 5, 1: 10}, {})
            self.assertEqual(db.done, 1)
            db.move(0, True)
            self.assertEqual(db.current(0).task, "Close box")
            db.move(0, False)
            db.move(0, False)
            db.write(0, {"task": "Lift"})
            self.assertFalse(db.can_move(0, True))
            self.assertEqual(db.current(1).cuts, (Span(3, 7),))
            self.assertEqual(db.states[1], "flag")
            db.close()
            with self.assertRaises(ValueError):
                ReviewStore(path, "wrong", {0: 5, 1: 10}, {})

    def test_ranges_and_library(self) -> None:
        self.assertEqual(runs(np.array([True, True, False, True])), [[0, 2], [3, 4]])
        self.assertEqual(runs(np.array([True, True, False, True]), 2), [[0, 2]])
        self.assertEqual(
            gaps(8, [{"start": 0, "end": 3, "kind": "subtask"}], EpisodeEdits((Span(4, 6),))),
            [[3, 4], [6, 8]],
        )
        with self.assertRaises(ValueError):
            validate_library([["抓取", "Grasp"], ["抓取", "Grip"]])
        with self.assertRaises(ValueError):
            parse_edits({"task": "x" * 501}, 5)

    def test_partial_full_and_tampered_receipts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            _fixture(work / "original", episode_count=4)
            camera = "observation.images.handeye"
            (work / "original/masking_report.json").write_text(
                json.dumps(
                    {"camera": camera, "selected_local_frame_indices_by_episode": {"0": [0, 2, 3], "3": [2]}}
                )
            )
            original = SourceDataset(work / "original", "robot/box")
            baseline = {
                "source": original.signature,
                "revision": 5,
                "episodes": {
                    "0": {
                        "cuts": [{"start": 1, "end": 2}],
                        "labels": [{"start": 0, "end": 4, "text": "First", "kind": "subtask"}],
                    }
                },
            }
            assignments = split_dataset(original, baseline, [(0, 1), (2, 3)], work, "parts", ignore)
            paths = []
            for n, part in enumerate(assignments["parts"]):
                data = SourceDataset(work / "parts" / part["folder"], "moved")
                snapshot = {
                    "source": data.signature,
                    "revision": 2,
                    "states": {str(i): "done" for i in data.episodes},
                    "episodes": {
                        "1": {
                            "task": "Second",
                            "labels": [{"start": 0, "end": 1, "kind": "subtask", "text": "Align"}],
                        }
                    }
                    if n == 0
                    else {"0": {"cuts": [{"start": 0, "end": 4}]}},
                }
                path = work / f"return-{n}.lrreview.json"
                write_return(data, snapshot, path)
                paths.append(path)
                with self.assertRaises(FileExistsError):
                    write_return(data, snapshot, path)
            first = inspect_receipt(paths[0])
            with self.assertRaisesRegex(ValueError, "重复|重叠"):
                preflight([first, first], False)
            with self.assertRaisesRegex(ValueError, "尚缺"):
                preflight([first], False)
            self.assertEqual(preflight([first], True)[1], 8)
            with self.assertRaisesRegex(ValueError, "草稿"):
                restore_returns(original, {**baseline, "episodes": {}}, paths, work, "wrong", ignore)
            with self.assertRaisesRegex(ValueError, "源数据集之外"):
                restore_returns(original, baseline, paths, original.root, "wrong", ignore)
            result = restore_returns(original, baseline, paths[::-1], work, "merged", ignore)
            merged = SourceDataset(Path(result["root"]), "result")
            self.assertEqual([x.episode for x in read_lineage(merged).clips.values()], [0, 0, 1, 3])
            self.assertEqual(merged.masks[camera], {0: (0,), 1: (0, 1), 2: (), 3: (2,)})
            self.assertEqual(merged.states, {"0": "done", "1": "done", "2": "done", "3": "done"})
            self.assertEqual(merged.existing_labels(1)[0]["text"], "Align")
            self.assertEqual(merged.existing_labels(1)[1]["text"], "First")
            self.assertEqual(merged.existing_labels(2), original.existing_labels(1))
            self.assertEqual(merged.episodes[1].metadata["tasks"], ["Second"])
            raw = json.loads(paths[0].read_text(encoding="utf-8"))
            raw["states"]["0"] = "flag"
            paths[0].write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError, "校验"):
                inspect_receipt(paths[0])
            original.verify_unchanged()

    def test_quality_checks_do_not_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data"
            _fixture(path)
            source = SourceDataset(path, "fixture")
            result = scan(source, [0, 1], Limits(jump=0.5), Event(), ignore)
            self.assertEqual(result[0]["动作突变"], [[1, 4]])
            self.assertNotIn("动作与状态偏差", result[0])
            self.assertEqual(result[1]["_labels"], [[0, 4]])
            stop = Event()
            stop.set()
            with self.assertRaises(InterruptedError):
                scan(source, [0], Limits(), stop, ignore)
            source.verify_unchanged()
