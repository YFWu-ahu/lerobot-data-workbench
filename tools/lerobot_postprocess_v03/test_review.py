"""Desktop storage and portable review contract tests."""

from __future__ import annotations

import json
import secrets
import tempfile
import unittest
from pathlib import Path
from threading import Event

import numpy as np

from .edits import (
    EpisodeEdits,
    Label,
    Span,
    inherited_label,
    parse_edits,
    rebase_language,
    revise_label,
    subtask_runs,
)
from .export import export_dataset
from .lineage import read_lineage
from .manager import ManagerPassword
from .partition import merge_dataset, split_dataset
from .quality import Limits, gap_count, gaps, index_subtasks, missing_subtasks, runs, scan
from .returns import inspect_receipt, preflight, restore_returns, write_return
from .review import ReviewStore, draft_folder, draft_path, local_snapshot, validate_library
from .source import SourceDataset
from .test_postprocess import _fixture


def ignore(*args) -> None:
    pass


class ReviewTest(unittest.TestCase):
    def test_authorization_change_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old, new = secrets.token_hex(10), secrets.token_hex(10)
            password = ManagerPassword(Path(tmp))
            self.assertFalse(password.configured())
            with self.assertRaises(ValueError):
                password.authorize("", setup=True, new_password="x")
            password.authorize("", setup=True, new_password=old)
            self.assertTrue(password.configured())
            with self.assertRaises(ValueError):
                password.authorize("", setup=True, new_password=new)
            with self.assertRaises(ValueError):
                password.authorize(new)
            password.authorize(old, new_password=new)
            with self.assertRaises(ValueError):
                password.authorize(old)
            ManagerPassword(Path(tmp)).authorize(new)
            for secret in (old, new):
                self.assertNotIn(secret.encode(), password.path.read_bytes())

    def test_correct_inherited_history_and_migration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = draft_folder(base, base, "id")
            folder.mkdir(parents=True)
            original = Label(Span(2, 8), "subtask", "old")
            rows = [original.json()]
            db = ReviewStore(folder / "review.sqlite", "id", {0: 10}, {})
            db.write(0, {"task": "preserved"})
            db.close()
            path = draft_path(folder, migrate=True)
            db = ReviewStore(path, "id", {0: 10}, {})
            replacement = Label(Span(3, 6), "subtask", "corrected")
            payload = revise_label(rows, db.current(0), original, replacement, 10)
            with self.assertRaises(ValueError):
                db.write(0, payload)
            db.write(0, payload, manager=True)
            db.close()
            db = ReviewStore(path, "id", {0: 10}, {})
            self.assertEqual(db.current(0).task, "preserved")
            self.assertEqual(gaps(10, rows, db.current(0)), [[0, 3], [6, 10]])
            self.assertTrue(db.protected_move(0, False))
            with self.assertRaises(ValueError):
                db.move(0, False)
            db.move(0, False, manager=True)
            self.assertEqual(gaps(10, rows, db.current(0)), [[0, 2], [8, 10]])
            with self.assertRaises(ValueError):
                db.move(0, True)
            db.move(0, True, manager=True)
            db.write(0, revise_label(rows, db.current(0), original, None, 10), manager=True)
            self.assertEqual(gaps(10, rows, db.current(0)), [[0, 10]])
            self.assertEqual(local_snapshot(base, base, "id", {})["revision"], db.revision)
            db.close()
            old = ReviewStore(folder / "review.sqlite", "id", {0: 10}, {})
            self.assertEqual(old.revision, 1)
            old.close()

    def test_corrections_and_remerge_both_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fixture(root / "src")
            original = SourceDataset(root / "src", "fixture")
            original.review_labels = [{"episode": 1, "start": 0, "end": 4, "text": "note"}]
            rows = original.existing_labels(1)
            changes = {
                "subtask": Label(Span(1, 3), "subtask", "new"),
                "event": Label(Span(0, 1), "event", "updated event"),
                "note": None,
            }
            edits = EpisodeEdits()
            for row in rows:
                old = inherited_label(row)
                edits = parse_edits(revise_label(rows, edits, old, changes[old.kind], 4), 4)
            draft = {"source": original.signature, "revision": 1, "episodes": {"1": edits.json()}}
            result = split_dataset(original, draft, [(0,), (1,)], root, "parts", ignore)
            a, b = [SourceDataset(Path(result["root"]) / x["folder"], x["folder"]) for x in result["parts"]]
            self.assertEqual(b.subtasks(0), [changes["subtask"].json()])
            self.assertFalse(b.review_labels)
            self.assertEqual(b.existing_labels(0)[0]["text"], "updated event")
            snapshots = [
                {"source": x.signature, "revision": 0, "episodes": {}, "states": x.states} for x in (a, b)
            ]
            paths = [root / "a.lrreview.json", root / "b.lrreview.json"]
            for part, snap, path in zip((a, b), snapshots, paths, strict=True):
                write_return(part, snap, path)
            full = merge_dataset([b, a], root, "full", ignore)
            lite = restore_returns(original, draft, paths[::-1], root, "light", ignore)
            for item in (full, lite):
                merged = SourceDataset(Path(item["root"]), "check")
                self.assertEqual(merged.existing_labels(1), b.existing_labels(0))
                self.assertEqual(merged.tasks, original.tasks)
                self.assertTrue(merged.table(1)["action"].equals(original.table(1)["action"]))
            removed = revise_label(
                rows, edits, inherited_label(next(r for r in rows if r["kind"] == "subtask")), None, 4
            )
            draft["episodes"]["1"] = removed
            data = export_dataset(original, draft, root, "removed", ignore)
            self.assertFalse(SourceDataset(Path(data["root"]), "read").subtasks(1))
            with self.assertRaisesRegex(ValueError, "分卷"):
                export_dataset(
                    b, {"source": b.signature, "revision": 1, "episodes": {"0": removed}}, root, "bad", ignore
                )
            with self.assertRaises(ValueError):
                write_return(b, {**snapshots[1], "episodes": {"0": removed}}, root / "bad.json")
            local = {
                a.signature: {
                    **snapshots[0],
                    "episodes": {"0": {"labels": [Label(Span(0, 4), "subtask", "added").json()]}},
                }
            }
            with_draft = merge_dataset([b, a], root, "local", ignore, local_drafts=local)
            self.assertEqual(SourceDataset(Path(with_draft["root"]), "read").subtasks(0)[0]["text"], "added")
            self.assertFalse(SourceDataset(Path(full["root"]), "read").subtasks(0))

    def test_reject_ambiguous_or_overlapping_correction(self) -> None:
        a, b = Label(Span(0, 2), "subtask", "A"), Label(Span(2, 4), "subtask", "B")
        for items in ([a.json(), b.json()], [a.json(), a.json()], [b.json()]):
            with self.assertRaises(ValueError):
                revise_label(items, EpisodeEdits(), a, Label(Span(0, 3), "subtask", "moved"), 4)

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

    def test_partial_labels_survive_repeated_edits_and_trimming(self) -> None:
        times = [i / 30 for i in range(9)]
        plan = {"timestamp": 0, "style": "plan", "content": "untouched"}
        original = {"timestamp": times[7], "style": "subtask", "content": "existing"}
        rows, events = rebase_language(
            [[plan, original]] * 9,
            [[]] * 9,
            times,
            Span(0, 9),
            30,
            (
                Label(Span(1, 2), "subtask", "A"),
                Label(Span(2, 3), "subtask", "A"),
                Label(Span(4, 6), "subtask", "B"),
                Label(Span(7, 8), "subtask", "override"),
            ),
        )
        self.assertEqual(rows[3], [plan])
        self.assertEqual(
            [(s, r["content"]) for s, r in subtask_runs(rows, times)],
            [
                (Span(1, 2), "A"),
                (Span(2, 3), "A"),
                (Span(4, 6), "B"),
                (Span(7, 8), "override"),
                (Span(8, 9), "existing"),
            ],
        )
        clipped, _ = rebase_language(rows, events, times, Span(2, 8), 30, ())
        self.assertEqual(
            [(s, r["content"]) for s, r in subtask_runs(clipped, times[:6])],
            [(Span(0, 1), "A"), (Span(2, 4), "B"), (Span(5, 6), "override")],
        )
        self.assertTrue(all(r[0] == plan for r in clipped))
        self.assertEqual(list(subtask_runs([[dict(original, content="  ")]] * 9, times)), [])

    def test_check_subtasks_ignores_cuts_notes_events_and_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data"
            _fixture(path, episode_count=4)
            source = SourceDataset(path, "fixture")
            index = index_subtasks(source, Event(), ignore)
            snapshot = {
                "source": source.signature,
                "episodes": {
                    "0": {
                        "task": "fixture",
                        "labels": [
                            {"start": 1, "end": 2, "kind": "subtask", "text": "fixture"},
                            {"start": 0, "end": 4, "kind": "note", "text": "note"},
                            {"start": 3, "end": 4, "kind": "event", "text": "event"},
                        ],
                        "cuts": [{"start": 2, "end": 3}],
                    },
                    "2": {"cuts": [{"start": 0, "end": 4}]},
                },
            }
            report = missing_subtasks(source, index, snapshot)
            self.assertEqual(report, {0: [[0, 1], [3, 4]], 3: [[0, 4]]})
            self.assertEqual(gap_count(report), 6)
            stop = Event()
            stop.set()
            with self.assertRaises(InterruptedError):
                index_subtasks(source, stop, ignore)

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
