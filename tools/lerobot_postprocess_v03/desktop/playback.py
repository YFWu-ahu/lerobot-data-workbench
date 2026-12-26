"""Decode matching source frames off the GUI thread."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Condition
from time import monotonic

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from ..edits import Span
from ..media import read_frames
from ..source import Episode


@dataclass(frozen=True)
class Request:
    generation: int
    episode: Episode
    fps: int
    start: int
    speed: float | None
    stop: int


class FrameReader(QThread):
    decoded = Signal(int, int, object)
    failed = Signal(int, str)

    def __init__(self) -> None:
        super().__init__()
        self._condition = Condition()
        self._generation = 0
        self._request: Request | None = None
        self._closing = False
        self._cache: OrderedDict[int, list[QImage]] = OrderedDict()
        self._episode = None
        self._size = 0

    def request(
        self, episode: Episode, fps: int, start: int, speed: float | None = None, stop: int | None = None
    ) -> int:
        with self._condition:
            self._generation += 1
            self._request = Request(self._generation, episode, fps, start, speed, stop or episode.length)
            self._condition.notify()
            return self._generation

    def cancel(self) -> int:
        with self._condition:
            self._generation += 1
            self._request = None
            self._condition.notify()
            return self._generation

    def close(self) -> None:
        with self._condition:
            self._closing = True
            self._condition.notify()
        self.wait()

    def run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closing or self._request is not None)
                if self._closing:
                    return
                request, self._request = self._request, None
            if request is None:
                continue
            try:
                self._decode(request)
            except Exception as error:
                self.failed.emit(request.generation, str(error))

    def _decode(self, request: Request) -> None:
        if self._episode is not request.episode:
            self._episode = request.episode
            self._cache.clear()
            self._size = 0
        if not request.speed and request.start in self._cache:
            self.decoded.emit(request.generation, request.start, self._cache[request.start])
            return
        last = request.stop if request.speed else min(request.stop, request.start + 4)
        readers = [
            read_frames(video.path, request.fps, [Span(video.start + request.start, video.start + last)])
            for video in request.episode.videos.values()
        ]
        period = 1 / (request.fps * request.speed) if request.speed else 0
        deadline = monotonic()
        try:
            for index, frames in enumerate(zip(*readers, strict=True), start=request.start):
                if self._closing or self._generation != request.generation:
                    return
                images = []
                for frame in frames:
                    rgb = frame.to_ndarray(format="rgb24")
                    images.append(
                        QImage(
                            rgb.data, frame.width, frame.height, rgb.strides[0], QImage.Format.Format_RGB888
                        ).copy()
                    )
                with self._condition:
                    cancelled = self._condition.wait_for(
                        lambda: self._closing or self._generation != request.generation,
                        timeout=max(0.0, deadline - monotonic()),
                    )
                    if cancelled:
                        return
                if index not in self._cache:
                    self._cache[index] = images
                    self._size += sum(i.sizeInBytes() for i in images)
                    while self._size > 48 * 1024**2 and len(self._cache) > 1:
                        self._size -= sum(i.sizeInBytes() for i in self._cache.popitem(last=False)[1])
                if request.speed or index == request.start:
                    self.decoded.emit(request.generation, index, images)
                deadline = max(deadline + period, monotonic())
        finally:
            for reader in readers:
                reader.close()
