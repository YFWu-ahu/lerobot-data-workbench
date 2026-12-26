"""Frame-accurate RGB previews and export of contiguous camera ranges."""

from __future__ import annotations

import io
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator
from fractions import Fraction
from pathlib import Path
from threading import Lock

import av
from PIL import Image, ImageOps

from .edits import Span
from .source import Episode

TILE_SIZE = (640, 480)


def read_frames(path: Path, fps: int, spans: list[Span]) -> Iterator[av.VideoFrame]:
    """Yield exactly the requested presentation frames, checking the timestamp grid."""
    targets = (index for span in spans for index in range(span.start, span.end))
    target = next(targets, None)
    if target is None:
        return
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        base = stream.time_base
        if base is None:
            raise ValueError(f"{path.name} 没有视频时间基。")
        if target:
            container.seek(max(0, int(Fraction(target, fps) / base) - 1), stream=stream, backward=True)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            scaled = frame.pts * (frame.time_base or base) * fps
            index = round(scaled)
            if index < target:
                continue
            if index != target or abs(scaled - index) > Fraction(1, 4):
                raise ValueError(f"{path.name} 缺少对齐的第 {target} 帧（解码得到第 {index} 帧）。")
            yield frame
            target = next(targets, None)
            if target is None:
                return
    raise ValueError(f"{path.name} 在要求的第 {target} 帧之前结束。")


def _mosaic(frames: tuple[av.VideoFrame, ...]) -> Image.Image:
    width, height = TILE_SIZE
    image = Image.new("RGB", (width * len(frames), height), (14, 22, 32))
    for index, frame in enumerate(frames):
        tile = ImageOps.contain(frame.to_image(), TILE_SIZE)
        image.paste(tile, (index * width + (width - tile.width) // 2, (height - tile.height) // 2))
    return image


def _episode_mosaics(episode: Episode, fps: int, span: Span) -> Iterator[Image.Image]:
    decoders = [
        read_frames(video.path, fps, [Span(video.start + span.start, video.start + span.end)])
        for video in episode.videos.values()
    ]
    try:
        for frames in zip(*decoders, strict=True):
            yield _mosaic(frames)
    finally:
        for decoder in decoders:
            decoder.close()


def jpeg_frame(episode: Episode, fps: int, index: int) -> bytes:
    if not 0 <= index < episode.length:
        raise ValueError("帧号超出了本条 episode。")
    images = _episode_mosaics(episode, fps, Span(index, index + 1))
    try:
        result = io.BytesIO()
        next(images).save(result, "JPEG", quality=89)
        return result.getvalue()
    finally:
        images.close()


class PreviewCache:
    """Encode one synchronized, browser-compatible image track per preview."""

    def __init__(self, directory: Path, fps: int) -> None:
        self.directory = directory
        self.fps = fps
        self._lock = Lock()
        self._jobs: dict[int, Lock] = {}
        directory.mkdir(parents=True, exist_ok=True)

    def clip(self, episode: Episode) -> Path:
        output = self.directory / f"episode-{episode.index:06}.mp4"
        with self._lock:
            lock = self._jobs.setdefault(episode.index, Lock())
        with lock:
            if output.is_file():
                return output
            fd, name = tempfile.mkstemp(suffix=".mp4", dir=self.directory)
            os.close(fd)
            temporary = Path(name)
            try:
                with av.open(str(temporary), "w", options={"movflags": "+faststart"}) as container:
                    stream = container.add_stream(
                        "libx264", rate=self.fps, options={"preset": "ultrafast", "crf": "24", "threads": "3"}
                    )
                    stream.width = TILE_SIZE[0] * len(episode.videos)
                    stream.height = TILE_SIZE[1]
                    stream.pix_fmt = "yuv420p"
                    stream.time_base = Fraction(1, self.fps)
                    for index, image in enumerate(
                        _episode_mosaics(episode, self.fps, Span(0, episode.length))
                    ):
                        frame = av.VideoFrame.from_image(image)
                        frame.pts, frame.time_base = index, Fraction(1, self.fps)
                        for packet in stream.encode(frame):
                            container.mux(packet)
                    for packet in stream.encode():
                        container.mux(packet)
                check_video(temporary, episode.length, self.fps)
                os.replace(temporary, output)
            finally:
                temporary.unlink(missing_ok=True)
            return output


def check_video(path: Path, frames: int, fps: int) -> None:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.average_rate != fps or stream.frames != frames:
            raise ValueError(
                f"{path.name} 导出后应为 {frames} 帧、{fps} FPS，"
                f"实际为 {stream.frames} 帧、{stream.average_rate} FPS。"
            )


def export_video(
    source: Path,
    target: Path,
    spans: list[Span],
    fps: int,
    info: dict,
    on_progress: Callable[[float], None],
) -> None:
    """Copy a complete shard, remux clean cuts, or encode just the retained frames."""
    combined: list[Span] = []
    for span in sorted(spans):
        if combined and combined[-1].end > span.start:
            raise ValueError(f"{source.name} 的 episode 视频范围存在重叠。")
        if combined and combined[-1].end == span.start:
            combined[-1] = Span(combined[-1].start, span.end)
        else:
            combined.append(span)
    with av.open(str(source)) as container:
        source_stream = container.streams.video[0]
        source_length = source_stream.frames
        width, height = source_stream.width, source_stream.height
        if container.streams.audio:
            raise ValueError(f"{source.name} 含音轨，当前导出只处理无音轨的机器人相机。")
    count = sum(span.length for span in combined)
    target.parent.mkdir(parents=True, exist_ok=True)
    if combined == [Span(0, source_length)]:
        shutil.copy2(source, target)
    else:
        from lerobot.configs import encoder_config_from_video_info
        from lerobot.datasets.dataset_tools import _try_keep_episodes_from_video_by_stream_copy

        ranges = [(span.start, span.end) for span in combined]
        try:
            remuxed = _try_keep_episodes_from_video_by_stream_copy(source, target, ranges, fps)
            if remuxed:
                check_video(target, count, fps)
        except (av.error.FFmpegError, ValueError):
            remuxed = False
        if not remuxed:
            target.unlink(missing_ok=True)
            encoder = encoder_config_from_video_info(info)
            options = encoder.get_codec_options(encoder_threads=4, as_strings=True)
            with av.open(str(target), "w", options={"movflags": "+faststart"}) as container:
                stream = container.add_stream(encoder.vcodec, rate=fps, options=options)
                stream.width, stream.height = width, height
                stream.pix_fmt, stream.time_base = encoder.pix_fmt, Fraction(1, fps)
                for index, frame in enumerate(read_frames(source, fps, combined)):
                    frame = frame.reformat(format=encoder.pix_fmt)
                    frame.pts, frame.time_base = index, Fraction(1, fps)
                    for packet in stream.encode(frame):
                        container.mux(packet)
                    if index % 240 == 0:
                        on_progress(index / count)
                for packet in stream.encode():
                    container.mux(packet)
    check_video(target, count, fps)
    on_progress(1)
