"""Decode a single RGB frame from an mp4 at a timestamp (torchcodec, then PyAV, then decord)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def decode_frame(video_path: Path, timestamp: float) -> np.ndarray:
    """Decode a single RGB frame (H, W, 3 uint8) at ``timestamp`` seconds.

    Tries torchcodec , then PyAV, then decord.
    PyAV ships its own FFmpeg in the wheel, so it works even when the system
    FFmpeg shared libraries are missing. Decoders open lazily so this stays cheap
    inside dataloader workers.
    """
    last_error: Exception | None = None

    if _torchcodec_available():
        try:
            from torchcodec.decoders import VideoDecoder

            dec = VideoDecoder(str(video_path), seek_mode="exact", num_ffmpeg_threads=1)
            max_ts = dec.metadata.end_stream_seconds_from_content - 1e-6
            min_ts = dec.metadata.begin_stream_seconds_from_content + 1e-6
            ts = max(min_ts, min(max_ts, timestamp))
            frame = dec.get_frames_played_at([ts])
            return frame.data.numpy().transpose(0, 2, 3, 1)[0]  # (H, W, C) uint8
        except Exception as e:  # noqa: BLE001
            last_error = e

    try:
        return _decode_frame_pyav(video_path, timestamp)
    except Exception as e:  # noqa: BLE001
        last_error = e

    try:
        import decord

        vr = decord.VideoReader(str(video_path), num_threads=1)
        fps = vr.get_avg_fps() or 25.0
        idx = max(0, min(len(vr) - 1, int(round(timestamp * fps))))
        return vr[idx].asnumpy()  # (H, W, C) uint8
    except Exception as e:  # noqa: BLE001
        last_error = e

    raise RuntimeError(f"Failed to decode frame from {video_path} at t={timestamp}: {last_error}")


_TORCHCODEC_OK: bool | None = None


def _torchcodec_available() -> bool:
    """Whether torchcodec can actually load its shared libraries (cached)."""
    global _TORCHCODEC_OK
    if _TORCHCODEC_OK is None:
        try:
            import torchcodec.decoders  # noqa: F401

            _TORCHCODEC_OK = True
        except Exception:  # noqa: BLE001
            _TORCHCODEC_OK = False
    return _TORCHCODEC_OK


def _decode_frame_pyav(video_path: Path, timestamp: float) -> np.ndarray:
    """Decode a single RGB frame at ``timestamp`` seconds using PyAV."""
    import av

    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration is not None
            else (float(container.duration / 1_000_000) if container.duration else None)
        )
        ts = max(0.0, timestamp if duration is None else min(timestamp, duration - 1e-3))

        if stream.time_base is not None:
            offset = int(ts / stream.time_base)
            container.seek(offset, stream=stream, backward=True, any_frame=False)

        best = None
        for frame in container.decode(stream):
            best = frame
            if frame.time is not None and frame.time >= ts - 1e-3:
                break
        if best is None:
            raise RuntimeError("PyAV decoded no frames")
        return best.to_ndarray(format="rgb24")  # (H, W, C) uint8
