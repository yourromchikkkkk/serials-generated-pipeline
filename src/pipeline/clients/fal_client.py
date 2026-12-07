"""fal.ai client factory + thin generation wrappers (character/video/voice/lip-sync generation).

The exact argument/response shape of each fal.ai app varies per model — the wrappers below
assume the conventional shapes documented for FAL_CHARACTER_MODEL (flux-style text-to-image:
`images: [{url, seed}]`), FAL_VIDEO_MODEL (image-to-video: `video: {url}`), FAL_VOICE_MODEL
(TTS: `audio: {url}`), and FAL_LIPSYNC_MODEL (video+audio merge: `video: {url}`). Verify against
the fal.ai catalog entry for whichever model id is configured in .env if it's swapped for a
different provider."""

import base64
import math
from functools import lru_cache
from typing import Any
from urllib.request import urlopen

import fal_client
from fal_client.client import FalClientHTTPError

from pipeline.config import get_settings

# Kling 1.x image-to-video on fal.ai only accepts "5" or "10" (as strings) and calls the input
# `image_url`. Kling 4.0 (`kling/v4/image-to-video`) takes `start_image_url` and any integer
# duration from 3 to 30 s. Both shapes are supported so either can be benchmarked; v1.6 is the
# default (see bench/REPORT.md).
_LEGACY_KLING_DURATIONS_SEC = (5, 10)
_KLING_V4_DURATION_RANGE_SEC = (3, 30)


def _is_legacy_kling(model: str) -> bool:
    return "kling-video/v1" in model


def video_duration_for(seconds: float, model: str | None = None) -> int:
    """The clip length `model` (default: the configured video model) will actually produce for a
    request of `seconds`: the shortest allowed length that covers it, capped at the maximum."""
    if _is_legacy_kling(model or get_settings().fal_video_model):
        return next((d for d in _LEGACY_KLING_DURATIONS_SEC if d >= seconds), _LEGACY_KLING_DURATIONS_SEC[-1])
    low, high = _KLING_V4_DURATION_RANGE_SEC
    return max(low, min(high, math.ceil(seconds)))


def max_video_duration(model: str | None = None) -> int:
    if _is_legacy_kling(model or get_settings().fal_video_model):
        return _LEGACY_KLING_DURATIONS_SEC[-1]
    return _KLING_V4_DURATION_RANGE_SEC[1]

_TRUNCATE_AFTER = 200


@lru_cache
def get_fal_client() -> fal_client.SyncClient:
    return fal_client.SyncClient(key=get_settings().fal_key)


def _truncate_long_strings(value: Any) -> Any:
    """fal.ai's 422 responses echo the full request body back in `detail` — including any
    inline `data:` URI we sent, which can be megabytes of base64. Recursively truncates long
    strings so the actual validation error (type/loc/msg) stays legible instead of being buried
    under a wall of base64."""
    if isinstance(value, str):
        if len(value) > _TRUNCATE_AFTER:
            return f"{value[:_TRUNCATE_AFTER]}...<{len(value) - _TRUNCATE_AFTER} more chars truncated>"
        return value
    if isinstance(value, dict):
        return {k: _truncate_long_strings(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_truncate_long_strings(v) for v in value]
    return value


def _subscribe(model: str, arguments: dict) -> dict:
    try:
        return get_fal_client().subscribe(model, arguments=arguments)
    except FalClientHTTPError as exc:
        raise RuntimeError(
            f"fal.ai request to {model!r} failed ({exc.status_code}): {_truncate_long_strings(exc.message)}"
        ) from exc


def download(url: str) -> bytes:
    with urlopen(url) as response:
        return response.read()


def to_data_uri(data: bytes, mime_type: str) -> str:
    return f"data:{mime_type};base64,{base64.b64encode(data).decode()}"


def upload_bytes(data: bytes, content_type: str) -> str:
    """Uploads to fal's storage and returns a real HTTPS url. Required for video/audio inputs —
    fal.ai enforces a request-size limit on inline `data:` URIs that a full video clip blows past
    (the request gets rejected with a 422 that echoes the oversized body back). Small images
    (a character reference, a vision-gate frame) stay under that limit and are fine as data URIs."""
    return get_fal_client().upload(data, content_type)


def generate_character_image(prompt: str, seed: int | None = None, image_size: str | None = None) -> tuple[str, int]:
    """Returns (media_url, seed_used). `image_size` is a flux preset, e.g. "portrait_16_9"."""
    arguments: dict = {"prompt": prompt}
    if image_size is not None:
        arguments["image_size"] = image_size
    if seed is not None:
        arguments["seed"] = seed
    result = _subscribe(get_settings().fal_character_model, arguments)
    image = result["images"][0]
    return image["url"], image.get("seed", seed or 0)


def generate_video(image_data_uri: str, prompt: str, duration_sec: float, model: str | None = None) -> str:
    """Returns the generated clip's media url. `image_data_uri` must be a `data:` URI, not a
    plain URL — fal.ai's servers can't reach a locally-hosted MinIO URL, and require HTTPS or a
    Data URI regardless."""
    model = model or get_settings().fal_video_model
    duration = video_duration_for(duration_sec, model)
    if _is_legacy_kling(model):
        arguments = {"image_url": image_data_uri, "prompt": prompt, "duration": str(duration)}
    else:
        arguments = {"start_image_url": image_data_uri, "prompt": prompt, "duration": duration}
    result = _subscribe(model, arguments)
    return result["video"]["url"]


def generate_voice(text: str, voice_id: str | None = None) -> str:
    """Returns the generated audio's media url."""
    arguments: dict = {"text": text}
    if voice_id:
        arguments["voice"] = voice_id
    result = _subscribe(get_settings().fal_voice_model, arguments)
    return result["audio"]["url"]


def generate_lipsync(video_url: str, audio_url: str) -> str:
    """Merges video and audio into a lip-synced clip; returns the result's media url. Both
    inputs must be URLs fal.ai's servers can reach — a local MinIO url won't work (see
    `generate_video`'s note), and inline `data:` URIs won't work either at this size (see
    `upload_bytes`). Upload the raw bytes to fal's storage first and pass the resulting url."""
    result = _subscribe(get_settings().fal_lipsync_model, {"video_url": video_url, "audio_url": audio_url})
    return result["video"]["url"]
