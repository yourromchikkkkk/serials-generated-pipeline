"""v0 pipeline: idea -> plan -> voice (STT-verified) -> image -> video -> lip-sync -> FFmpeg.

Deliberately linear and local: no LangGraph, no human checkpoints, no Mongo/MinIO, no LiteLLM
proxy. Every artifact lands in `runs/<run_id>/`, and `run.json` records the plan, every model call
(model id, wall time, billable units, outcome) and both verbatim checks. That manifest is what the
benchmark and eval steps read.

Order is chosen to fail cheap: voices (cents) are generated and verified before any video spend."""

import json
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import ffmpeg
import litellm

from pipeline.clients import fal_client
from pipeline.config import get_settings
from pipeline.graph.nodes.assembly import _clip_duration, _concat_clips, _fit_duration, _normalize_clip
from pipeline.mvp.dialogue import is_verbatim, word_diff
from pipeline.mvp.plan import Plan, api_key_for, build_plan

PIPELINE_VERSION = "v0-mvp"
MIN_DURATION_SEC = 8.0
MAX_DURATION_SEC = 30.0
MAX_TTS_ATTEMPTS = 2
LEAD_IN_SEC = 0.3  # silence before each line, so speech does not start on frame one
TAIL_SEC = 0.4  # minimum silence after each line
DURATION_TOLERANCE_SEC = 0.05
WIDTH, HEIGHT = 1080, 1920
# ElevenLabs preset voices on fal.ai, assigned per speaker in order of appearance.
VOICES = {"female": ["Rachel", "Aria", "Sarah"], "male": ["Roger", "George", "Brian"]}


class VerbatimError(RuntimeError):
    pass


def _log(message: str) -> None:
    print(f"[mvp] {message}", file=sys.stderr, flush=True)


class Recorder:
    """Thread-safe log of every paid call: what ran, how long it took, what it is billed on."""

    def __init__(self) -> None:
        self.steps: list[dict] = []
        self._lock = threading.Lock()

    @contextmanager
    def step(self, name: str, model: str, shot: int | None = None, **units):
        record = {"step": name, "shot": shot, "model": model, "units": units}
        started = time.monotonic()
        try:
            yield record
            record["ok"] = True
        except Exception as exc:
            record["ok"] = False
            record["error"] = str(exc)[:500]
            raise
        finally:
            record["wall_time_s"] = round(time.monotonic() - started, 2)
            with self._lock:
                self.steps.append(record)


def _transcribe(audio: bytes, filename: str) -> str:
    model = get_settings().mvp_stt_model
    response = litellm.transcription(model=model, file=(filename, audio), api_key=api_key_for(model))
    return response.get("text", "") if isinstance(response, dict) else response.text


def _assign_voices(plan: Plan) -> dict[str, str]:
    used = {"female": 0, "male": 0}
    voices = {}
    for character in plan.characters:
        pool = VOICES[character.voice]
        voices[character.id] = pool[used[character.voice] % len(pool)]
        used[character.voice] += 1
    return voices


def _voice(rec: Recorder, run_dir: Path, i: int, line: str, voice: str) -> dict:
    """TTS, then STT on the result, compared against the source line. The audio that passes is
    the only audio that reaches the video."""
    settings = get_settings()
    attempts = []
    for attempt in range(MAX_TTS_ATTEMPTS):
        with rec.step("tts", settings.fal_voice_model, i, characters=len(line)) as r:
            url = fal_client.generate_voice(line, voice)
            audio = fal_client.download(url)
            r["voice"] = voice
        path = run_dir / f"shot{i}_voice_{attempt}.mp3"
        path.write_bytes(audio)
        duration = _clip_duration(path)
        with rec.step("stt", settings.mvp_stt_model, i, audio_s=round(duration, 2)):
            transcript = _transcribe(audio, path.name)
        ok = is_verbatim(line, transcript)
        attempts.append({"attempt": attempt, "transcript": transcript, "verbatim_match": ok, "diff": word_diff(line, transcript)})
        _log(f"shot {i} voice attempt {attempt}: {'verbatim OK' if ok else 'MISMATCH ' + attempts[-1]['diff']}")
        if ok:
            return {"audio_url": url, "audio_path": path.name, "audio_s": duration, "voice": voice, "stt_attempts": attempts}
    raise VerbatimError(f"shot {i}: STT never matched the line after {MAX_TTS_ATTEMPTS} attempts: {attempts}")


def _image(rec: Recorder, run_dir: Path, plan: Plan, character_id: str) -> str:
    settings = get_settings()
    character = next(c for c in plan.characters if c.id == character_id)
    prompt = (
        f"{plan.setting} {character.appearance}. Vertical medium close-up, the person faces the camera, "
        f"mouth clearly visible, photorealistic, cinematic lighting."
    )
    with rec.step("image", settings.fal_character_model, images=1) as r:
        url, seed = fal_client.generate_character_image(prompt, image_size="portrait_16_9")
        r["seed"], r["character"] = seed, character_id
    (run_dir / f"character_{character_id}.png").write_bytes(fal_client.download(url))
    return url


def _padded_audio(run_dir: Path, i: int, voice: dict, target_s: float) -> str:
    """Adds silence around the verified line so the lip-synced clip lasts `target_s`. Lip-sync
    trims the video to the audio length; without this, short lines produce 1-2 s shots and the
    8 s minimum gets met by a frozen frame instead of motion we already paid for. Only silence is
    added, never words, and the final STT check re-verifies the delivered file."""
    src = run_dir / voice["audio_path"]
    dst = run_dir / f"shot{i}_voice_padded.mp3"
    delay_ms = int(LEAD_IN_SEC * 1000)
    (
        ffmpeg.input(str(src))
        .audio.filter("adelay", f"{delay_ms}:all=1")
        .filter("apad", whole_dur=target_s)
        .output(str(dst), acodec="libmp3lame")
        .overwrite_output()
        .run(quiet=True, capture_stdout=True, capture_stderr=True)
    )
    return fal_client.upload_bytes(dst.read_bytes(), "audio/mpeg")


def _shot_clip(
    rec: Recorder, run_dir: Path, i: int, motion_prompt: str, image_url: str, voice: dict, n_shots: int,
    video_model: str | None = None,
) -> Path:
    settings = get_settings()
    video_model = video_model or settings.fal_video_model
    speech_s = voice["audio_s"] + LEAD_IN_SEC + TAIL_SEC
    # Each shot fills its share of the 8 s minimum with generated motion, up to the clip length.
    video_s = fal_client.video_duration_for(max(speech_s, MIN_DURATION_SEC / n_shots + 0.2), video_model)
    target_s = min(video_s, max(speech_s, MIN_DURATION_SEC / n_shots + 0.2))
    audio_url = _padded_audio(run_dir, i, voice, target_s)
    with rec.step("video", video_model, i, video_s=video_s):
        video_url = fal_client.generate_video(image_url, motion_prompt, video_s, video_model)
    with rec.step("lipsync", settings.fal_lipsync_model, i, audio_s=round(target_s, 2)):
        synced_url = fal_client.generate_lipsync(video_url, audio_url)
    path = run_dir / f"shot{i}_synced.mp4"
    path.write_bytes(fal_client.download(synced_url))
    _log(f"shot {i} clip ready ({_clip_duration(path):.1f}s)")
    return path


def _assemble(clips: list[Path], dst: Path) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        normalized = []
        for i, clip in enumerate(clips):
            out = tmp_path / f"norm_{i}.mp4"
            _normalize_clip(clip, out, WIDTH, HEIGHT)
            normalized.append(out)
        concatenated = tmp_path / "concat.mp4"
        _concat_clips(normalized, tmp_path / "concat.txt", concatenated)
        if _clip_duration(concatenated) < MIN_DURATION_SEC:
            # Fallback only: hold the last frame with silence rather than stretching or cutting speech.
            _fit_duration(concatenated, dst, MIN_DURATION_SEC + 0.1)
        else:
            dst.write_bytes(concatenated.read_bytes())
    return _clip_duration(dst)


def _final_transcript(rec: Recorder, video: Path) -> str:
    """End-to-end check on the delivered file: lip-sync re-encodes audio, so verify what ships."""
    with tempfile.TemporaryDirectory() as tmp:
        audio_path = Path(tmp) / "final.mp3"
        ffmpeg.input(str(video)).output(str(audio_path), vn=None, acodec="libmp3lame").overwrite_output().run(
            quiet=True, capture_stdout=True, capture_stderr=True
        )
        with rec.step("stt_final", get_settings().mvp_stt_model, audio_s=round(_clip_duration(audio_path), 2)):
            return _transcribe(audio_path.read_bytes(), audio_path.name)


def verified_voices(rec: Recorder, run_dir: Path, plan: Plan, max_clip_s: float) -> list[dict]:
    """TTS + STT check per line, then the length check: fails before any video is paid for if the
    speech can't fit the 30 s cap or a line can't fit one clip of the video model."""
    voice_names = _assign_voices(plan)
    with ThreadPoolExecutor(max_workers=4) as pool:
        voices = list(pool.map(
            lambda a: _voice(rec, run_dir, a[0], a[1].line, voice_names[a[1].speaker_id]), enumerate(plan.shots)
        ))
    speech_s = sum(v["audio_s"] for v in voices)
    too_long = [i for i, v in enumerate(voices) if v["audio_s"] + LEAD_IN_SEC + TAIL_SEC > max_clip_s]
    if too_long or speech_s > MAX_DURATION_SEC:
        raise ValueError(
            f"speech is {speech_s:.1f}s total (max {MAX_DURATION_SEC}s), shots over "
            f"{max_clip_s}s: {too_long}. Shorten or split the lines; speech is never cut."
        )
    return voices


def character_images(rec: Recorder, run_dir: Path, plan: Plan) -> dict[str, str]:
    """One image per speaker, reused across all of that speaker's shots."""
    speakers = list(dict.fromkeys(s.speaker_id for s in plan.shots))
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(speakers, pool.map(lambda cid: _image(rec, run_dir, plan, cid), speakers)))


def render(
    rec: Recorder, run_dir: Path, plan: Plan, voices: list[dict], images: dict[str, str],
    video_model: str | None = None, limit: threading.Semaphore | None = None,
) -> dict:
    """Video + lip-sync per shot, assembly, and the final STT check on the delivered file.
    `voices[i]["audio_path"]` may be absolute (shared takes). `limit` caps concurrent shot chains."""

    def clip(a):
        i, shot = a
        with limit or nullcontext():
            return _shot_clip(
                rec, run_dir, i, shot.motion_prompt, images[shot.speaker_id], voices[i], len(plan.shots), video_model
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        clips = list(pool.map(clip, enumerate(plan.shots)))
    final = run_dir / "final.mp4"
    duration = _assemble(clips, final)
    expected = " ".join(shot.line for shot in plan.shots)
    transcript = _final_transcript(rec, final)
    output = {
        "video": final.name,
        "duration_s": round(duration, 2),
        "duration_in_range": MIN_DURATION_SEC - DURATION_TOLERANCE_SEC <= duration <= MAX_DURATION_SEC + DURATION_TOLERANCE_SEC,
        "expected_speech": expected,
        "final_transcript": transcript,
        "final_verbatim_match": is_verbatim(expected, transcript),
        "final_diff": word_diff(expected, transcript),
    }
    verdict = "OK" if output["final_verbatim_match"] else "MISMATCH " + output["final_diff"]
    _log(f"{run_dir / final.name} {duration:.1f}s, final verbatim {verdict}")
    return output


def run_mvp(idea: str, out_root: Path = Path("runs"), plan_only: bool = False) -> Path:
    """Runs the whole v0 pipeline. Returns the run directory; the video is `final.mp4` in it."""
    settings = get_settings()
    run_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True)
    rec = Recorder()
    manifest: dict = {
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "input": idea,
        "models": {
            "llm": settings.mvp_llm_model,
            "stt": settings.mvp_stt_model,
            "image": settings.fal_character_model,
            "video": settings.fal_video_model,
            "voice": settings.fal_voice_model,
            "lipsync": settings.fal_lipsync_model,
        },
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    started = time.monotonic()
    _log(f"run {run_id} -> {run_dir}")
    try:
        with rec.step("plan", settings.mvp_llm_model):
            plan, mode = build_plan(idea)
        manifest["plan"] = {"mode": mode, **plan.model_dump()}
        _log(f"plan ({mode}): {len(plan.shots)} shot(s), speakers {[s.speaker_id for s in plan.shots]}")
        if plan_only:
            manifest["status"] = "planned"
            return run_dir

        manifest["voices"] = verified_voices(rec, run_dir, plan, fal_client.max_video_duration())
        images = character_images(rec, run_dir, plan)
        output = render(rec, run_dir, plan, manifest["voices"], images)
        manifest["output"] = output
        manifest["status"] = "done" if output["final_verbatim_match"] and output["duration_in_range"] else "done_with_warnings"
        return run_dir
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"[:2000]
        raise
    finally:
        manifest["steps"] = rec.steps
        manifest["wall_time_s"] = round(time.monotonic() - started, 2)
        (run_dir / "run.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
