"""Offline end-to-end tests: `run_mvp` and `run_bench` with every provider mocked.

No network, no paid calls. Real FFmpeg runs on tiny generated media, so padding, assembly and the
manifest/report wiring are exercised for real; only the model calls are faked."""

import csv
import json
import shutil
import subprocess

import pytest

from pipeline.clients import fal_client
from pipeline.mvp import bench, run
from pipeline.mvp.plan import Character, Plan, Shot

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")

PLAN = Plan(
    setting="A cramped office elevator.",
    characters=[
        Character(id="maya", appearance="mid-30s, sharp suit", voice="female"),
        Character(id="den", appearance="20s, hoodie", voice="male"),
    ],
    shots=[
        Shot(speaker_id="maya", line="You're late again.", motion_prompt="Maya talks."),
        Shot(speaker_id="den", line="Late is just early for tomorrow.", motion_prompt="Den talks."),
    ],
)


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture
def fake_providers(tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1.5", str(media / "voice.mp3"))
    _ffmpeg(
        "-f", "lavfi", "-i", "color=c=gray:s=108x192:d=3:r=30", "-f", "lavfi", "-i", "sine=duration=3",
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(media / "clip.mp4"),
    )
    files = {"voice": media / "voice.mp3", "synced": media / "clip.mp4"}
    calls: list[tuple] = []

    def download(url: str) -> bytes:
        kind = url.split("://")[0]
        return files[kind].read_bytes() if kind in files else b"\x89PNG fake"

    def record(name, value):
        def fake(*args, **kwargs):
            calls.append((name, args, kwargs))
            return value
        return fake

    monkeypatch.setattr(fal_client, "generate_voice", record("voice", "voice://x"))
    monkeypatch.setattr(fal_client, "generate_character_image", record("image", ("image://x", 7)))
    monkeypatch.setattr(fal_client, "generate_video", record("video", "video://x"))
    monkeypatch.setattr(fal_client, "generate_lipsync", record("lipsync", "synced://x"))
    monkeypatch.setattr(fal_client, "upload_bytes", record("upload", "padded://x"))
    monkeypatch.setattr(fal_client, "download", download)
    monkeypatch.setattr(run, "build_plan", lambda idea: (PLAN, "locked"))
    monkeypatch.setattr(bench, "build_plan", lambda idea: (PLAN, "locked"))
    monkeypatch.setattr(bench, "fetch_prices", lambda models: {"m/video": {"unit_price": 0.1, "unit": "seconds"}})

    def transcribe(audio: bytes, filename: str) -> str:
        if filename.startswith("final"):
            return " ".join(s.line for s in PLAN.shots)
        return PLAN.shots[int(filename.removeprefix("shot").split("_")[0])].line

    monkeypatch.setattr(run, "_transcribe", transcribe)
    return calls


def test_run_mvp_end_to_end(tmp_path, fake_providers):
    run_dir = run.run_mvp("idea", out_root=tmp_path / "runs")
    manifest = json.loads((run_dir / "run.json").read_text())
    assert manifest["status"] == "done"
    assert manifest["output"]["final_verbatim_match"] is True
    assert manifest["output"]["duration_in_range"] is True
    assert (run_dir / "final.mp4").exists()
    steps = [s["step"] for s in manifest["steps"]]
    assert steps.count("video") == 2 and steps.count("lipsync") == 2 and steps.count("image") == 2
    assert all(s["ok"] for s in manifest["steps"])


def test_bench_shares_upstream_and_varies_only_video(tmp_path, fake_providers):
    models = ["m/video", "fal-ai/kling-video/v1.6/standard/image-to-video"]
    ideas = tmp_path / "bench" / "ideas.json"
    ideas.parent.mkdir()
    ideas.write_text(json.dumps([{"id": "a", "text": "x"}, {"id": "b", "text": "y"}]))

    bench_dir = bench.run_bench(ideas, models, tmp_path / "out", concurrency=2, only={"a"})

    calls = fake_providers
    # Upstream once per idea, video once per shot per model.
    assert sum(1 for c in calls if c[0] == "voice") == 2
    assert sum(1 for c in calls if c[0] == "image") == 2
    video_models = sorted(c[1][3] for c in calls if c[0] == "video")
    assert video_models == sorted(models * 2)
    for model in models:
        variant = json.loads((bench_dir / "a" / bench._slug(model) / "variant.json").read_text())
        assert variant["ok"] and variant["final_verbatim_match"] and variant["duration_in_range"]
    assert not (bench_dir / "b").exists()
    rows = list(csv.DictReader((bench_dir / "results.csv").open()))
    assert {r["variant"] for r in rows} == {"shared", *(bench._slug(m) for m in models)}
    assert "| `m/video` | 1/1 | 1/1 | 1/1 |" in (bench_dir / "summary.md").read_text()
    key = json.loads((bench_dir / "key.json").read_text())
    assert sorted(key["a"].values()) == sorted(models)
