# serials-generated-pipeline

An agent that turns a 1–3 sentence idea into an 8–30 s vertical video in which every spoken line
matches the input **word for word**. One command, one video file.

- **Note** (stack, data flow, metrics, what I cut, AI use): [`docs/NOTE.md`](docs/NOTE.md)
- **Example videos:** [elevator.mp4](https://github.com/yourromchikkkkk/serials-generated-pipeline/releases/download/v0-examples/elevator.mp4) (2 shots, 8.4 s) · [odysseus.mp4](https://github.com/yourromchikkkkk/serials-generated-pipeline/releases/download/v0-examples/odysseus.mp4) (4 shots, 11.6 s)
- **Benchmark results:** [`bench/REPORT.md`](bench/REPORT.md)

## Requirements

| What | Why |
|---|---|
| Python 3.11+, [uv](https://docs.astral.sh/uv/) | dependencies and the `pipeline` command |
| FFmpeg on `PATH` (`brew install ffmpeg`) | audio padding, assembly, extracting audio for the final check |
| `FAL_KEY` | fal.ai: image, video, voice and lip-sync generation |
| `OPENAI_API_KEY` | plan LLM (`gpt-4o-mini`) and speech-to-text checks (`gpt-4o-mini-transcribe`) |

## Quick start (v0)

```bash
uv sync
cp .env.example .env    # fill in FAL_KEY and OPENAI_API_KEY
uv run pipeline mvp 'Maya glares at Den as the elevator doors close. She says "You are late again."'
uv run pipeline mvp -f test_scripts/1/test_script.txt
```

Prints the path to `runs/<run_id>/final.mp4`. The run folder holds every intermediate file and
`run.json`: the plan, every paid call (model, wall time, billable units, outcome) and both
verbatim checks. A run takes about 4–7 minutes, almost all of it video and lip-sync generation.

`--plan-only` stops after the plan (no paid media calls).

### How it works

1. **Plan.** One LLM call with structured output returns a setting, the characters and one shot per
   spoken line. Quoted lines in the input are extracted by regex and locked. The LLM's copy of them
   is discarded, so it cannot paraphrase. With no quotes, the LLM writes 1–2 lines once, and that
   text is then locked.
2. **Voice.** TTS per line, then speech-to-text on the audio, compared word for word with the source
   line. One retry, then the run fails rather than ship a wrong line. This runs before any video is
   paid for.
3. **Image, video, lip-sync.** One image per speaker, image-to-video per shot (clip length chosen
   from the audio length, within what the video model allows), then lip-sync with the verified
   audio.
4. **Assembly.** FFmpeg normalizes to 1080×1920 at 30 fps and concatenates. Videos shorter than 8 s
   get the last frame held. Speech over 30 s fails before any video spend. Speech is never cut.
5. **Final check.** Speech-to-text on the delivered `final.mp4`, compared with all the lines.

### Models

Each is overridable in `.env` (see `.env.example`).

| Step | Default | Setting |
|---|---|---|
| plan | `openai/gpt-4o-mini` | `MVP_LLM_MODEL` |
| speech-to-text | `openai/gpt-4o-mini-transcribe` | `MVP_STT_MODEL` |
| image | `fal-ai/flux/dev` | `FAL_CHARACTER_MODEL` |
| voice | `fal-ai/elevenlabs/tts/turbo-v2.5` | `FAL_VOICE_MODEL` |
| video | `fal-ai/kling-video/v1.6/standard/image-to-video` | `FAL_VIDEO_MODEL` |
| lip-sync | `fal-ai/sync-lipsync` | `FAL_LIPSYNC_MODEL` |

The video model is the one that matters: it is about 95% of the cost of a video. Kling v1.6
standard was kept over Kling v4 after the benchmark below: rated equal or better at 45% of the
cost ([`bench/REPORT.md`](bench/REPORT.md)).

## Benchmark

Compares video models on identical inputs. For each idea in the test set, the plan, the verified
voices and the character images are generated **once**; every video model then gets the same
images, motion prompts and audio, and runs video → lip-sync → assembly → final check. Differences
come from the video model, not from a different plan, seed or voice take.

```bash
uv run pipeline bench                                  # all ideas, Kling v4 vs Kling v1.6 standard
uv run pipeline bench --only elevator                  # one idea
uv run pipeline bench --models kling/v4/image-to-video,fal-ai/kling-video/v1.6/standard/image-to-video
```

Test set: [`bench/ideas.json`](bench/ideas.json), each idea tagged with the risk it covers. Costs
use fal.ai's pricing API at run time. Output in `bench/runs/<bench_id>/`:

- `summary.md`: per model: runs finished, verbatim and duration pass rates, cost per video and per
  output second, latency p50/p90
- `results.csv`: one row per paid call, with cost
- `review.html`: blind side-by-side page; rate 1–5 and download `ratings.json` (model names are in
  `key.json`, open it after rating)

Latest run (3 ideas, 2 models, about $8.30 in total):

| | Kling v4 | Kling v1.6 standard |
|---|---|---|
| finished / verbatim / duration 8–30 s | 3/3 / 3/3 / 3/3 | 3/3 / 3/3 / 3/3 |
| cost per video (video + lip-sync) | $1.89 | $0.86 |
| video latency per clip, p50 / p90 | 263 s / 300 s | 171 s / 186 s |
| blind rating, overall (1–5, mean) | 3.0 | 3.3 |
| ideas won (overall) | 1 | 2 |

## Tests

```bash
uv run pytest
```

Offline, no network, no paid calls: line extraction and locking, verbatim matching and word diffs,
plan validation, and `mvp` and `bench` end to end with every provider mocked (real FFmpeg on tiny
generated media).

## Full pipeline (v3): where v0 grows

`pipeline run` is the full design from [`CLAUDE.md`](CLAUDE.md): LangGraph orchestration, a script
quality gate, shot-list approval before any video spend, per-asset gates with targeted
regeneration, optional shot review, a lip-sync gate, MongoDB run records and MinIO media storage.
It was built before v0; [`docs/NOTE.md`](docs/NOTE.md) describes the order I'd add these pieces in,
and [`ROADMAP.md`](ROADMAP.md) lists what's still missing (durable checkpoints, backoff, HITL
timeouts).

```bash
cp .env.example .env    # also ANTHROPIC_API_KEY and LITELLM_MASTER_KEY
docker compose up -d    # LiteLLM (:4000), MongoDB (:27017), MinIO (:9000/:9001)
uv run pipeline run "A detective finds a note that isn't from who she thinks." --shot-review
```

The run pauses at each human checkpoint and prompts in the terminal.

<details>
<summary><code>pipeline run</code> options</summary>

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `script` (positional) | string | — | 1-3 sentence idea, or full script text. Mutually exclusive with `--file` |
| `--file`, `-f` | path | — | Read the script text from a file instead of the command line |
| `--enhance-script` | flag | off | Enable the optional script enhancer stage (asks clarifying questions before proceeding) |
| `--revision-limit` | int | unlimited | Max script enhancer rounds before proceeding with the latest version |
| `--tarantino-threshold` | float (0-1) | `0.7` | Minimum Tarantino quality-gate score required to pass |
| `--tarantino-retry-limit` | int | unlimited | Max Tarantino evaluation rounds before the run stops and hands the decision to you, instead of auto-shipping below threshold |
| `--enable-auto-rewriter` | flag | off | Auto-rewrite the script on a failed Tarantino gate instead of asking you first |
| `--skip-tarantino-evaluation` | flag | off | Skip the Tarantino quality-gate stage entirely and proceed straight to shot-list generation |
| `--per-asset-retry-limit` | int | 0 (single attempt) | Max retries per character/video/voice asset before flagging it for review |
| `--exit-strategy` | `best_scoring_attempt` \| `last_attempt` | `best_scoring_attempt` | Which attempt to keep once `--per-asset-retry-limit` is exhausted |
| `--character-consistency-threshold` | float (0-1) | unset (gate records score only, never rejects) | Cutoff for the character gate and the video character-consistency check |
| `--video-content-threshold` | float (0-1) | unset (gate records score only, never rejects) | Vision-model prompt-adherence cutoff for the video content gate |
| `--shot-review` | flag | off | Enable the optional shot review stage — inspect each shot's generated video/audio (via signed MinIO URLs) before assembly, and reject a single asset for targeted regeneration |
| `--lipsync-retry-limit` | int | 0 (single attempt) | Max retries for the lip-sync gate per shot before flagging it for review |
| `--lipsync-confidence-threshold` | float (0-1) | unset (gate records score only, never rejects) | Sync-confidence cutoff for the lip-sync gate |

The verbatim requirement has no flag: it is always on.

</details>

Known v3 limitations: graph state is in memory (a crash loses the run); retries have no backoff;
multi-character shots pass only the first character's image to the video model; quality gates
ask a general vision model for a 0–1 score instead of using dedicated models. Details and fixes in
[`ROADMAP.md`](ROADMAP.md).

## Project layout

```
src/pipeline/mvp/         v0: run.py (pipeline), plan.py (LLM plan), dialogue.py (verbatim), bench.py
src/pipeline/clients/     fal.ai, LiteLLM, MinIO, MongoDB clients
src/pipeline/graph/       v3: LangGraph state, wiring and one module per stage (nodes/)
src/pipeline/cli.py       `pipeline mvp | bench | run`
bench/ideas.json          benchmark test set
test_scripts/             sample inputs
tests/                    offline tests
docs/NOTE.md              submission note
config/litellm/           LiteLLM proxy config (v3)
docker-compose.yml        LiteLLM + MongoDB + MinIO (v3)
```
