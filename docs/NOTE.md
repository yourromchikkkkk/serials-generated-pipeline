# AI-generated vertical series: pipeline note

Roman Korin · [repo](https://github.com/yourromchikkkkk/serials-generated-pipeline) · examples:
[elevator.mp4](https://github.com/yourromchikkkkk/serials-generated-pipeline/releases/download/v0-examples/elevator.mp4),
[odysseus.mp4](https://github.com/yourromchikkkkk/serials-generated-pipeline/releases/download/v0-examples/odysseus.mp4)

**This is my second iteration of the task, reworked based on the feedback I received on the
first one.** What changed, point by point:

| Feedback on the first iteration | What I did in this one |
|---|---|
| the complex 9-stage architecture hid the simple starting point and the path from prototype to a larger system | built v0: one command, five steps, no database or human checkpoints; the full graph is now framed as where v0 grows, step by step, each step tied to the failure it fixes (Part 2) |
| no analysis behind the model choice: no comparison on the same prompts, no cost or generation-time numbers | built a benchmark that runs models on identical inputs with live prices and blind rating; Kling v4 vs v1.6 measured and the choice justified with numbers (Model choice) |
| too generic, not enough of my own view on generating video series specifically | the note now centres on what is specific to video: word-for-word speech as a hard gate, voice before video so failures cost cents, the video model as ~95% of cost, lip-sync as the weakest step |
| metrics had no test dataset and no priorities | a tagged test set, regression tiers by cost, a ship rule, and a first-week vs. later table (Part 3) |
| several pages on the orchestrator comparison | cut to one paragraph; the space goes to generation choices and measurements |

- `uv run pipeline mvp "<idea>"` → one 8–30 s vertical video whose spoken lines match the input
  word for word. Five steps, no database, no human checkpoints.
- Word-for-word is enforced by construction (quoted lines never pass through an LLM) and checked
  twice by speech-to-text: on each voice take, and on the delivered file.
- `uv run pipeline bench` compares variants on identical inputs: cost, latency, pass rates, blind
  review. First finding: the video model is ~95% of the cost of a video.

## Part 1. Stack

**Orchestration: LangGraph.** LangGraph is built on a graph model, which fits naturally with how
our process actually works: not a straight line, but a flow with real decision points. Rejected:
n8n doesn't hold up once workflows get complex and need proper fallback or retry logic. AutoGen is
built around agents talking to each other rather than following an explicit workflow. With CrewAI,
our process is closer to a strict multi-stage pipeline with hard decision gates than a team
collaborating. Temporal: bringing it in now would be over-engineering.

**Inference: LiteLLM.** Since it's open source, model routing becomes part of our own platform
layer and we can change the logic ourselves whenever we need to. The cost is operational: we have
to deploy, monitor, and scale it ourselves.

**Generation: fal.ai.** It offers a single SDK across image, video, audio, and 3D generation, it
runs roughly 30 to 40 percent cheaper than Replicate, and it has the widest model selection of the
three (Eden AI, Replicate, fal.ai). fal.ai already covers lip-sync too, so there's no need to bring
in a separate vendor for it. **Montage: FFmpeg.** It's open source, handles pretty much any audio
or video format we'd throw at it, and it's the last step in the pipeline.

**Risks.** There's no self-hosted alternative in the generation space, so it's inherently an extra
point of failure for the whole system. Self-hosting LiteLLM means staying on top of updates and
keeping the service properly isolated, which is real ongoing work, not a one-off.

## Part 2. Data flow

| # | v0 step | Produces | Why |
|---|---|---|---|
| 1 | **Plan**: one LLM call, Pydantic structured output | setting, characters, one shot per line + motion prompt | quoted lines are regex-extracted and locked; the LLM's copy is discarded, so it can't paraphrase |
| 2 | **Voice**: TTS, then STT vs. the line | verified `.mp3` per shot | runs before any video spend; one retry, then fail rather than ship a wrong line |
| 3 | **Image → video → lip-sync**, shots in parallel | one image per speaker, one clip per shot | audio padded with silence, never words; clip length follows the audio |
| 4 | **Assembly**: FFmpeg, 1080×1920/30 fps | `final.mp4` | speech never cut; >30 s of speech fails before video spend |
| 5 | **Final check**: STT on `final.mp4` | pass/fail + word diff | lip-sync re-encodes audio, so verify what ships |

State: `runs/<run_id>/` holds every artifact; `run.json` records the plan, every paid call (model,
time, billable units, outcome) and both checks. The benchmark reads it.

**Growing it, one failure at a time.** The full graph (`pipeline run`) exists but was built first,
which was the wrong order. The path I'd take from v0:

| | Add | Because |
|---|---|---|
| v1 | stage cache by input hash, resumable runs, 429 backoff, numeral-aware matching | a crash mid-video loses all spend; "25" vs "twenty-five" fails a correct take |
| v2 | per-asset gates (face identity across shots, vision prompt check), regenerate only the failed asset | at 2+ shots the most visible defect is a changing face |
| v3 | LangGraph: script gate, shot-list approval before video spend, shot review, durable checkpoints | human review pays off only right before the expensive step |

## Part 3. Metrics and evaluation

| Tier | Metrics | Use |
|---|---|---|
| **Hard gates** | word-for-word lines, duration 8–30 s, run completed | must be 100%, or the version is rejected |
| **Automatic** | cost per output second, p50/p90 latency per stage, retry/failure rate, face-identity similarity, vision prompt adherence, lip-sync offset, frozen/black frames | tracked per run, compared across versions |
| **Human** | blind pairwise A/B on motion, identity, lip-sync, overall | the real quality signal until automatic judges agree with it (e.g. 85%) |

**Eval process.** Test set (`bench/ideas.json`) tagged by risk: multiple speakers, numerals and
names, long lines, action, low light, no quotes; every real failure becomes a case. A *variant* is
any config change (model, prompt, parameter, version); upstream steps are held fixed so only the
change differs. Regression tiers by cost: offline mocked tests on every commit (free), plan + voice
+ STT over the test set on every PR (cents), full paid bench on demand (dollars, capped). Every run
is stamped with commit and config hash. Ship rule: hard gates 100%, pairwise win rate ≥ 50%, cost
per second within budget.

| First week | Later |
|---|---|
| hard gates in code (done) · `run.json` with cost and latency (done) | automatic judges calibrated on human ratings |
| bench on fixed inputs + blind review (done) · offline end-to-end tests (done) | nightly paid regression in CI, trends dashboard |
| test set grown to 6–8 tagged ideas | real failures flowing into the test set automatically |

## Model choice

Same plan, voices and images per idea; only the video model changes. Live fal.ai prices; blind
A/B rating. Details: `bench/REPORT.md`.

| | Kling v4 | Kling v1.6 standard |
|---|---|---|
| finished / verbatim / duration | 3/3 / 3/3 / 3/3 | 3/3 / 3/3 / 3/3 |
| cost per video · latency per clip (p50) | $1.89 · 263 s | $0.86 · 171 s |
| rating: motion / identity / lip-sync / overall | 3.7 / 3.7 / 3.0 / 3.0 | 3.7 / 4.7 / 3.3 / 3.3 |

**Decision: v1.6.** v4 is 2.2× the cost and wasn't rated better; when quality ties, cost decides.
Lip-sync scored lowest for both and is a shared step, so the next variant to test is a one-call
talking-avatar model against video + lip-sync. Limits: 3 ideas, one run, one rater.

## What I cut and why

| Cut | Why | Done properly |
|---|---|---|
| no human checkpoints in v0 | one command, as the task asks | shot-list approval before video spend |
| one voice retry, then fail | a wrong line is worse than a failed run | retry with other voice settings, then flag |
| no identity check, no backoff, local files only | 1–2 shots rarely drift; single runs don't hit limits | face-embedding gate, backoff, object storage + run records |
| quality rated by one person on 3 ideas | enough for cost data and the harness | 6–8 ideas, several runs, several raters |

## Part 5. How I worked with AI

Claude Code wrote almost all of the code. The harness is `CLAUDE.md` in the repo: target design,
canonical data shapes and non-negotiables, read at the start of every session so the agent builds
against one spec and flags conflicts instead of improvising. I set the constraints and checks:
quoted lines never pass through an LLM; voice is verified before any video spend; every paid call is
recorded; offline mocked tests run before anything costs money.

Where AI was wrong or needed correcting:
- The first version was the full 9-stage graph, straight from the spec. It worked but buried the
  simple path; v0 was rebuilt as a 5-step script.
- Kling v4 changed the API (`start_image_url`, integer 3–30 s instead of "5"/"10"); the agent
  checked fal's published schema instead of reusing the old wrapper. The README still described
  5/10 s clips afterwards; docs drift had to be caught in review.
- The first benchmark duplicated ~60 lines of the pipeline. Merging them introduced a bug (a
  keyword passed twice, crashing every successful variant), caught by a new offline end-to-end test
  before any paid run.
- I switched the default to Kling v4 before measuring it; the benchmark reversed that. Model choices
  now go through the bench.
