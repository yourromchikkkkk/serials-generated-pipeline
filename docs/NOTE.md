# AI-generated vertical series: pipeline note

Roman Korin · repo: https://github.com/yourromchikkkkk/serials-generated-pipeline

<!-- DRAFT. Sections marked [YOU] are yours to write: Part 1 must be written without AI per the
task, and Part 5 is a personal reflection. Everything else is a draft to edit. Target: 2 pages. -->

## TL;DR

- `uv run pipeline mvp "<idea>"` → one 8–30 s vertical video whose spoken lines match the input
  word for word. Five steps, no database, no human checkpoints.
- The word-for-word line is enforced by construction (quoted lines never pass through an LLM) and
  then checked twice by speech-to-text: on each voice take, and on the delivered file.
- `uv run pipeline bench` compares pipeline variants on identical inputs and reports cost, latency,
  pass rates and a blind review page. First result: the video model is ~95% of the cost of a video.

## Part 1. Stack [YOU]

<!-- Write this yourself (task rule: no AI). Suggested shape, ~1/3 page:
- Orchestration in 3-4 lines: v0 is a plain script on purpose; LangGraph is where it goes once
  there are real branches, loops and human pauses (link ROADMAP for the rest).
- The decisions that matter more for video: one generation vendor (fal.ai) and why; why
  image -> video -> lip-sync instead of a model that generates speech itself (it can't guarantee
  the exact line); why voice is generated first.
- Risks of the chosen stack. -->

## Part 2. Data flow

### v0: what runs today

| # | Step | Produces | Why it's here |
|---|---|---|---|
| 1 | **Plan**: one LLM call, structured output (Pydantic) | `Plan`: setting, characters (appearance, voice), one shot per line with a motion prompt | Quoted lines are pulled out of the input by regex and locked; the LLM's copy is thrown away, so it can't paraphrase. No quotes → the LLM writes 1–2 lines once, then those are locked. |
| 2 | **Voice**: TTS per line, then STT, compared with the line | verified `.mp3` per shot | Runs before any video is paid for. A wrong take costs cents; one retry, then the run fails instead of shipping a wrong line. |
| 3 | **Image → video → lip-sync** per shot, in parallel | one image per speaker (reused across shots), a clip per shot | Audio is padded with silence (never words) so each clip is long enough; clip length follows the audio. |
| 4 | **Assembly**: FFmpeg normalize to 1080×1920/30 fps, concatenate | `final.mp4` | Speech is never cut; over 30 s of speech fails before video spend. |
| 5 | **Final check**: STT on `final.mp4` | pass/fail + word diff | Lip-sync re-encodes audio, so the file that ships is what gets verified. |

State and media: everything lands in `runs/<run_id>/`, and `run.json` records the plan, every
paid call (model, wall time, billable units, ok/error) and both verbatim checks. That manifest is
what the benchmark reads.

### Growing it, one failure at a time

Each addition is justified by a failure it removes, not by architecture for its own sake.

| Step | Add | Because |
|---|---|---|
| v1 | stage cache keyed by input hash; resume a run; backoff on 429s; numeral-aware text matching | a crash during video loses every dollar spent; rate limits burn retries; "25" vs "twenty-five" fails a correct take |
| v2 | per-asset gates (face-identity similarity across shots, vision-model prompt check) that regenerate only the failed asset | at 2+ shots the most visible defect is the character changing face; redoing a whole shot for a bad voice wastes video spend |
| v3 | LangGraph graph: script quality gate, shot-list approval before video spend, optional shot review, durable checkpoints | human approval only earns its cost right before the expensive step; pauses need state that survives a restart |

The v3 graph exists in the repo (`pipeline run`). It was built first, which was the wrong order; v0
is what I'd start with in practice.

## Part 3. Metrics and evaluation

### What we measure

| Tier | Metrics | Use |
|---|---|---|
| **Hard gates** | spoken lines word for word; duration 8–30 s; run completed | must be 100%; any miss rejects a pipeline version regardless of other scores |
| **Automatic** | cost per output second; p50/p90 latency per stage; retry and failure rate per stage; face-identity similarity between shots; vision-model prompt adherence; lip-sync offset; frozen/black frame detection | tracked per run, compared across versions |
| **Human** | blind pairwise "A or B" on motion, identity, lip-sync, overall; acting and emotion; "would I watch the next episode" | the real quality signal; pairwise is more consistent than 1–5 scores |

Automatic quality scores only replace human review once they agree with human pairwise choices
often enough (target ~85%); until then they're for spotting problems, not making decisions.

### Eval process

- **Test set** (`bench/ideas.json`): ideas tagged by the risk they test: multiple speakers,
  numerals and names (verbatim risk), long lines, action, low light, free mode (no quotes). Every
  failure found in real use becomes a new case.
- **Variants, not models**: a variant is any config change (model, prompt, parameter, pipeline
  version). Upstream steps are held fixed so only the changed step differs; each case runs several
  times because generation is random.
- **Regression tiers by cost**: (0) offline tests with mocked providers, every commit, free;
  (1) plan + voice + STT over the whole test set, every PR, cents; (2) full paid bench on changed
  variants, on demand or nightly, with a budget cap.
- **Comparing versions**: every run is stamped with git commit, config hash and pipeline version
  and appended to one history file. Ship rule: hard gates 100%, pairwise win rate ≥ 50% at the
  lower confidence bound, cost per second within budget.

### First week vs. later

| First week | Later |
|---|---|
| hard gates in code (done: verbatim ×2, duration) | automatic quality judges calibrated against human ratings |
| `run.json` per run with cost and latency (done) | nightly paid regression in CI |
| bench on fixed inputs + blind review page (done) | trends dashboard across versions |
| test set of 6–8 tagged ideas | failures from real use flowing into the test set automatically |
| offline tests for text locking and verbatim matching (done) | cross-episode character identity store |

## Model choice: what the bench says

Method: 3 ideas; plan, voices and images generated once per idea and shared; only the video model
changes; lip-sync, assembly and the final check run identically. Prices from fal.ai's pricing API
at run time. Quality rated blind, A/B shuffled. Full report: `bench/REPORT.md`.

| | Kling v4 | Kling v1.6 standard |
|---|---|---|
| finished / verbatim / duration in range | 3/3 / 3/3 / 3/3 | 3/3 / 3/3 / 3/3 |
| cost per video (video + lip-sync) | $1.89 | $0.86 |
| video latency per clip, p50 / p90 | 263 s / 300 s | 171 s / 186 s |
| blind rating: motion / identity / lip-sync / overall | 3.7 / 3.7 / 3.0 / 3.0 | 3.7 / 4.7 / 3.3 / 3.3 |
| ideas won | 1 | 2 |

**Decision: Kling v1.6 standard.** v4 is 2.2× the cost and 1.5× slower, and wasn't rated better.
When quality is indistinguishable, cost decides. Plan, voice and images cost $0.03–0.04 per video,
so the video step is where money goes.

What the ratings point to next: lip-sync scored lowest for both models, and it's a shared step,
so swapping video models can't fix it; the next variant to test is a one-call talking-avatar
model against the video + lip-sync chain. v4's face drifted on one idea, which an automatic
face-similarity check would catch. Low motion on one idea for both models points at the motion
prompt, not the model. Limits: 3 ideas, one run, one rater; certain on cost and latency, not on a
0.3-point quality gap, but v4 would need to be clearly better to justify its price.

## What I cut and why

| Cut | Why | Done properly |
|---|---|---|
| no human checkpoints in v0 | one command, no pauses, as the task asks | shot-list approval before video spend (exists in v3) |
| one voice retry, then fail | shipping a wrong line is worse than failing | retries with a different voice and settings, then flag for a human |
| no identity check between shots | 1–2 shots of one speaker each rarely drift visibly | face-embedding similarity against the reference image |
| exact word matching, numerals not normalized | strict on purpose given the requirement | normalize numerals and names on both sides, log the diff |
| local files, no database | nothing to install beyond FFmpeg | object storage + run records, as in v3 |
| no backoff or rate-limit handling | single runs never hit limits | exponential backoff with jitter; 429s don't use up quality retries |
| benchmark quality rated by one person on 3 ideas | enough to get the harness and cost data | 6–8 ideas, several runs each, more than one rater |

## Part 5. How I worked with AI [YOU]

<!-- Your reflection. Moments from the sessions you could use:
- Claude Code built most of the code; I set the constraints (verbatim by construction, voice
  before video, every paid call recorded) and reviewed every change.
- Switching to Kling v4: the model's schema differs from v1.6 (`start_image_url`, integer
  duration 3-30 instead of "5"/"10"). It was checked against fal's published schema before editing,
  not assumed from the old wrapper.
- AI misses: the README kept describing 5/10 s clips after the switch; real API keys ended up
  in .env.example and were caught before commit.
- The first version was the full 9-stage graph; the feedback made clear the simple path should
  have come first, so v0 was rebuilt as a 5-step script.
- Add 1-2 chat links or exports. -->
