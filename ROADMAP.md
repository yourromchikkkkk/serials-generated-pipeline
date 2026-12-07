# Roadmap

Remaining work, ordered by dependency and blast radius rather than by file or theme: durable run
state comes first because it changes every other item below from "redo the whole run" to "patch
one thing," and several later phases explicitly assume it exists.

## Where the project stands

Implemented end-to-end: script loading → script enhancer (optional HITL) → Tarantino quality gate
(skippable, mandatory human decision if retries exhaust instead of auto-shipping) → shot-list
generation (strict-schema LLM output) → shot validation (mandatory HITL) → per-shot generation
(character/video/voice, each independently gated and retried) → shot review (optional HITL,
targeted single-asset regeneration) → lip-sync gate (sync-confidence gated) → final assembly
(concatenate, normalize, upload to MinIO, print a presigned URL).

Already resolved from earlier gap analysis: Redis was removed from the stack entirely (it was
provisioned but never called from `src/pipeline`); fal.ai provider errors are now truncated
before surfacing (`fal_client._subscribe` + `_truncate_long_strings`) instead of dumping full
request bodies — including any inline base64 media — into the terminal.

The phases below are what's left.

## Phase 0 — Quick wins (no dependencies, do anytime)

- **Pipeline version drift.** `assembly.py:26` hardcodes `PIPELINE_VERSION = "0.1.0"`, a separate
  literal from `pyproject.toml`'s `version`. Nothing keeps them in sync. Fix: read it once via
  `importlib.metadata.version("serials-generated-pipeline")`.
- **Unvalidated shot-edit JSON.** `cli.py:172` runs raw `json.loads()` on whatever the user types
  for shot-validation edits, with no schema check before it's handed to `Command(resume=...)`.
  Malformed input throws a raw `JSONDecodeError` or fails deeper inside the graph instead of
  getting a clean re-prompt. Fix: validate parsed edits against `ShotSpec`-shaped fields before
  resuming.
- **Finish the error-truncation rollout.** `fal_client.py` now truncates long strings out of
  provider error messages; `litellm_client.py` doesn't have the same treatment yet, so a
  large-prompt/large-image LLM error can still flood the terminal. Apply the same pattern there.

## Phase 1 — Durable run state

- **Run state is not durable.** `build_graph()` compiles with `MemorySaver`
  (`src/pipeline/graph/base.py:22`), an in-process, in-memory checkpointer. Every HITL pause
  (script enhancer questions, Tarantino approval, shot validation, shot review) suspends the graph
  via `interrupt()` and waits for `Command(resume=...)` from the *same* process. If that process is
  killed or crashes while waiting, the entire run — every shot, every generated asset, every
  dollar spent on fal.ai calls — is gone, with no way to resume that `run_id` elsewhere.
  `save_run()` (Mongo) only runs once, at the very end of `cli.py:main()`, so even Mongo has zero
  record of an in-progress run.

  **Fix:** swap `MemorySaver` for a persistent LangGraph checkpointer keyed on `run_id`
  (Mongo- or SQLite-backed), and call `save_run()` after every stage transition, not just at the
  end.

  **Why first:** Phase 2's rate-limit backoff, Phase 3's HITL timeouts, and Phase 5's
  caching/identity work all assume a run can survive a crash or restart. Building any of them on
  top of ephemeral, single-process state only compounds the cost of losing it.

## Phase 2 — Provider call reliability

- **No backoff or rate-limit handling.** Every retry loop (`_generate_character`,
  `_generate_video`, `_generate_voice`, `lipsync._generate_lipsync`) retries immediately with no
  backoff or jitter, and none distinguish a 429 from a genuine quality failure. Combined with
  `ThreadPoolExecutor(max_workers=4)` firing concurrent requests per shot
  (`per_shot_generation.py:364`), a multi-shot episode can burst past fal.ai's rate limit and burn
  a quality-retry attempt on what was actually a rate limit.

  **Fix:** add exponential backoff with jitter to the retry loops, and special-case 429s (visible
  via `FalClientHTTPError.status_code`, already captured by `_subscribe()`) to wait-and-retry
  instead of consuming `per_asset_retry_limit`.

  Not blocked by Phase 1, but cheaper to get right once a transient failure doesn't also risk
  losing the whole run.

## Phase 3 — HITL robustness

- **HITL prompts can hang forever.** CLAUDE.md §2.2 flags this as an open decision. `cli.py`'s
  `input()` calls (script enhancer questions, Tarantino approve/revise, shot approval, shot
  review) block indefinitely with no timeout. A run someone forgets to come back to just sits
  there — or dies with the terminal.

  **Fix:** add a timeout that falls back to a documented default decision (e.g. "proceed with
  latest version").

  **Depends on Phase 1** — a timeout is only safe once an abandoned run can be resumed or cleanly
  recovered later; today, timing out a hung prompt would just discard the same in-memory state
  that crashing on it would.

## Phase 4 — Quality-gate completeness

- **Quality gates are silent no-ops by default.** Every threshold besides
  `tarantino_score_threshold` (`video_content_score_threshold`, `character_consistency_threshold`,
  `character_consistency_borderline_band`, `lipsync_confidence_threshold`) defaults to `None`, so a
  default run never rejects on content-match or consistency score. Reasonable for a quick draft,
  but there's no CLI flag for `target_duration_sec` at all, and a "client deliverable" run has no
  way to set an episode-level target duration without hand-editing `Run.parameters`.

  **Fix:** add the missing CLI flags (`--target-duration-sec` at minimum), and consider a
  `--quality-preset client|draft` flag that sets the whole threshold set at once.

- **Verbatim voice matching is brittle.** `_normalize()` (`per_shot_generation.py:161`) only
  lowercases and collapses whitespace before comparing the STT transcript to source dialogue.
  Correct on purpose given the hard verbatim requirement (CLAUDE.md §5), but STT engines routinely
  differ on numerals ("5" vs. "five") or punctuation even when the audio is objectively right,
  burning retry attempts on false negatives.

  **Fix:** normalize punctuation and numeral/word variants before comparison, and log the
  transcript-vs-source diff on mismatch so a flagged shot is diagnosable at a glance.

  Neither item depends on earlier phases; grouped here because both make gates the system already
  has behave correctly before Phase 5 adds new gate-adjacent surface area that would otherwise
  inherit the same gaps.

## Phase 5 — Character and scene consistency

- **Characterless shots generate an invisible, uncached image.** Shots with no `character_refs`
  generate a one-off scene image from `scene_description` (`per_shot_generation._scene_image_bytes`)
  to satisfy the image-to-video provider's required input — but it's regenerated fresh (and
  differently) on every retry or shot-review regeneration, never persisted as a queryable record,
  and invisible to the shot-review HITL step (`shot_review.py:47` only shows `character_url` from
  `run.character_references`, which stays `null` for these shots).

  **Fix:** give scene images a lightweight record (synthetic `character_id` on
  `CharacterReference`, or a dedicated `VideoGeneration` field) so they're cached, stored at a
  stable MinIO key, and surfaced in the shot-review payload.

- **Multi-character shots only condition on the first character.** `_process_shot` generates a
  `CharacterReference` for every id in `shot.character_refs`, but only downloads and passes
  `character_refs[0]` into `_generate_video` (`per_shot_generation.py:335-339`) — every other
  character is generated, cached, and then ignored by the video call.

  **Fix:** pass all reference images to the video provider if it supports multi-image
  conditioning, or compose references into one image, rather than silently dropping the rest.

- **No cross-run character identity.** Character caching lives only in the `cache` dict inside one
  `generate()` call. There's no store mapping a character identity to a canonical reference image
  across *separate* runs, so a recurring character in a follow-up episode gets a freshly
  generated — and likely different-looking — reference each time.

  **Fix:** persist approved character references keyed by a stable character identity (Mongo or a
  well-known MinIO key), and have generation look up an existing reference before creating a new
  one.

  **Depends on Phase 1** (persisted state makes "look up an existing reference" a real query
  instead of best-effort in-memory caching) **and benefits from Phase 4** (consistency thresholds
  need to be reachable via CLI to actually enforce the improved conditioning).

## Phase 6 — Engineering hygiene

- **No automated tests.** `tests/` exists but is empty; there's no CI. Every fix that produced
  this roadmap (the fal.ai empty-image-url bug, the assembly frozen-frame bug, the
  base64-in-error-messages bug) was caught by hand, running the real pipeline against paid
  providers — an expensive, slow feedback loop where gate-logic regressions (retry counts, exit
  strategy, verbatim matching) are easy to reintroduce silently.

  **Fix:** unit-test the pure logic first — `select_attempt`, `_normalize`/verbatim matching,
  `_tier1_check`'s duration/frame parsing, `assembly._fit_duration`/`_normalize_clip` (ffmpeg is
  already a requirement, so these can run for real against synthetic clips). Mock
  `fal_client`/`litellm_client` for the retry/gate decision trees (retry vs. pass vs. flagged) in
  each node module. Add CI to run it on every change.

  Doesn't block correctness of any single run today, but the longer it waits, the more the
  codebase grows without safety-net coverage. Fine to start alongside Phase 1 if capacity allows —
  it's just lowest-consequence if it doesn't happen first.

## How to use this

Work phases in order unless a specific issue is actively costing money or blocking a real run
today — in that case, patch it directly and update this document so it stays an accurate picture
of what's actually been addressed versus what's still open.
