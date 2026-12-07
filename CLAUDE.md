# CLAUDE.md

This file is the working brief for whoever (human or agent) builds this repo. It exists so that
context survives between sessions: what the system is, how it's designed, and what the hard
requirements are. **Read this file first when resuming work.** If something said mid-session
conflicts with this file, this file wins unless it's explicitly updated.

Build order and what to implement in a given session are directed by the person you're working
with, turn by turn — this file is not a task list or a phase plan. Its job is to make sure you
always have the full picture of the intended system so nothing gets rebuilt inconsistently or
reinvented from scratch across sessions.

## 0. What this repo is

An agent that takes a short idea (1–3 sentences) and produces a vertical video with a spoken line
that matches the input text **verbatim**, driven end-to-end by a single pipeline run.

## 1. Stack (target architecture)

| Layer                             | Choice                               | Why (short)                                                                                                                                                                                                                                                   |
| --------------------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Orchestration                     | LangGraph                            | Pipeline is a graph with real decision gates (diamonds), not a linear chain or a team of negotiating agents. Checkpoints state, native Pydantic integration, handles branching/looping natively.                                                              |
| Inference (LLM routing)           | LiteLLM                              | Self-hosted, vendor-agnostic, we own the routing logic ourselves. Operational cost: we deploy/monitor/scale it.                                                                                                                                               |
| Generation (image/video/voice/3D) | fal.ai                               | Single SDK across modalities, ~30–40% cheaper than Replicate, widest model selection of the options considered (Eden AI, Replicate, custom adapter). ElevenLabs is still best-in-class for voice, but fal.ai is kept as the single generation vendor for now. |
| Lip-sync                          | fal.ai (Kling Omni lip-sync / Hedra) | Already covered by the generation vendor, no separate vendor needed.                                                                                                                                                                                          |
| Montage                           | FFmpeg                               | Open source, handles any format, deterministic last step, no model involved.                                                                                                                                                                                  |
| Observability                     | LangSmith                            | Native fit with LangGraph.                                                                                                                                                                                                                                    |

Rejected alternatives — n8n (too brittle once workflows need real retry/fallback/eval logic),
AutoGen (built for agents negotiating an unknown solution path, our pipeline is deterministic),
CrewAI (models a team of roles, our process is a strict multi-stage pipeline with hard gates, not
a collaborating team), Temporal (durable execution is compelling but is over-engineering for now —
revisit as an outer layer later), custom orchestrator (3–4x the dev time, only worth it once we
need integration patterns no framework supports), OpenRouter/Portkey (hosted routing, less control,
Portkey also ruled out on cost/experience).

## 2. Full pipeline (target design)

Flow: **Input → Script enhancer (optional, HITL) → Tarantino evaluation (quality gate) → Shot-list
generation → Shot validation (HITL) → Per-shot generation (character + video + voice, each
independently gated) → Shot review (optional, HITL) → Lip-sync gate → Assembly.**

### 2.1 Input script

Entry point; captures the user's idea and all run-level config.

- **Input:** `script_text` (1–3 sentence idea or full script), optional `dialogue_lines`, plus the
  full parameter set (duration, aspect ratio, provider choices, thresholds, toggles — see 2.9).
- **Process:** validates against the parameter schema, creates the `Run` record with all retry
  counters at zero.
- **Output:** a validated `Run` object every later stage reads from and writes back to.
- **On failure:** malformed input is a hard fail (schema-validation error), not a retry — no
  generation cost has been spent yet.

```json
{
  "run_id": "unique identifier for the whole execution",
  "script_text": "original user input, 1-3 sentence idea or full script",
  "dialogue_lines": "verbatim lines, if supplied separately from script_text",
  "parameters": "full run config object: duration, providers, thresholds, toggles",
  "status": "run-level state machine position",
  "created_at": "timestamp of run creation",
  "revision_count": "counter, initialized to 0",
  "tarantino_retry_count": "counter, initialized to 0",
  "shot_validation_retry_count": "counter, initialized to 0",
  "per_asset_retry_count": "counter, initialized to 0",
  "lipsync_retry_count": "counter, initialized to 0"
}
```

### 2.2 Script enhancer (optional, human-in-the-loop)

Improves a thin/ambiguous idea by asking clarifying questions (setting, tone, key beats) before
evaluation.

- **Input:** `script_text`, gated by `enable_script_enhancer`.
- **Process:** if enabled, LLM asks clarifying questions, user answers are merged into an expanded
  script. If disabled, the stage is skipped and `script_text` passes through unchanged.
- **Output:** an (optionally) enhanced script.
- **On failure/looping:** bounded by `revision_count_limit`; past that, proceeds with the latest
  version instead of looping forever. Open decision: timeout policy if the user never answers the
  clarifying questions and the run pauses.

```json
{
  "run_id": "parent run identifier",
  "revision_number": "sequential index of this revision",
  "previous_text": "script text before this revision",
  "clarifying_questions": "questions asked to the user by the enhancer",
  "user_answers": "user's responses to the clarifying questions",
  "revised_text": "resulting script after this revision",
  "revision_count": "current loop count, checked against revision_count_limit"
}
```

### 2.3 Tarantino evaluation

Automated quality gate on the script itself — rejects weak material before any paid generation,
the cheapest place to catch a bad idea.

- **Input:** the (possibly enhanced) script.
- **Process:** LLM scores the script against a rubric (originality, clarity of conflict,
  suitability for short-form vertical video), returns a numeric score + written feedback, compared
  to `tarantino_score_threshold`.
- **Output:** score ≥ threshold → shot-list generation. Score < threshold → feedback routed to the
  auto-rewriter (if `enable_auto_rewriter`) or straight to the user for a manual decision.
- **On failure/looping:** bounded by `tarantino_retry_count_limit`; once exhausted, proceeds with
  the best-scoring version and flags the run as "shipped below quality threshold."

```json
{
  "run_id": "parent run identifier",
  "script_revision_id": "which script version was scored",
  "score": "numeric quality score returned by the evaluator",
  "feedback_text": "model's written critique of the script",
  "threshold_used": "tarantino_score_threshold value at evaluation time",
  "decision": "one of: pass, routed_to_rewriter, routed_to_user",
  "tarantino_retry_count": "current loop count, checked against tarantino_retry_count_limit"
}
```

### 2.4 Shot-list generation

Translates the approved script into a structured, machine-actionable production plan.

- **Input:** approved script, `num_shots` (if specified), `target_duration_sec`.
- **Process:** LLM call produces a `ShotSpec` per shot — scene description, camera direction, exact
  dialogue line, character references needed, per-shot duration — as validated structured JSON.
- **Output:** an ordered list of `ShotSpec` objects for the episode.
- **On failure:** malformed JSON / schema-validation failure triggers an automatic re-prompt to the
  same LLM call; cheap, no human needed.

```json
{
  "shot_id": "unique identifier for this shot",
  "run_id": "parent run identifier",
  "order_index": "position of this shot in the final sequence",
  "scene_description": "what happens in the shot",
  "camera": "camera direction or movement",
  "dialogue_line": "exact verbatim text to be spoken in this shot",
  "duration_sec": "target duration for this shot",
  "character_refs": "list of character ids required in this shot"
}
```

### 2.5 Shot validation (mandatory human checkpoint)

The first mandatory HITL checkpoint — approve the production plan before any expensive
image/video/voice generation begins.

- **Input:** the full shot list.
- **Process:** presented to the user for approval or edit. Not optional (unlike `shot_review` and
  `final_review` downstream), because it sits right before the expensive part of the pipeline.
- **Output:** an approved shot list, or an edited one resubmitted for re-approval.
- **On failure/looping:** bounded by `shot_validation_retry_limit`; once exhausted, proceeds with
  the latest shot list instead of blocking the run permanently.

```json
{
  "run_id": "parent run identifier",
  "shot_list_version": "version of the shot list being approved",
  "approved_by": "identifier of the approving user",
  "edits": "any manual changes made to the shot list before approval",
  "shot_validation_retry_count": "current loop count, checked against shot_validation_retry_limit"
}
```

### 2.6 Per-shot generation

Produces the actual media assets for every shot, in parallel, each independently quality-gated.

- **Input:** one `ShotSpec` per parallel branch.
- **Process:** for each shot, three assets are generated concurrently (parallelism via Redis or
  another queue provider):
  - **Character** — reference image generated (or reused from cache if the character already
    exists from a prior shot), validated by the **character gate** (embedding similarity check),
    then cached for reuse across the rest of the episode.
    ```json
    {
      "shot_id": "parent shot identifier",
      "character_id": "which character this reference belongs to",
      "image_uri": "storage location of the reference image",
      "seed": "generation seed, for reproducibility",
      "character_gate_score": "embedding-based consistency check result",
      "cached": "boolean, whether this reference was reused from an earlier shot"
    }
    ```
  - **Video** — image-to-video via the configured `video_provider`, validated by the **video
    gate**: cheap technical checks first (duration, corruption, motion), then a vision-model
    content check against the shot description, then character-consistency check against the
    cached reference.
    ```json
    {
      "shot_id": "parent shot identifier",
      "provider": "video generation provider used, e.g. kling, veo, runway_dev",
      "attempt_number": "retry attempt index",
      "video_uri": "storage location of the generated clip",
      "tier1_result": "pass or fail on technical checks: duration, corruption, motion",
      "tier2_score": "vision-model score for prompt and content match",
      "character_consistency_score": "embedding similarity to the cached reference image",
      "retry_count": "current retry count for this asset",
      "status": "pass, retry, or flagged"
    }
    ```
    Video gate detail: `Video and Scene JSON → Static check via computer vision (no model calls)
→ Content check → Character consistency check (if reference image present) → Success /
Failure`.
  - **Voice** — TTS on the exact dialogue line via `voice_provider`, validated by the **voice
    gate**: speech-to-text pass on the generated audio, diffed against the original dialogue text
    to guarantee verbatim delivery.
    ```json
    {
      "shot_id": "parent shot identifier",
      "provider": "voice generation provider used, e.g. elevenlabs",
      "voice_id": "specific voice or clone used",
      "audio_uri": "storage location of the generated audio",
      "source_text": "the dialogue_line this audio was generated from",
      "stt_transcript": "speech-to-text transcript of the generated audio",
      "verbatim_match": "boolean, whether stt_transcript matches source_text exactly",
      "retry_count": "current retry count for this asset",
      "status": "pass, retry, or flagged"
    }
    ```
    Voice gate detail: `Voice and Dialogue JSON → Speech-to-text conversion → Comparison to
dialogue in JSON → Pass? → Success / Failure`.

- **Output:** a video file, an audio file, and a validated character reference per shot.
- **On failure:** each asset retries independently up to `per_asset_retry_limit`. On exhaustion,
  proceeds with the best-scoring attempt (per `exit_strategy`), and the shot is flagged for review.

### 2.7 Shot review (optional human checkpoint)

Second, optional HITL checkpoint over generated video/audio per shot before they lock in for
assembly.

- **Input:** video and audio for each shot, gated by `shot_review`.
- **Process:** if enabled, a human inspects each shot's assets and can reject a _specific_ asset
  (character, video, or voice) rather than the whole shot.
- **Output:** approved assets per shot, or a targeted regeneration request.
- **On failure/looping:** a rejection routes back to per-shot generation, but only for the flagged
  asset — an approved video isn't re-rolled because the voice was wrong. If disabled, the stage is
  skipped and shots proceed automatically once their gates pass.

```json
{
  "shot_id": "parent shot identifier",
  "reviewed_by": "identifier of the reviewing user",
  "decision": "approve or reject",
  "rejected_asset": "one of: character, video, voice, or null if approved",
  "reviewed_at": "timestamp of the review"
}
```

### 2.8 Lip-sync gate

Merges validated video and audio per shot, and verifies the merge succeeded — mouth movement
actually matching the audio, not just each asset being individually correct.

- **Input:** per-shot video and audio.
- **Process:** lip-sync provider (`act_two` or `sync_so`) merges the two, a sync-confidence score
  is computed on the result.
- **Output:** a synced video clip per shot.
- **On failure:** retried up to `lipsync_retry_limit`; on exhaustion, proceeds with the
  best-scoring attempt, flagged for downstream review.

```json
{
  "shot_id": "parent shot identifier",
  "lipsync_provider": "provider used, e.g. act_two, sync_so",
  "attempt_number": "retry attempt index",
  "synced_video_uri": "storage location of the merged, synced clip",
  "sync_confidence_score": "confidence score of audio-to-mouth alignment",
  "retry_count": "current retry count for this stage",
  "status": "pass, retry, or flagged"
}
```

### 2.9 Assembly

Stitches all per-shot synced clips into the final deliverable.

- **Input:** all synced clips for the episode, in shot order.
- **Process:** FFmpeg concatenates the clips, normalizes codec/format/frame rate across shots
  (different providers can return different specs), trims/pads to hit `target_duration_sec`.
- **Output:** one assembled video file in the requested `output_format`/`aspect_ratio`.
- **On failure:** deterministic, no model involved — failures are environment/format issues, not
  quality issues, retried automatically without needing a quality gate.

```json
{
  "run_id": "parent run identifier",
  "video_uri": "storage location of the stitched final file",
  "shot_ids": "ordered list of all shot ids included, full lineage back to every shot",
  "duration_sec": "final total duration",
  "format": "output container format",
  "codec": "output video codec",
  "pipeline_version": "version of the pipeline that produced this artifact"
}
```

### 2.10 Full run-level config (all parameters, thresholds, toggles)

Content input:

```json
{
  "script_text": {
    "type": "string",
    "notes": "1-3 sentence idea, or full script"
  },
  "dialogue_lines": {
    "type": "string[]",
    "notes": "exact verbatim text per line, if not embedded in script"
  },
  "num_shots": {
    "type": "int, optional",
    "notes": "let the LLM decide if omitted"
  },
  "target_duration_sec": {
    "type": "int",
    "notes": "8-15 per shot, or per-episode total"
  },
  "aspect_ratio": { "type": "enum", "notes": "9:16, 16:9, 1:1" },
  "style_reference": {
    "type": "string or image, optional",
    "notes": "visual style/genre steer"
  },
  "character_reference": {
    "type": "image, optional",
    "notes": "skip auto-generation if a reference already exists"
  }
}
```

Retry and loop limits:

```json
{
  "revision_count_limit": { "type": "int", "notes": "script enhancer loop" },
  "tarantino_retry_count_limit": { "type": "int", "notes": "rewriter loop" },
  "shot_validation_retry_limit": { "type": "int", "notes": "" },
  "per_asset_retry_limit": {
    "type": "int",
    "notes": "character / video / voice generation each"
  },
  "lipsync_retry_limit": { "type": "int", "notes": "" },
  "exit_strategy": {
    "type": "enum",
    "notes": "best_scoring_attempt (recommended) vs last_attempt"
  }
}
```

Gate thresholds:

```json
{
  "tarantino_score_threshold": {
    "type": "float 0-1",
    "default": 0.7,
    "notes": "below this routes to rewriter/user"
  },
  "video_content_score_threshold": {
    "type": "float 0-1",
    "default": null,
    "notes": "Tier 2 prompt-adherence cutoff"
  },
  "character_consistency_threshold": {
    "type": "float 0-1",
    "default": null,
    "notes": "embedding similarity cutoff"
  },
  "character_consistency_borderline_band": {
    "type": "float range",
    "default": null,
    "notes": "width of the flag-for-human zone"
  },
  "lipsync_confidence_threshold": {
    "type": "float 0-1",
    "default": null,
    "notes": ""
  },
  "verbatim_match_required": {
    "type": "bool",
    "default": true,
    "notes": "should probably never be false given the requirement"
  }
}
```

Human-in-the-loop toggles:

```json
{
  "enable_script_enhancer": {
    "type": "bool",
    "default": "user answers per run",
    "notes": ""
  },
  "enable_auto_rewriter": {
    "type": "bool",
    "default": null,
    "notes": "if false, low Tarantino score always routes to user, never auto-loops"
  },
  "shot_review": {
    "type": "bool",
    "default": "off for quick drafts, on for client deliverables",
    "notes": ""
  },
  "final_review": {
    "type": "bool",
    "default": "off for quick drafts, on for client deliverables",
    "notes": ""
  }
}
```

## 3. Data shapes reference

The full per-stage schemas above (2.1–2.9) are the canonical shapes for `Run`, `ShotSpec`,
character/video/voice generation results, review records, lip-sync results, and the final
assembled output. Reuse these field names and types consistently across whatever part of the
system is being implemented in a given session — don't invent parallel schemas for the same
concept.

## 4. Config / secrets

- `FAL_KEY` — fal.ai API key (video, voice, and lip-sync generation).
- LLM provider key(s) for whichever models are used for script enhancement, evaluation, and shot
  planning.
- LangSmith key, if/when observability is wired in.
- Anything else added later goes here, not scattered across the code.

## 5. Non-negotiables

- The spoken line in the final output matches the source dialogue text **word-for-word** — this
  is a hard requirement, not a quality target. The voice gate (2.6) exists specifically to enforce
  it.
- Output video duration matches `target_duration_sec` / the per-shot duration spec.
- A run is driven end-to-end by the pipeline once triggered — no undocumented manual steps hidden
  outside the stages described in section 2.

## 6. Agent working notes

- This file describes the full intended system. Never delete, shrink, or "simplify" the pipeline
  description in section 2 to match whatever subset is currently implemented — track actual
  progress separately (e.g. a `## Progress` section below, or commit history), not by editing this
  spec down.
- Don't assume which stages to build or in what order — that's directed per session. Use this file
  to stay consistent with the target design (schemas, gate logic, provider choices) whatever is
  being worked on.
- If asked to build something that isn't described here, or that conflicts with section 2, flag
  the discrepancy rather than silently improvising or silently extending the spec.
