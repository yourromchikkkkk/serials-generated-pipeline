# Video model benchmark: Kling v4 vs Kling v1.6 standard

Bench `20261207-122541` · 3 ideas × 2 video models · about $8.30 total · decision: **keep Kling v1.6
standard as the default.**

## Method

- For each idea, the plan, the STT-verified voices and the character images were generated
  **once** and shared. Each video model got the same images, motion prompts and audio, then ran
  the same lip-sync (`fal-ai/sync-lipsync`), assembly and final speech-to-text check. Only the video
  model differs.
- Costs come from fal.ai's pricing API at run time, applied to the billable units each call logs.
  Latency is per call, measured around the provider request.
- Quality: blind side-by-side review (`review.html`), A/B order shuffled per idea, rated 1–5 on
  motion, identity, lip-sync and overall by one rater, unblinded with `key.json` afterwards.
- Test set (`bench/ideas.json`): **elevator** (2 speakers, short quoted lines), **odysseus** (4 shots,
  period costume, night exterior), **barista** (one-sentence idea, LLM writes the lines).

## Results

| | Kling v4 | Kling v1.6 standard |
|---|---|---|
| finished / final verbatim / duration 8–30 s | 3/3 / 3/3 / 3/3 | 3/3 / 3/3 / 3/3 |
| price | $0.157 / s | $0.056 / s |
| cost per video (video + lip-sync) | $1.89 | $0.86 |
| cost per output second | $0.199 | $0.090 |
| video latency per clip, p50 / p90 | 263 s / 300 s | 171 s / 186 s |
| motion (mean 1–5) | 3.7 | 3.7 |
| identity | 3.7 | **4.7** |
| lip-sync | 3.0 | **3.3** |
| overall | 3.0 | **3.3** |
| ideas won (overall) | 1 (elevator) | 2 (odysseus, barista) |

Per idea, overall: elevator v4 4 vs v1.6 3 · odysseus v4 3 vs v1.6 4 · barista v4 2 vs v1.6 3.

## Decision

Kling v4 costs 2.2× as much per second and is 1.5× slower per clip, and it was not rated better:
equal on motion, lower on identity, lip-sync and overall. With quality indistinguishable or worse,
cost decides. **Kling v1.6 standard stays the default**; v4 remains supported (`FAL_VIDEO_MODEL`) so
it can be re-tested.

## What else the ratings say

- **Lip-sync is the weakest step for both models** (3.0–3.3). It runs after the video model and is
  shared, so swapping video models can't fix it. The next experiment should change the lip-sync
  approach, e.g. a one-call talking-avatar model (image + audio → talking clip) against the current
  video + lip-sync chain.
- **v4's identity drifted on barista** (rated 2): the character's face changed from the reference.
  An automatic face-similarity check against the reference image would have caught this without a
  human.
- **Motion was low for both on elevator** (2/5), so it's a shared cause, most likely the motion
  prompt ("talks to the camera with subtle natural motion"), not the model. That's a prompt
  variant to benchmark, not a model change.

## Limits

3 ideas, one run each, one rater: enough to be sure about cost and latency, not enough to be sure
about a 0.3-point quality difference. The decision doesn't depend on it: v4 would have to be
clearly *better* to justify 2.2× the cost, and it wasn't. To be confident about quality: 6–8 ideas,
2–3 runs each, at least 2 raters, pairwise preference.
