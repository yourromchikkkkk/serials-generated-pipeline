"""Video-model benchmark for the v0 pipeline.

For every idea in the test set, everything upstream of the video model is generated ONCE and
shared: the plan, the STT-verified voices and the character images. Then each video model under
test gets the exact same images, motion prompts and audio, and runs video -> lip-sync -> assembly
-> final STT check. Differences between variants are therefore attributable to the video model,
not to a different plan, seed or voice take.

Cost is computed from the billable units each step already logs, priced with fal.ai's live
pricing API at bench start (so the numbers match what the account is billed, not a stale table).

Outputs, under `bench/runs/<bench_id>/`:
- `<idea>/shared/` plan, voices, images, `shared.json`
- `<idea>/<model_slug>/` per-shot clips, `final.mp4`, `variant.json`
- `results.csv`  one row per paid call: idea, variant, step, shot, model, units, wall time, cost
- `summary.md`   per-model table: cost, latency, failure rate, verbatim and duration pass rates
- `review.html` + `key.json`  blind side-by-side page for human rating (variants shown as A/B/...)
"""

import csv
import json
import random
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from pipeline.clients import fal_client
from pipeline.config import get_settings
from pipeline.mvp.plan import build_plan
from pipeline.mvp.run import Recorder, _log, character_images, render, verified_voices

DEFAULT_MODELS = ("kling/v4/image-to-video", "fal-ai/kling-video/v1.6/standard/image-to-video")
# flux "portrait_16_9" preset is 576x1024; fal bills flux per megapixel.
FLUX_PORTRAIT_MP = 576 * 1024 / 1_000_000
# OpenAI list price for gpt-4o-mini-transcribe (not billed through fal). The plan LLM call is a
# fraction of a cent and is not priced.
OPENAI_STT_PER_MIN = 0.003


def _slug(model: str) -> str:
    return model.replace("fal-ai/", "").replace("/image-to-video", "").replace("/", "_")


def fetch_prices(models: list[str]) -> dict[str, dict]:
    """endpoint_id -> {unit_price, unit} from fal.ai's pricing API."""
    prices = {}
    for model in dict.fromkeys(models):
        request = urllib.request.Request(
            f"https://api.fal.ai/v1/models/pricing?endpoint_id={model}",
            headers={"Authorization": f"Key {get_settings().fal_key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                entries = json.load(response).get("prices", [])
            if entries:
                prices[model] = {"unit_price": entries[0]["unit_price"], "unit": entries[0]["unit"]}
        except Exception as exc:  # pricing is reporting only; never block the bench on it
            _log(f"pricing lookup failed for {model}: {exc}")
    return prices


def step_cost(step: dict, prices: dict[str, dict]) -> float | None:
    if step["step"] in ("stt", "stt_final"):
        return round(step["units"].get("audio_s", 0) / 60 * OPENAI_STT_PER_MIN, 5)
    if step["step"] == "plan":
        return 0.0
    price = prices.get(step["model"])
    if price is None:
        return None
    units, unit = step["units"], price["unit"]
    if unit == "seconds":
        quantity = units.get("video_s", units.get("audio_s"))
    elif unit == "minutes":
        quantity = units.get("audio_s", units.get("video_s", 0)) / 60
    elif unit == "megapixels":
        quantity = units.get("images", 1) * FLUX_PORTRAIT_MP
    elif unit == "1000 characters":
        quantity = units.get("characters", 0) / 1000
    else:
        quantity = None
    return None if quantity is None else round(quantity * price["unit_price"], 4)


def _load_ideas(path: Path, only: set[str] | None = None) -> list[dict]:
    ideas = [i for i in json.loads(path.read_text()) if not only or i["id"] in only]
    if not ideas:
        raise ValueError(f"no ideas in {path} match {sorted(only or [])}")
    root = path.resolve().parent.parent
    for idea in ideas:
        if "file" in idea:
            idea["text"] = (root / idea["file"]).read_text()
    return ideas


def _shared(idea: dict, idea_dir: Path, models: list[str]) -> dict:
    """Plan + verified voices + character images, generated once per idea."""
    shared_dir = idea_dir / "shared"
    shared_dir.mkdir(parents=True)
    rec = Recorder()
    out: dict = {"idea": idea["id"], "input": idea["text"]}
    try:
        with rec.step("plan", get_settings().mvp_llm_model):
            plan, mode = build_plan(idea["text"])
        out["plan"] = {"mode": mode, **plan.model_dump()}
        # Strictest clip limit across the models, so every variant can render the same voices.
        max_clip = min(fal_client.max_video_duration(m) for m in models)
        out["voices"] = verified_voices(rec, shared_dir, plan, max_clip)
        out["images"] = character_images(rec, shared_dir, plan)
        out["plan_obj"] = plan
        out["ok"] = True
    except Exception as exc:
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"[:1000]
        _log(f"[{idea['id']}] shared stage failed: {out['error']}")
    out["steps"] = rec.steps
    (shared_dir / "shared.json").write_text(
        json.dumps({k: v for k, v in out.items() if k != "plan_obj"}, indent=2, ensure_ascii=False)
    )
    return out


def _variant(idea_id: str, shared: dict, idea_dir: Path, model: str, gate: threading.Semaphore) -> dict:
    """One video model on the shared inputs: video -> lip-sync per shot, assembly, final STT."""
    variant_dir = idea_dir / _slug(model)
    variant_dir.mkdir(parents=True)
    plan = shared["plan_obj"]
    shared_dir = idea_dir / "shared"
    # Absolute audio paths so the padding step reads the shared, already-verified takes.
    voices = [{**v, "audio_path": str((shared_dir / v["audio_path"]).resolve())} for v in shared["voices"]]
    rec = Recorder()
    result: dict = {"idea": idea_id, "model": model}
    started = time.monotonic()
    try:
        output = render(rec, variant_dir, plan, voices, shared["images"], video_model=model, limit=gate)
        result.update(output, ok=True, video=str(variant_dir / output["video"]))
    except Exception as exc:
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}"[:1000])
        _log(f"[{idea_id}] {_slug(model)} failed: {result['error']}")
    result["wall_time_s"] = round(time.monotonic() - started, 2)
    result["steps"] = rec.steps
    (variant_dir / "variant.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


def _fmt(value, spec: str = ".2f", prefix: str = "") -> str:
    return "n/a" if value is None else f"{prefix}{value:{spec}}"


def _write_reports(bench_dir: Path, ideas: list[dict], shared: dict, variants: list[dict], models: list[str], prices: dict) -> None:
    rows = []
    for idea_id, s in shared.items():
        for step in s["steps"]:
            rows.append({"idea": idea_id, "variant": "shared", **step})
    for v in variants:
        for step in v["steps"]:
            rows.append({"idea": v["idea"], "variant": _slug(v["model"]), **step})
    for row in rows:
        row["cost_usd"] = step_cost(row, prices)
    with (bench_dir / "results.csv").open("w", newline="") as fh:
        fields = ["idea", "variant", "step", "shot", "model", "units", "wall_time_s", "ok", "cost_usd", "error"]
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "units": json.dumps(row["units"])})

    lines = [f"# Video model benchmark `{bench_dir.name}`", ""]
    lines += ["Same plan, same verified voices, same character images per idea; only the video model varies.", ""]
    lines += ["## Prices used (fal.ai pricing API, fetched at bench start)", "", "| endpoint | price |", "|---|---|"]
    lines += [f"| `{m}` | ${p['unit_price']} / {p['unit']} |" for m, p in prices.items()]
    lines += [f"| `{get_settings().mvp_stt_model}` | ${OPENAI_STT_PER_MIN} / minute (OpenAI list price) |", ""]

    lines += ["## Per video model", ""]
    lines += [
        "| model | finished | final verbatim | duration 8-30 s | variant cost (video + lip-sync) | $ per output second "
        "| video p50 / p90 per clip | lip-sync p50 per clip | variant wall time p50 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model in models:
        vs = [v for v in variants if v["model"] == model]
        ok = [v for v in vs if v.get("ok")]
        cost = [sum(step_cost(s, prices) or 0 for s in v["steps"]) for v in vs]
        out_s = sum(v.get("duration_s", 0) for v in ok)
        video_t = [s["wall_time_s"] for v in vs for s in v["steps"] if s["step"] == "video" and s.get("ok")]
        lip_t = [s["wall_time_s"] for v in vs for s in v["steps"] if s["step"] == "lipsync" and s.get("ok")]
        lines.append(
            f"| `{model}` | {len(ok)}/{len(vs)} | {sum(v['final_verbatim_match'] for v in ok)}/{len(ok)} "
            f"| {sum(v['duration_in_range'] for v in ok)}/{len(ok)} | ${sum(cost):.2f} total, ${sum(cost) / max(len(vs), 1):.2f} avg "
            f"| {_fmt(sum(cost) / out_s if out_s else None, '.3f', '$')} "
            f"| {_fmt(_pct(video_t, .5), '.0f')} s / {_fmt(_pct(video_t, .9), '.0f')} s "
            f"| {_fmt(_pct(lip_t, .5), '.0f')} s | {_fmt(_pct([v['wall_time_s'] for v in vs], .5), '.0f')} s |"
        )

    lines += ["", "## Per idea", ""]
    lines += ["| idea | shared cost (plan, TTS, STT, images) | " + " | ".join(f"`{_slug(m)}`" for m in models) + " |"]
    lines += ["|---" * (len(models) + 2) + "|"]
    for idea in ideas:
        s = shared[idea["id"]]
        cells = []
        for model in models:
            v = next((v for v in variants if v["idea"] == idea["id"] and v["model"] == model), None)
            if v is None:
                cells.append("skipped (shared stage failed)")
            elif not v.get("ok"):
                cells.append(f"FAILED: {escape(v['error'][:80])}")
            else:
                c = sum(step_cost(st, prices) or 0 for st in v["steps"])
                cells.append(
                    f"${c:.2f}, {v['duration_s']:.1f} s, {v['wall_time_s']:.0f} s wall, "
                    f"verbatim {'OK' if v['final_verbatim_match'] else 'MISMATCH ' + v['final_diff']}"
                )
        shared_cost = sum(step_cost(st, prices) or 0 for st in s["steps"])
        status = f"${shared_cost:.2f}" if s.get("ok") else f"FAILED: {escape(s['error'][:80])}"
        lines.append(f"| {idea['id']} | {status} | " + " | ".join(cells) + " |")
    lines += ["", "Quality is not scored here: open `review.html` and rate blind (variant names are in `key.json`)."]
    (bench_dir / "summary.md").write_text("\n".join(lines) + "\n")
    _write_review(bench_dir, ideas, variants)


def _write_review(bench_dir: Path, ideas: list[dict], variants: list[dict]) -> None:
    """Blind A/B page: variant order is shuffled per idea, the mapping goes to key.json."""
    rng = random.Random(bench_dir.name)
    key, sections = {}, []
    criteria = ["motion", "identity", "lip-sync", "overall"]
    for idea in ideas:
        done = [v for v in variants if v["idea"] == idea["id"] and v.get("ok")]
        if not done:
            continue
        rng.shuffle(done)
        key[idea["id"]] = {}
        cards = []
        for letter, v in zip("ABCDEFGH", done):
            key[idea["id"]][letter] = v["model"]
            rel = Path(v["video"]).resolve().relative_to(bench_dir.resolve())
            radios = "".join(
                f'<div class="crit"><span>{c}</span>'
                + "".join(
                    f'<label><input type="radio" name="{idea["id"]}|{letter}|{c}" value="{n}">{n}</label>'
                    for n in range(1, 6)
                )
                + "</div>"
                for c in criteria
            )
            cards.append(f'<div class="card"><h3>{letter}</h3><video src="{escape(str(rel))}" controls playsinline></video>{radios}</div>')
        sections.append(
            f'<section><h2>{escape(idea["id"])}</h2><p class="why">{escape(idea.get("why", ""))}</p>'
            f'<div class="row">{"".join(cards)}</div></section>'
        )
    (bench_dir / "key.json").write_text(json.dumps(key, indent=2))
    (bench_dir / "review.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Blind video review</title>
<style>
:root{{--bg:#fafafa;--fg:#1b1b1b;--card:#fff;--line:#ddd;--muted:#666}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141414;--fg:#eee;--card:#1e1e1e;--line:#333;--muted:#999}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif;margin:0 auto;padding:16px;max-width:1200px}}
.row{{display:flex;gap:16px;flex-wrap:wrap}} .card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;flex:1 1 280px;max-width:360px}}
video{{width:100%;aspect-ratio:9/16;background:#000;border-radius:4px}} .crit{{display:flex;gap:6px;align-items:center;margin-top:6px}}
.crit span{{width:70px;color:var(--muted)}} .why{{color:var(--muted)}} button{{margin:24px 0;padding:10px 16px;font-size:15px}}
</style></head><body>
<h1>Blind video review</h1><p class="why">Rate 1-5. Same images, audio and prompts within each idea; only the video model differs. Model names are in key.json; don't open it until you're done.</p>
{''.join(sections)}
<button id="save">Download ratings.json</button>
<script>
document.getElementById('save').onclick = () => {{
  const out = {{}};
  document.querySelectorAll('input[type=radio]:checked').forEach(r => {{
    const [idea, letter, crit] = r.name.split('|');
    ((out[idea] ??= {{}})[letter] ??= {{}})[crit] = Number(r.value);
  }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], {{type: 'application/json'}}));
  a.download = 'ratings.json'; a.click();
}};
</script></body></html>
""")


def run_bench(
    ideas_path: Path, models: list[str], out_root: Path, concurrency: int, only: set[str] | None = None
) -> Path:
    ideas = _load_ideas(ideas_path, only)
    bench_id = f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    bench_dir = out_root / bench_id
    bench_dir.mkdir(parents=True)
    settings = get_settings()
    prices = fetch_prices(
        [*models, settings.fal_lipsync_model, settings.fal_character_model, settings.fal_voice_model]
    )
    _log(f"bench {bench_id}: {len(ideas)} idea(s) x {len(models)} video model(s) -> {bench_dir}")
    for model, price in prices.items():
        _log(f"  price {model}: ${price['unit_price']} / {price['unit']}")
    gate = threading.Semaphore(concurrency)  # caps concurrent video+lip-sync chains across the bench
    started = time.monotonic()

    def per_idea(idea: dict) -> tuple[dict, list[dict]]:
        idea_dir = bench_dir / idea["id"]
        s = _shared(idea, idea_dir, models)
        if not s["ok"]:
            return s, []
        with ThreadPoolExecutor(max_workers=len(models)) as pool:
            return s, list(pool.map(lambda m: _variant(idea["id"], s, idea_dir, m, gate), models))

    with ThreadPoolExecutor(max_workers=len(ideas)) as pool:
        results = list(pool.map(per_idea, ideas))
    shared = {idea["id"]: s for idea, (s, _) in zip(ideas, results)}
    variants = [v for _, vs in results for v in vs]
    _write_reports(bench_dir, ideas, shared, variants, models, prices)
    (bench_dir / "bench.json").write_text(json.dumps({
        "bench_id": bench_id,
        "models": models,
        "ideas": [{k: v for k, v in i.items() if k != "text"} for i in ideas],
        "prices": prices,
        "wall_time_s": round(time.monotonic() - started, 2),
        "fixed_models": {
            "llm": settings.mvp_llm_model, "stt": settings.mvp_stt_model, "image": settings.fal_character_model,
            "voice": settings.fal_voice_model, "lipsync": settings.fal_lipsync_model,
        },
    }, indent=2))
    _log(f"bench done in {time.monotonic() - started:.0f}s -> {bench_dir / 'summary.md'}")
    return bench_dir
