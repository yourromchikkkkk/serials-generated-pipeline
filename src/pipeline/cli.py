"""Single CLI entry point for the pipeline. Commands are added here as stages are implemented."""

import argparse
import json
import sys
from pathlib import Path

from langgraph.types import Command

from pipeline.clients import minio_client
from pipeline.config import configure_langsmith
from pipeline.graph.base import build_graph
from pipeline.graph.state import Run
from pipeline.storage import save_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pipeline")
    parser.add_argument("--version", action="version", version="%(prog)s 0.1.0")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="Run the pipeline on a script idea")
    run_parser.add_argument("script", nargs="?", help="1-3 sentence idea, or full script text")
    run_parser.add_argument("--file", "-f", type=Path, help="Path to a file containing the script text")
    run_parser.add_argument(
        "--enhance-script",
        action="store_true",
        help="Enable the optional script enhancer stage (asks clarifying questions before proceeding)",
    )
    run_parser.add_argument(
        "--revision-limit",
        type=int,
        help="Max script enhancer rounds before proceeding with the latest version",
    )
    run_parser.add_argument(
        "--tarantino-threshold",
        type=float,
        help="Minimum Tarantino quality-gate score required to pass (0-1)",
    )
    run_parser.add_argument(
        "--tarantino-retry-limit",
        type=int,
        help="Max Tarantino evaluation rounds before shipping the best-scoring version",
    )
    run_parser.add_argument(
        "--enable-auto-rewriter",
        action="store_true",
        help="Auto-rewrite the script on a failed Tarantino gate instead of asking the user",
    )
    run_parser.add_argument(
        "--skip-tarantino-evaluation",
        action="store_true",
        help="Skip the Tarantino quality-gate stage entirely and proceed straight to shot-list generation",
    )
    run_parser.add_argument(
        "--per-asset-retry-limit",
        type=int,
        help="Max retries per character/video/voice asset before flagging it for review",
    )
    run_parser.add_argument(
        "--exit-strategy",
        choices=["best_scoring_attempt", "last_attempt"],
        help="Which attempt to keep once per_asset_retry_limit is exhausted (default: best_scoring_attempt)",
    )
    run_parser.add_argument(
        "--character-consistency-threshold",
        type=float,
        help="Embedding-similarity cutoff for the character gate and video character-consistency check (0-1)",
    )
    run_parser.add_argument(
        "--video-content-threshold",
        type=float,
        help="Vision-model prompt-adherence cutoff for the video content gate (0-1)",
    )
    run_parser.add_argument(
        "--shot-review",
        action="store_true",
        help="Enable the optional shot review stage (inspect generated video/audio per shot before assembly)",
    )
    run_parser.add_argument(
        "--lipsync-retry-limit",
        type=int,
        help="Max retries for the lip-sync gate per shot before flagging it for review",
    )
    run_parser.add_argument(
        "--lipsync-confidence-threshold",
        type=float,
        help="Sync-confidence cutoff for the lip-sync gate (0-1)",
    )

    mvp_parser = subparsers.add_parser(
        "mvp", help="v0: idea -> 8-30 s vertical video in one command (no Docker, no prompts)"
    )
    mvp_parser.add_argument("script", nargs="?", help="1-3 sentence idea; quoted lines are spoken verbatim")
    mvp_parser.add_argument("--file", "-f", type=Path, help="Path to a file containing the idea")
    mvp_parser.add_argument("--out-dir", type=Path, default=Path("runs"), help="Where run folders are written")
    mvp_parser.add_argument("--plan-only", action="store_true", help="Stop after the LLM plan (no paid media calls)")

    bench_parser = subparsers.add_parser(
        "bench", help="Compare video models on the same plan, voices and images (paid calls)"
    )
    bench_parser.add_argument("--ideas", type=Path, default=Path("bench/ideas.json"), help="Test set JSON")
    bench_parser.add_argument(
        "--models", help="Comma-separated fal video endpoints (default: Kling v4 vs Kling v1.6 standard)"
    )
    bench_parser.add_argument("--only", help="Comma-separated idea ids to run (default: all)")
    bench_parser.add_argument("--out-dir", type=Path, default=Path("bench/runs"), help="Where bench folders go")
    bench_parser.add_argument("--concurrency", type=int, default=6, help="Max concurrent video+lip-sync chains")

    return parser


def _run_mvp(args: argparse.Namespace) -> int:
    from pipeline.mvp.run import run_mvp

    try:
        run_dir = run_mvp(_read_script(args), out_root=args.out_dir, plan_only=args.plan_only)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(f"details: {args.out_dir}/<run_id>/run.json", file=sys.stderr)
        return 1
    final = run_dir / "final.mp4"
    print(final if final.exists() else run_dir / "run.json")
    return 0


def _run_bench(args: argparse.Namespace) -> int:
    from pipeline.mvp.bench import DEFAULT_MODELS, run_bench

    models = [m.strip() for m in args.models.split(",")] if args.models else list(DEFAULT_MODELS)
    only = {i.strip() for i in args.only.split(",")} if args.only else None
    bench_dir = run_bench(args.ideas, models, args.out_dir, args.concurrency, only)
    print(bench_dir / "summary.md")
    return 0


def _read_script(args: argparse.Namespace) -> str:
    if args.script and args.file:
        raise SystemExit("Provide either a script argument or --file, not both")
    if args.file:
        if not args.file.exists():
            raise SystemExit(f"File not found: {args.file}")
        return args.file.read_text()
    if args.script:
        return args.script
    raise SystemExit("Provide a script argument or --file")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "mvp":
        return _run_mvp(args)

    if args.command == "bench":
        return _run_bench(args)

    if args.command == "run":
        configure_langsmith()
        script_text = _read_script(args)
        parameters = {
            "enable_script_enhancer": args.enhance_script,
            "enable_auto_rewriter": args.enable_auto_rewriter,
            "enable_tarantino_evaluation": not args.skip_tarantino_evaluation,
            "shot_review": args.shot_review,
        }
        if args.revision_limit is not None:
            parameters["revision_count_limit"] = args.revision_limit
        if args.tarantino_threshold is not None:
            parameters["tarantino_score_threshold"] = args.tarantino_threshold
        if args.tarantino_retry_limit is not None:
            parameters["tarantino_retry_count_limit"] = args.tarantino_retry_limit
        if args.per_asset_retry_limit is not None:
            parameters["per_asset_retry_limit"] = args.per_asset_retry_limit
        if args.exit_strategy is not None:
            parameters["exit_strategy"] = args.exit_strategy
        if args.character_consistency_threshold is not None:
            parameters["character_consistency_threshold"] = args.character_consistency_threshold
        if args.video_content_threshold is not None:
            parameters["video_content_score_threshold"] = args.video_content_threshold
        if args.lipsync_retry_limit is not None:
            parameters["lipsync_retry_limit"] = args.lipsync_retry_limit
        if args.lipsync_confidence_threshold is not None:
            parameters["lipsync_confidence_threshold"] = args.lipsync_confidence_threshold
        run = Run(script_text=script_text, parameters=parameters)
        graph = build_graph()
        config = {
            "run_name": "pipeline_run",
            "tags": ["pipeline"],
            "metadata": {"run_id": run.run_id},
            "configurable": {"thread_id": run.run_id},
        }
        try:
            result = graph.invoke(run, config=config)
            while "__interrupt__" in result:
                payload = result["__interrupt__"][0].value
                print(f'payload in __interrupt case: {payload}')
                if "clarifying_questions" in payload:
                    print("\nThe script enhancer has some clarifying questions:")
                    answers = [input(f"{question}\n> ") for question in payload["clarifying_questions"]]
                    result = graph.invoke(Command(resume=answers), config=config)
                elif "shot_list" in payload:
                    print("\nProposed shot list:")
                    for i, shot in enumerate(payload["shot_list"]):
                        print(f"  [{i}] {shot['scene_description']} (camera: {shot['camera']}, {shot['duration_sec']}s)")
                        print(f"      dialogue: {shot['dialogue_line']!r}, characters: {shot['character_refs']}")
                    choice = input("Approve the shot list, or edit it? [approve/edit]\n> ").strip().lower()
                    approved_by = input("Approved by (name/id):\n> ").strip()
                    if choice == "approve":
                        resume = {"decision": "approve", "approved_by": approved_by}
                    else:
                        edits_raw = input(
                            "Enter the revised shot list as a JSON array of objects with "
                            "scene_description, camera, dialogue_line, duration_sec, character_refs:\n> "
                        )
                        resume = {"decision": "edit", "approved_by": approved_by, "edits": json.loads(edits_raw)}
                    result = graph.invoke(Command(resume=resume), config=config)
                elif "shot_id" in payload:
                    print(f"\nReviewing shot: {payload['scene_description']}")
                    for asset in ("character", "video", "voice"):
                        url = payload.get(f"{asset}_url")
                        if url:
                            print(f"  {asset}: {url}")
                    choice = input("Approve this shot, or reject an asset? [approve/reject]\n> ").strip().lower()
                    reviewed_by = input("Reviewed by (name/id):\n> ").strip()
                    if choice == "approve":
                        resume = {"decision": "approve", "reviewed_by": reviewed_by}
                    else:
                        rejected_asset = input("Which asset is rejected? [character/video/voice]\n> ").strip().lower()
                        resume = {"decision": "reject", "reviewed_by": reviewed_by, "rejected_asset": rejected_asset}
                    result = graph.invoke(Command(resume=resume), config=config)
                else:
                    if payload.get("retry_limit_reached"):
                        print("\nTarantino retry limit reached — the script still doesn't meet the quality bar.")
                    print(f"Tarantino gate score: {payload['score']}")
                    print(f"Feedback: {payload['feedback']}")
                    choice = input("Approve and proceed anyway, or revise the script? [approve/revise]\n> ").strip().lower()
                    if choice == "approve":
                        resume = {"decision": "approve"}
                    else:
                        revised_text = input("Enter the revised script text:\n> ")
                        resume = {"decision": "revise", "revised_text": revised_text}
                    result = graph.invoke(Command(resume=resume), config=config)
        except ValueError as exc:
            raise SystemExit(f"error: {exc}") from None
        run_result = Run.model_validate({k: v for k, v in result.items() if k != "__interrupt__"})
        save_run(run_result)
        print(json.dumps(result, indent=2, default=str))
        if run_result.assembly_result is not None:
            final_url = minio_client.presigned_url(run_result.assembly_result.video_uri, expires_minutes=6 * 24 * 60)
            print(f"\nFinal video: {final_url}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
