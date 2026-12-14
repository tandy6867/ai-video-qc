"""Command-line interface: ai-video-qc {mouth,transcribe,face,subtitles,chroma,report}."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__


def _print_json(obj) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def cmd_mouth(args) -> int:
    from .mouth import mouth_timeline, summarise

    samples = mouth_timeline(
        args.video,
        start_s=args.start,
        end_s=args.end,
        fps=args.fps,
        model_path=args.model,
    )
    if args.json:
        _print_json({"summary": summarise(samples),
                     "samples": [s.to_dict() for s in samples]})
    else:
        for s in samples:
            value = "noface" if s.openness is None else f"open={s.openness:.3f}"
            print(f"{s.t:6.2f} {value} {s.status}")
        print(json.dumps(summarise(samples), ensure_ascii=False))
    bad = [s for s in samples if s.status in ("closed", "noface", "noframe")]
    return 1 if (args.fail_on_closed and bad) else 0


def cmd_transcribe(args) -> int:
    from .transcribe import missing_numbers, similarity, transcribe

    result = transcribe(args.clip, language=args.language, model_size=args.model_size)
    out = result.to_dict()
    if args.expect:
        out["similarity"] = similarity(args.expect, result.text)
        out["missing_numbers"] = missing_numbers(args.expect, result.text)
    _print_json(out)
    if args.expect and out["missing_numbers"]:
        return 1
    return 0


def cmd_face(args) -> int:
    from .face import compare_videos

    result = compare_videos(args.video_a, args.t_a, args.video_b, args.t_b)
    _print_json(result)
    return 1 if result["verdict"] == "different" else 0


def cmd_subtitles(args) -> int:
    from pathlib import Path

    from .subtitles import check_cues, fix_cues, parse_srt, render_srt

    cues = parse_srt(Path(args.srt).read_text(encoding="utf-8-sig"))
    problems = check_cues(cues)
    out = {"file": args.srt, "cues": len(cues), "problems": problems,
           "ok": not problems}
    if args.fix:
        Path(args.fix).write_text(render_srt(fix_cues(cues, guard=args.guard)),
                                  encoding="utf-8")
        out["fixed_file"] = args.fix
    _print_json(out)
    return 0 if not problems else 1


def cmd_chroma(args) -> int:
    from .chroma import check_image

    bbox = None
    if args.bbox:
        bbox = tuple(int(v) for v in args.bbox.split(","))
        if len(bbox) != 4:
            raise SystemExit("--bbox must be x,y,w,h")
    result = check_image(args.image, bbox=bbox)
    _print_json(result)
    return 1 if result["verdict"] in ("damaged", "no_alpha_channel", "empty") else 0


def cmd_report(args) -> int:
    """One JSON report: mouth timeline summary + optional transcript check."""
    from .mouth import mouth_timeline, summarise

    samples = mouth_timeline(args.video, start_s=args.start, end_s=args.end,
                             fps=args.fps, model_path=args.model)
    report: dict = {"video": args.video, "mouth": summarise(samples)}
    if args.expect:
        from .transcribe import missing_numbers, similarity, transcribe

        heard = transcribe(args.video, language=args.language,
                           model_size=args.model_size)
        report["transcript"] = heard.to_dict()
        report["similarity"] = similarity(args.expect, heard.text)
        report["missing_numbers"] = missing_numbers(args.expect, heard.text)
    _print_json(report)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-video-qc",
        description="CPU-only quality checks for AI-generated talking-head videos: "
                    "mouth movement, narration words, same-face across shots.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("mouth", help="mouth-openness timeline (lip-sync check)")
    p.add_argument("video")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--fps", type=float, default=5.0, help="samples per second")
    p.add_argument("--model", default=None, help="path to face_landmarker.task")
    p.add_argument("--json", action="store_true")
    p.add_argument("--fail-on-closed", action="store_true",
                   help="exit 1 if any sampled frame is closed/noface")
    p.set_defaults(func=cmd_mouth)

    p = sub.add_parser("transcribe", help="transcribe narration and check the words")
    p.add_argument("clip")
    p.add_argument("--language", default=None, help="e.g. id, zh, en")
    p.add_argument("--model-size", default="base",
                   help="whisper size; base or larger when numbers matter")
    p.add_argument("--expect", default=None, help="script text to compare against")
    p.set_defaults(func=cmd_transcribe)

    p = sub.add_parser("face", help="same-person check between two shots")
    p.add_argument("video_a")
    p.add_argument("t_a", type=float, help="timestamp in video A (seconds)")
    p.add_argument("video_b")
    p.add_argument("t_b", type=float, help="timestamp in video B (seconds)")
    p.set_defaults(func=cmd_face)

    p = sub.add_parser("subtitles", help="subtitle boundary check (shared endpoints)")
    p.add_argument("srt")
    p.add_argument("--fix", default=None, help="write a fixed SRT to this path")
    p.add_argument("--guard", type=float, default=0.02,
                   help="seconds to pull touching cue ends back (default 0.02)")
    p.set_defaults(func=cmd_subtitles)

    p = sub.add_parser("chroma", help="chroma-key alpha check inside the subject")
    p.add_argument("image", help="keyed still with alpha channel (PNG/WebP)")
    p.add_argument("--bbox", default=None, help="subject box x,y,w,h (default: auto)")
    p.set_defaults(func=cmd_chroma)

    p = sub.add_parser("report", help="combined JSON quality report")
    p.add_argument("video")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--model", default=None)
    p.add_argument("--language", default=None)
    p.add_argument("--model-size", default="base")
    p.add_argument("--expect", default=None)
    p.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
