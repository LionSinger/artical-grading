"""命令行入口：批改单页或多页作文图片并生成 PDF。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import BASE_DIR, DEFAULT_OUTPUT_PDF, SAMPLE_IMAGE
from pipeline import run_pipeline


def _progress(percent: int, step: str, message: str) -> None:
    print(f"[{percent:3d}%] {message}", flush=True)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="批改一页或多页手写作文图片并生成 PDF 报告")
    parser.add_argument(
        "--image",
        nargs="+",
        default=[str(SAMPLE_IMAGE)],
        help="作文图片路径（多页按顺序依次给出）",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PDF), help="输出 PDF 路径")
    parser.add_argument("--job-id", default="", help="可选任务 ID（用于复用 data/jobs 目录）")
    parser.add_argument("--no-cache", action="store_true", help="跳过 OCR 缓存")
    args = parser.parse_args()

    images = [Path(p) for p in args.image]
    for image in images:
        if not image.exists():
            print(f"图片不存在：{image}", file=sys.stderr)
            return 2
    result = run_pipeline(
        image_paths=images,
        output_pdf=Path(args.output),
        job_id=args.job_id or None,
        progress=_progress,
        use_cache=not args.no_cache,
    )
    print(json.dumps(
        {
            "title": result["title"],
            "score": f"{result['score']['total']}/{result['score']['max']}",
            "grade": result["score"]["grade"],
            "pages": result.get("page_count", 1),
            "annotations": len(result["annotations"]),
            "mode": result["mode"],
            "pdf_path": result["pdf_path"],
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
