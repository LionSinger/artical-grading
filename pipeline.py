"""批改主流程：OCR → 校对 → 批改 → 坐标定位 → 留痕 → PDF。

支持单页或多页作文图片（按传入顺序视为第 1..N 页）。
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Callable, List, Optional

from annotate import (
    build_paragraphs,
    inline_marked_paragraphs,
    locate_annotations,
    render_annotated_image,
)
from config import DATA_DIR, JOBS_DIR
from llm_service import LLMError, fallback_grade, grade_essay, transcribe_lines
from ocr_service import run_ocr
from pdf_report import render_report_pdf

logger = logging.getLogger(__name__)

ProgressFn = Optional[Callable[[int, str, str], None]]


def _emit(cb: ProgressFn, percent: int, step: str, message: str) -> None:
    if cb:
        try:
            cb(percent, step, message)
        except Exception:
            logger.exception("progress callback failed")


def _unique_job_dir(job_id: str) -> Path:
    path = JOBS_DIR / job_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def _normalize_paths(image_paths) -> List[Path]:
    if isinstance(image_paths, (str, Path)):
        return [Path(image_paths)]
    paths = [Path(p) for p in image_paths]
    if not paths:
        raise RuntimeError("请至少提供一张作文图片")
    return paths


def _merge_pages(page_ocrs: List[dict]) -> tuple[List[dict], List[dict]]:
    """把各页 OCR 行合并为全文连续编号的行列表，并记录页归属与逐页字格宽度。"""
    merged: List[dict] = []
    meta: List[dict] = []
    next_id = 1
    for page_idx, ocr in enumerate(page_ocrs):
        char_w = float(ocr.get("char_w") or 20.0)
        page_lines = sorted(ocr["lines"], key=lambda x: x["id"])
        meta.append({"page": page_idx, "char_w": char_w, "line_count": len(page_lines)})
        prev_column = None
        for local_i, line in enumerate(page_lines):
            item = dict(line)
            item["id"] = next_id
            next_id += 1
            item["page"] = page_idx
            item["char_w"] = char_w
            indent = float(line.get("indent") or 0.0)
            column = int(line.get("column", 0))
            item["is_column_start"] = local_i > 0 and prev_column is not None and column != prev_column
            prev_column = column
            if page_idx == 0:
                item["is_title"] = local_i == 0
                item["is_para_start"] = local_i == 1 or (local_i > 1 and indent > char_w * 1.2)
            else:
                # 后续页：无首行标题概念，首行是否新段由缩进判断（无缩进则视为上一页续段）
                item["is_title"] = False
                item["is_para_start"] = indent > char_w * 1.2
            merged.append(item)
    return merged, meta


def run_pipeline(
    image_paths,
    output_pdf: Path,
    job_id: Optional[str] = None,
    progress: ProgressFn = None,
    use_cache: bool = True,
) -> dict:
    start_ts = time.time()
    sources = _normalize_paths(image_paths)
    for src in sources:
        if not src.is_file():
            raise RuntimeError(f"图片不存在：{src}")
    output_pdf = Path(output_pdf).resolve()
    job_id = job_id or uuid.uuid4().hex[:10]
    job_dir = _unique_job_dir(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)

    pages_dir = job_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    page_inputs: List[Path] = []
    for idx, src in enumerate(sources, 1):
        dest = pages_dir / f"page_{idx:02d}{src.suffix.lower()}"
        if src.resolve() != dest.resolve():
            shutil.copyfile(src, dest)
        page_inputs.append(dest)

    page_count = len(page_inputs)
    page_ocrs: List[dict] = []
    for idx, page_path in enumerate(page_inputs):
        base_pct = 4 + int(20 * idx / page_count)
        if page_count > 1:
            _emit(progress, base_pct, "ocr", f"正在识别第 {idx + 1}/{page_count} 页手写文字与坐标…")
        else:
            _emit(progress, 4, "ocr", "正在识别手写文字与逐字坐标…")
        page_ocrs.append(run_ocr(page_path, use_cache=use_cache))

    lines, page_meta = _merge_pages(page_ocrs)
    (job_dir / "ocr.json").write_text(
        json.dumps({"pages": page_ocrs}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    _emit(progress, 26, "transcribe", "正在对照原图逐行校正 OCR…")
    llm_notice = ""
    mode = "llm"
    trans_title = lines[0]["text"] if lines else ""
    corrected = {line["id"]: line["text"] for line in lines}
    try:
        trans_title, corrected = transcribe_lines(page_inputs, lines)
    except Exception as exc:
        logger.warning("OCR 校对失败，使用原始 OCR 文本: %s", exc)
        llm_notice = "逐行校对服务暂不可用，原文展示为 OCR 初识别结果。"
        mode = "fallback"

    for line in lines:
        line["corrected_text"] = corrected.get(line["id"], line["text"])
    paragraphs, _ = build_paragraphs(lines, corrected)
    if not paragraphs:
        raise RuntimeError("未能从图片中提取到作文正文")

    _emit(progress, 45, "grade", "正在按高考作文标准评分并生成批注…")
    try:
        grade = grade_essay(trans_title, paragraphs)
    except Exception as exc:
        logger.warning("LLM 批改失败，使用本地兜底评分: %s", exc)
        grade = fallback_grade(trans_title, paragraphs)
        mode = "fallback"
        llm_notice = (llm_notice + " " if llm_notice else "") + "AI 批改服务暂时不可用，当前展示为本地规则初评。"

    title = (grade.get("title") or trans_title or "未命名作文").strip()
    grade["title"] = title

    _emit(progress, 75, "locate", "正在把批注定位到原文字格坐标…")
    default_char_w = page_meta[0]["char_w"] if page_meta else 20.0
    annotations = locate_annotations(paragraphs, grade.get("annotations", []), lines, default_char_w)
    grade["annotations"] = annotations
    marked_paragraphs = inline_marked_paragraphs(paragraphs, annotations)

    total_chars = len(re.sub(r"\s+", "", "".join(paragraphs)))
    stats = {
        "chars": total_chars,
        "paragraphs": len(paragraphs),
        "pages": page_count,
        "annotations": len(annotations),
        "issues": sum(1 for a in annotations if a.get("type") != "good"),
        "good": sum(1 for a in annotations if a.get("type") == "good"),
        "located": sum(1 for a in annotations if a.get("located")),
    }

    _emit(progress, 85, "annotate", "正在生成原图批注留痕…")
    pages_result: List[dict] = []
    for idx, (page_path, page_ocr) in enumerate(zip(page_inputs, page_ocrs)):
        annotated_path = job_dir / f"annotated_{idx + 1:02d}.png"
        render_annotated_image(page_path, annotations, annotated_path, page=idx)
        pages_result.append(
            {
                "page": idx + 1,
                "image_path": str(page_path),
                "annotated_path": str(annotated_path),
                "image_size": page_ocr.get("image_size", []),
                "line_count": len(page_ocr.get("lines", [])),
                "annotated_url": f"/media/{job_id}/annotated/{idx + 1}",
                "original_url": f"/media/{job_id}/input/{idx + 1}",
            }
        )
    # 兼容旧字段：首页留痕图同时保存为 annotated.png
    compat_annotated = job_dir / "annotated.png"
    shutil.copyfile(pages_result[0]["annotated_path"], compat_annotated)

    _emit(progress, 92, "pdf", "正在排版批改报告 PDF…")
    image_names = [p.name for p in sources]
    image_name = image_names[0] if page_count == 1 else f"{image_names[0]} 等 {page_count} 页"
    result = {
        "job_id": job_id,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "date": time.strftime("%Y-%m-%d"),
        "image_name": image_name,
        "image_names": image_names,
        "image_path": pages_result[0]["image_path"],
        "annotated_path": str(compat_annotated),
        "page_count": page_count,
        "pages": pages_result,
        "title": title,
        "score": grade["score"],
        "overall_comment": grade["overall_comment"],
        "strengths": grade.get("strengths", []),
        "improvements": grade.get("improvements", []),
        "next_steps": grade.get("next_steps", []),
        "revised_excerpt": grade.get("revised_excerpt", ""),
        "paragraphs": paragraphs,
        "marked_paragraphs": marked_paragraphs,
        "annotations": annotations,
        "stats": stats,
        "mode": mode,
        "llm_notice": llm_notice.strip(),
        "model": __import__("config").LLM_MODEL,
        "ocr": {
            "engines": page_ocrs[0].get("engines", {}),
            "lines": [
                {
                    "id": line["id"],
                    "page": line.get("page", 0),
                    "text": line["text"],
                    "corrected_text": line.get("corrected_text", line["text"]),
                    "box": line["box"],
                }
                for line in lines
            ],
        },
        "elapsed": round(time.time() - start_ts, 1),
    }

    rendered_pdf = render_report_pdf(result, job_dir)
    result["pdf_url"] = f"/download/{job_id}"
    result["image_url"] = f"/media/{job_id}/annotated/1"
    result["original_url"] = f"/media/{job_id}/input/1"
    result["annotated_urls"] = [p["annotated_url"] for p in pages_result]
    result["original_urls"] = [p["original_url"] for p in pages_result]
    result["pdf_filename"] = "批改结果.pdf"

    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rendered_pdf, output_pdf)
    result["pdf_path"] = str(output_pdf)
    result["job_pdf_path"] = str(rendered_pdf)

    (job_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    _emit(progress, 100, "done", "批改完成")
    return result
