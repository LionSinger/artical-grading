"""把批改结果排版为 HTML，并用 Edge/Chrome 无头打印合并为 PDF。"""
from __future__ import annotations

import base64
import logging
import os
import subprocess
from pathlib import Path
from typing import List

import pymupdf
from jinja2 import Environment, FileSystemLoader, select_autoescape

from config import BASE_DIR, STATIC_DIR, TEMPLATES_DIR
from llm_service import TYPE_LABELS

logger = logging.getLogger(__name__)

_ENV = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)


def _find_browser() -> str:
    env = os.getenv("BROWSER_PATH")
    candidates: List[str] = []
    if env:
        candidates.append(env)
    candidates.extend(
        [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            "/usr/bin/google-chrome",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
        ]
    )
    for path in candidates:
        if path and Path(path).exists():
            return path
    raise RuntimeError("未找到可用的 Edge/Chrome 浏览器，无法生成 PDF")


def _print_pdf(browser: str, html_path: Path, pdf_path: Path, profile_dir: Path) -> None:
    if pdf_path.exists():
        pdf_path.unlink()
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=2000",
        f"--user-data-dir={profile_dir}",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120)
    if proc.returncode != 0 or not pdf_path.exists() or pdf_path.stat().st_size < 1000:
        err = proc.stderr.decode("utf-8", errors="ignore")[-800:]
        raise RuntimeError(f"浏览器打印 PDF 失败（{html_path.name}）：{err}")


def render_report_pdf(result: dict, job_dir: Path) -> Path:
    job_dir = Path(job_dir)
    html_dir = job_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)

    css = (STATIC_DIR / "pdf.css").read_text(encoding="utf-8")

    annotations = []
    for ann in result.get("annotations", []):
        item = dict(ann)
        item["type_name"] = TYPE_LABELS.get(item.get("type"), "批注")
        annotations.append(item)

    page_items = result.get("pages") or [{"page": 1, "annotated_path": result["annotated_path"]}]
    annotated_pages = []
    for idx, page_item in enumerate(page_items):
        annotated_path = Path(page_item["annotated_path"])
        image_b64 = base64.b64encode(annotated_path.read_bytes()).decode("ascii")
        page_anns = [
            ann
            for ann in annotations
            if any(int(s.get("page", 0)) == idx for s in (ann.get("spans") or []))
        ]
        if idx == 0:
            # 未定位的批注也列在首页图例中，保持单页时的全量展示
            page_anns += [ann for ann in annotations if not ann.get("spans")]
        count = len(page_anns)
        img_height = 132 if count <= 8 else (124 if count <= 12 else 112)
        annotated_pages.append(
            {
                "page_num": int(page_item.get("page", idx + 1)),
                "image_b64": image_b64,
                "annotations": page_anns,
                "img_height": img_height,
            }
        )

    context = dict(result)
    context.update(
        {
            "css": css,
            "annotations": annotations,
            "annotated_pages": annotated_pages,
            "page_count": len(page_items),
            "type_names": TYPE_LABELS,
        }
    )

    pages = [
        ("overview", "pdf_overview.html"),
        ("annotated", "pdf_annotated.html"),
        ("details", "pdf_details.html"),
    ]
    html_files = []
    for key, template_name in pages:
        html_text = _ENV.get_template(template_name).render(**context)
        html_path = html_dir / f"{key}.html"
        html_path.write_text(html_text, encoding="utf-8")
        html_files.append((key, html_path))

    browser = _find_browser()
    profile_dir = job_dir / "edge_profile"
    profile_dir.mkdir(exist_ok=True)
    part_paths: List[Path] = []
    for key, html_path in html_files:
        part_pdf = html_dir / f"{key}.pdf"
        _print_pdf(browser, html_path, part_pdf, profile_dir)
        part_paths.append(part_pdf)

    output_pdf = job_dir / "report.pdf"
    merged = pymupdf.open()
    try:
        page_ranges = []
        for key, part in zip([p[0] for p in html_files], part_paths):
            with pymupdf.open(str(part)) as doc:
                start = merged.page_count
                merged.insert_pdf(doc)
                page_ranges.append((key, start, merged.page_count))
        if merged.page_count == 0:
            raise RuntimeError("PDF 合并结果为空")
        _stamp_footers(merged, page_ranges)
        merged.save(str(output_pdf), garbage=4, deflate=True)
    finally:
        merged.close()
    return output_pdf


FOOTER_LEFT = "AI 辅助批改 · 请结合原文与批注明细复核 · 仅供教学参考"
FOOTER_LABELS = {
    "overview": "第 1 部分 · 总览",
    "annotated": "第 2 部分 · 原图旁批",
    "details": "第 3 部分 · 明细",
}


def _stamp_footers(doc, page_ranges) -> None:
    """在每页底部绘制页脚（HTML 侧 position:fixed 打印时会溢出产生空白页）。"""
    font = pymupdf.Font("china-s")
    fontsize = 7.5
    color = (0.580, 0.639, 0.722)
    line_color = (0.886, 0.910, 0.937)
    for key, start, end in page_ranges:
        label = FOOTER_LABELS.get(key, "")
        label_width = font.text_length(label, fontsize=fontsize)
        for idx in range(start, end):
            page = doc[idx]
            width, height = page.rect.width, page.rect.height
            landscape = width > height
            margin_x = 31.0 if landscape else 42.0
            baseline = height - (17.0 if landscape else 22.0)
            page.draw_line(
                (margin_x, baseline - 8.0),
                (width - margin_x, baseline - 8.0),
                color=line_color,
                width=0.4,
            )
            page.insert_text(
                (margin_x, baseline),
                FOOTER_LEFT,
                fontname="china-s",
                fontsize=fontsize,
                color=color,
            )
            if label:
                page.insert_text(
                    (width - margin_x - label_width, baseline),
                    label,
                    fontname="china-s",
                    fontsize=fontsize,
                    color=color,
                )
