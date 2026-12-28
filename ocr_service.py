"""双引擎 OCR：RapidOCR + PaddleOCR，输出逐行文字与坐标。"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

from config import CACHE_DIR, MAX_IMAGE_SIDE, OCR_CACHE_VERSION

logger = logging.getLogger(__name__)

_INIT_LOCK = threading.Lock()
_ENGINES: Dict[str, object] = {}

_NOISE_PATTERNS = [
    re.compile(r"请在各题目的答题区域"),
    re.compile(r"超出黑色边框"),
    re.compile(r"答案无效"),
    re.compile(r"语文第\s*\d+\s*页"),
    re.compile(r"第\s*\d+\s*页\s*共\s*\d+\s*页"),
    re.compile(r"最低字数提示线"),
    re.compile(r"小红书号"),
    re.compile(r"^\d{1,2}\s*[.．、]\s*[（(]?\s*\d+\s*分\s*[）)]?$"),
    re.compile(r"^\d{1,2}\s*[.．、]\s*写作\s*[（(]\s*\d+\s*分\s*[）)]?$"),
]
_PURE_SYMBOL = re.compile(r"^[\W_]+$", re.UNICODE)
_CJK = re.compile(r"[\u4e00-\u9fff]")


def _load_image(path: Path) -> Tuple[np.ndarray, Tuple[int, int]]:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA"):
            bg = Image.new("RGB", im.size, "white")
            rgba = im.convert("RGBA")
            bg.paste(rgba, mask=rgba.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        width, height = im.size
        arr = np.array(im)
    return arr[:, :, ::-1].copy(), (width, height)


def _downscale(bgr: np.ndarray) -> Tuple[np.ndarray, float]:
    h, w = bgr.shape[:2]
    max_side = max(h, w)
    if max_side <= MAX_IMAGE_SIDE:
        return bgr, 1.0
    scale = MAX_IMAGE_SIDE / float(max_side)
    import cv2

    resized = cv2.resize(
        bgr,
        (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _get_engines() -> Dict[str, object]:
    if _ENGINES:
        return _ENGINES
    with _INIT_LOCK:
        if _ENGINES:
            return _ENGINES
        try:
            from rapidocr_onnxruntime import RapidOCR

            _ENGINES["rapid"] = RapidOCR()
        except Exception as exc:  # pragma: no cover - 依赖环境
            logger.warning("RapidOCR 初始化失败: %s", exc)
        try:
            from paddleocr import PaddleOCR

            _ENGINES["paddle"] = PaddleOCR(
                use_angle_cls=False,
                lang="ch",
                show_log=False,
                det_db_box_thresh=0.3,
                det_db_unclip_ratio=1.5,
                use_gpu=False,
            )
        except Exception as exc:  # pragma: no cover - 依赖环境
            logger.warning("PaddleOCR 初始化失败: %s", exc)
        if not _ENGINES:
            raise RuntimeError("没有可用的 OCR 引擎，请检查 rapidocr-onnxruntime / paddleocr 安装")
    return _ENGINES


def _quad_to_bbox(box) -> List[float]:
    xs = [float(p[0]) for p in box]
    ys = [float(p[1]) for p in box]
    return [min(xs), min(ys), max(xs), max(ys)]


def _run_rapid(img: np.ndarray) -> List[dict]:
    engine = _get_engines().get("rapid")
    if engine is None:
        return []
    result, _ = engine(img)
    rows: List[dict] = []
    for item in result or []:
        box, text, score = item[0], item[1], item[2]
        text = str(text).strip()
        if not text:
            continue
        rows.append({"box": _quad_to_bbox(box), "text": text, "score": float(score)})
    return rows


def _run_paddle(img: np.ndarray) -> List[dict]:
    engine = _get_engines().get("paddle")
    if engine is None:
        return []
    result = engine.ocr(img, cls=False)
    rows: List[dict] = []
    if not result:
        return rows
    page = result[0] if isinstance(result, list) else result
    for item in page or []:
        box, payload = item[0], item[1]
        text = str(payload[0]).strip()
        score = float(payload[1])
        if not text:
            continue
        rows.append({"box": _quad_to_bbox(box), "text": text, "score": score})
    return rows


def _is_noise(text: str) -> bool:
    t = text.strip()
    if len(t) < 2:
        return True
    if _PURE_SYMBOL.match(t):
        return True
    if len(t) <= 3 and not _CJK.search(t):
        return True
    return any(p.search(t) for p in _NOISE_PATTERNS)


def _filter_rows(rows: List[dict]) -> List[dict]:
    out = []
    for row in rows:
        if _is_noise(row["text"]):
            continue
        out.append(row)
    return out


def _y_overlap(a: dict, b: dict) -> float:
    ay0, ay1 = a["box"][1], a["box"][3]
    by0, by1 = b["box"][1], b["box"][3]
    overlap = min(ay1, by1) - max(ay0, by0)
    if overlap <= 0:
        return 0.0
    h = min(max(1.0, ay1 - ay0), max(1.0, by1 - by0))
    return overlap / h


def _merge_rows_in_group(rows: List[dict], engine: str) -> Optional[dict]:
    """把同一视觉行上的多个检测框合并成一条完整文本行。"""
    if not rows:
        return None
    kept: List[dict] = []
    for row in sorted(rows, key=lambda r: r["box"][0]):
        x0, _, x1, _ = row["box"]
        text = row["text"].strip()
        duplicate = False
        for i, prev in enumerate(kept):
            px0, _, px1, _ = prev["box"]
            ov = min(x1, px1) - max(x0, px0)
            min_w = max(1.0, min(x1 - x0, px1 - px0))
            if ov > 0.4 * min_w:
                if len(text) > len(prev["text"].strip()):
                    kept[i] = dict(row)
                duplicate = True
                break
        if not duplicate:
            kept.append(dict(row))
    kept.sort(key=lambda r: r["box"][0])
    text = "".join(r["text"].strip() for r in kept)
    scores = [float(r.get("score", 0.0)) for r in kept]
    return {
        "text": text,
        "box": [
            min(r["box"][0] for r in kept),
            min(r["box"][1] for r in kept),
            max(r["box"][2] for r in kept),
            max(r["box"][3] for r in kept),
        ],
        "score": sum(scores) / len(scores) if scores else 0.0,
        "engine": engine,
    }


def _cluster_columns(rows: List[tuple], image_width: int) -> List[List[tuple]]:
    """按横向空白把检测框分栏：多页拼图（如作文.jpg）会形成多栏，单页只有一栏。"""
    if not rows:
        return []
    gap = max(18.0, image_width * 0.03)
    intervals = sorted((r["box"][0], r["box"][2]) for _, r in rows)
    merged: List[List[float]] = []
    for x0, x1 in intervals:
        if not merged or x0 > merged[-1][1] + gap:
            merged.append([x0, x1])
        else:
            merged[-1][1] = max(merged[-1][1], x1)
    columns: List[List[tuple]] = [[] for _ in merged]
    for item in rows:
        x0, _, x1, _ = item[1]["box"]
        cx = (x0 + x1) / 2.0
        best_idx = 0
        best_overlap = -1e18
        best_dist = 1e18
        for idx, (a, b) in enumerate(merged):
            overlap = min(x1, b) - max(x0, a)
            dist = abs(cx - (a + b) / 2.0)
            if overlap > best_overlap or (overlap == best_overlap and dist < best_dist):
                best_overlap = overlap
                best_idx = idx
                best_dist = dist
        columns[best_idx].append(item)
    columns = [c for c in columns if c]
    columns.sort(key=lambda c: min(item[1]["box"][0] for item in c))
    return columns


def _row_has_ink(image_bgr, box) -> bool:
    if image_bgr is None:
        return True
    h, w = image_bgr.shape[:2]
    x0 = max(0, min(w, int(round(box[0]))))
    y0 = max(0, min(h, int(round(box[1]))))
    x1 = max(0, min(w, int(round(box[2]))))
    y1 = max(0, min(h, int(round(box[3]))))
    if x1 <= x0 or y1 <= y0:
        return False
    region = image_bgr[y0:y1, x0:x1].mean(axis=2)
    return float((region < 140).mean()) >= 0.07


def _assemble(
    rapid_rows: List[dict],
    paddle_rows: List[dict],
    image_width: int,
    image_bgr=None,
) -> dict:
    rapid_rows = _filter_rows(rapid_rows)
    paddle_rows = _filter_rows(paddle_rows)
    all_rows = [("paddle", r) for r in paddle_rows] + [("rapid", r) for r in rapid_rows]
    if not all_rows:
        raise RuntimeError("OCR 未识别到有效文字")

    columns = _cluster_columns(all_rows, image_width)
    row_candidates: List[dict] = []
    for col_idx, col_rows in enumerate(columns):
        # 先按垂直重叠聚类成视觉行，再在同一条视觉行内合并两路 OCR 结果。
        ordered_rows = sorted(
            col_rows,
            key=lambda item: (item[1]["box"][1] + item[1]["box"][3]) / 2.0,
        )
        groups: List[List[tuple]] = []
        for engine, row in ordered_rows:
            placed = False
            for group in groups:
                if any(_y_overlap(row, member[1]) >= 0.45 for member in group):
                    group.append((engine, row))
                    placed = True
                    break
            if not placed:
                groups.append([(engine, row)])

        col_candidates: List[dict] = []
        for group in groups:
            by_engine: Dict[str, List[dict]] = {"paddle": [], "rapid": []}
            for engine, row in group:
                by_engine[engine].append(row)
            candidates = []
            for engine in ("paddle", "rapid"):
                merged = _merge_rows_in_group(by_engine[engine], engine)
                if merged:
                    candidates.append(merged)
            if not candidates:
                continue
            candidates.sort(
                key=lambda c: (
                    len(re.sub(r"\s+", "", c["text"])),
                    c["engine"] == "paddle",
                    c["score"],
                ),
                reverse=True,
            )
            primary = dict(candidates[0])
            max_chars = max(len(re.sub(r"\s+", "", c["text"])) for c in candidates)
            strong_starts = [
                c["box"][0]
                for c in candidates
                if len(re.sub(r"\s+", "", c["text"])) >= max_chars * 0.9
            ]
            if strong_starts:
                text_x0 = max(strong_starts)
                x0, y0, x1, y1 = primary["box"]
                if primary["box"][0] < text_x0 < x1 - 4:
                    primary["box"] = [text_x0, y0, x1, y1]
            alt = None
            for cand in candidates[1:]:
                text = cand["text"].strip()
                if text and text != primary["text"].strip():
                    alt = text
                    break
            primary["alt_text"] = alt
            primary["column"] = col_idx
            col_candidates.append(primary)

        col_candidates.sort(key=lambda r: (r["box"][1] + r["box"][3]) / 2.0)
        if not col_candidates:
            continue
        col_min_x = min(r["box"][0] for r in col_candidates)
        col_heights = [r["box"][3] - r["box"][1] for r in col_candidates if r["box"][3] > r["box"][1]]
        col_h = statistics.median(col_heights) if col_heights else 28.0
        centers = [(r["box"][1] + r["box"][3]) / 2.0 for r in col_candidates]
        pitches = [b - a for a, b in zip(centers, centers[1:]) if b - a > 0]
        pitch = statistics.median(pitches) if pitches else col_h * 1.4

        # 段末短句可能被两路 OCR 同时漏检；仅当缺口区域确有墨迹时插入占位行。
        expanded: List[dict] = []
        for i, row in enumerate(col_candidates):
            row = dict(row)
            row["col_min_x"] = col_min_x
            expanded.append(row)
            if i + 1 >= len(col_candidates) or pitch <= 0:
                continue
            gap = centers[i + 1] - centers[i]
            if gap <= pitch * 1.75:
                continue
            extra = min(3, max(1, int(round(gap / pitch)) - 1))
            nxt = col_candidates[i + 1]
            x0 = min(row["box"][0], nxt["box"][0])
            x1 = max(row["box"][2], nxt["box"][2])
            for k in range(1, extra + 1):
                cy = centers[i] + gap * k / (extra + 1)
                box = [x0, cy - col_h / 2.0, x1, cy + col_h / 2.0]
                if not _row_has_ink(image_bgr, box):
                    continue
                expanded.append(
                    {
                        "text": "",
                        "alt_text": None,
                        "score": 0.0,
                        "engine": "placeholder",
                        "placeholder": True,
                        "column": col_idx,
                        "col_min_x": col_min_x,
                        "box": box,
                    }
                )
        row_candidates.extend(expanded)

    heights = [r["box"][3] - r["box"][1] for r in row_candidates if r["box"][3] > r["box"][1]]
    median_h = statistics.median(heights) if heights else 28.0
    ratios = []
    for r in row_candidates:
        n = len(re.sub(r"\s+", "", r["text"]))
        width = r["box"][2] - r["box"][0]
        if n >= 8 and width > 80:
            ratios.append(width / n)
    char_w = statistics.median(ratios) if ratios else median_h * 0.9
    char_w = max(median_h * 0.65, min(median_h * 1.15, char_w))

    lines: List[dict] = []
    for idx, row in enumerate(row_candidates, 1):
        box = row["box"]
        indent = box[0] - float(row.get("col_min_x", box[0]))
        placeholder = bool(row.get("placeholder"))
        lines.append(
            {
                "id": idx,
                "text": row["text"].strip(),
                "alt_text": row.get("alt_text"),
                "score": round(float(row.get("score", 0.0)), 3),
                "box": [round(v, 1) for v in box],
                "column": int(row.get("column", 0)),
                "indent": round(float(indent), 1),
                "placeholder": placeholder,
                "is_title": idx == 1,
                "is_para_start": (not placeholder) and (idx == 2 or (idx > 2 and indent > char_w * 1.2)),
            }
        )
    return {"lines": lines, "char_w": round(float(char_w), 2), "line_height": round(float(median_h), 2)}


def run_ocr(image_path: Path, use_cache: bool = True) -> dict:
    image_path = Path(image_path)
    raw_bytes = image_path.read_bytes()
    digest = hashlib.sha1(raw_bytes).hexdigest()
    cache_path = CACHE_DIR / f"ocr_{digest}_v{OCR_CACHE_VERSION}.json"
    if use_cache and cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    bgr, (orig_w, orig_h) = _load_image(image_path)
    work, scale = _downscale(bgr)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_rapid = pool.submit(_run_rapid, work)
        f_paddle = pool.submit(_run_paddle, work)
        errors = []
        try:
            rapid_rows = f_rapid.result()
        except Exception as exc:
            rapid_rows = []
            errors.append(f"RapidOCR: {exc}")
        try:
            paddle_rows = f_paddle.result()
        except Exception as exc:
            paddle_rows = []
            errors.append(f"PaddleOCR: {exc}")
    if not rapid_rows and not paddle_rows:
        raise RuntimeError("OCR 失败：" + "；".join(errors or ["无结果"]))

    if scale != 1.0:
        work_h, work_w = work.shape[:2]
        sx = orig_w / float(work_w)
        sy = orig_h / float(work_h)
        for rows in (rapid_rows, paddle_rows):
            for r in rows:
                b = r["box"]
                r["box"] = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]

    assembled = _assemble(rapid_rows, paddle_rows, orig_w, bgr)
    assembled["image_size"] = [orig_w, orig_h]
    assembled["engines"] = {
        "rapid": len(rapid_rows),
        "paddle": len(paddle_rows),
    }
    try:
        cache_path.write_text(json.dumps(assembled, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception:
        pass
    return assembled
