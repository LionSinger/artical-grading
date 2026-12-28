"""坐标定位、原文留痕与 HTML 内联标注。"""
from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont, ImageOps

TYPE_COLORS = {
    "good": {"css": "#2563eb", "rgb": (37, 99, 235), "name": "亮点"},
    "typo": {"css": "#dc2626", "rgb": (220, 38, 38), "name": "错别字"},
    "grammar": {"css": "#dc2626", "rgb": (220, 38, 38), "name": "病句"},
    "punctuation": {"css": "#d97706", "rgb": (217, 119, 6), "name": "标点"},
    "expression": {"css": "#d97706", "rgb": (217, 119, 6), "name": "表达"},
    "logic": {"css": "#d97706", "rgb": (217, 119, 6), "name": "逻辑"},
}

_PUNCT_MAP = str.maketrans(
    {
        ",": "，",
        ".": "。",
        "!": "！",
        "?": "？",
        ":": "：",
        ";": "；",
        "(": "（",
        ")": "）",
        "·": "·",
        "•": "·",
        "—": "—",
        "-": "—",
    }
)


def color_type(typ: str) -> str:
    if typ == "good":
        return "blue"
    if typ in ("typo", "grammar"):
        return "red"
    return "amber"


def build_paragraphs(lines: List[dict], corrected: Dict[int, str]) -> Tuple[List[str], List[int]]:
    paragraphs: List[str] = []
    line_para: List[int] = []
    current: List[str] = []
    last_text = ""
    for line in sorted(lines, key=lambda x: x["id"]):
        if line.get("is_title"):
            line_para.append(-1)
            continue
        text = corrected.get(line["id"]) or line["text"]
        wants_break = (line.get("is_para_start") or line.get("is_column_start")) and current
        prev_ended = bool(last_text) and last_text.strip()[-1] in "。！？!?…”\""
        if wants_break and prev_ended:
            paragraphs.append("".join(current))
            current = []
        current.append(text)
        if text.strip():
            last_text = text.strip()
        line_para.append(len(paragraphs))
    if current:
        paragraphs.append("".join(current))
    return paragraphs, line_para


def _find_all(text: str, sub: str) -> List[int]:
    positions = []
    start = 0
    while sub:
        idx = text.find(sub, start)
        if idx < 0:
            break
        positions.append(idx)
        start = idx + 1
    return positions


def _compact(text: str) -> Tuple[str, List[int]]:
    chars = []
    index_map = []
    for idx, ch in enumerate(text):
        if ch.isspace():
            continue
        chars.append(ch)
        index_map.append(idx)
    return "".join(chars), index_map


def _normalize_text(text: str) -> Tuple[str, List[int]]:
    chars = []
    index_map = []
    for idx, ch in enumerate(text):
        if ch.isspace():
            continue
        chars.append(ch.translate(_PUNCT_MAP))
        index_map.append(idx)
    return "".join(chars), index_map


def _pick_occurrence(
    positions: List[int],
    quote_len: int,
    line_hint: Optional[int],
    char_map: List[Tuple[int, int]],
) -> int:
    if not positions:
        return -1
    if line_hint is None or len(positions) == 1:
        return positions[0]
    best_pos = positions[0]
    best_dist = 10**9
    for pos in positions:
        if pos >= len(char_map):
            continue
        line_id = char_map[pos][0]
        dist = abs(line_id - line_hint)
        if dist < best_dist:
            best_dist = dist
            best_pos = pos
    return best_pos


def _fuzzy_find(
    full_text: str,
    quote: str,
    char_map: List[Tuple[int, int]],
    line_hint: Optional[int],
    corrected_by_id: Dict[int, str],
) -> Tuple[int, int]:
    import difflib

    q = quote.strip()
    if not q:
        return -1, -1
    search_start, search_end = 0, len(full_text)
    if line_hint is not None and line_hint in corrected_by_id:
        target_line = corrected_by_id[line_hint]
        idx = full_text.find(target_line)
        if idx >= 0:
            search_start = max(0, idx - 90)
            search_end = min(len(full_text), idx + len(target_line) + 90)
    else:
        target_line = ""
    best = (-1, -1, 0.0)
    qlen = len(q)
    for start in range(search_start, max(search_start, search_end - max(4, qlen - 3))):
        for delta in (0, -1, 1, -2, 2):
            length = qlen + delta
            if length <= 0:
                continue
            end = min(len(full_text), start + length)
            window = full_text[start:end]
            if not window:
                continue
            ratio = difflib.SequenceMatcher(None, window, q).ratio()
            if target_line:
                ratio += 0.05
            if ratio > best[2]:
                best = (start, end, ratio)
    if best[2] >= 0.72:
        return best[0], best[1]
    return -1, -1


def find_quote_ranges(
    full_text: str,
    quote: str,
    char_map: List[Tuple[int, int]],
    line_hint: Optional[int],
    corrected_by_id: Dict[int, str],
) -> List[Tuple[int, int]]:
    quote = quote.strip().replace("\r", "").replace("\n", "")
    if not quote:
        return []

    pieces = [p.strip() for p in re_split_ellipsis(quote) if len(p.strip()) >= 2]
    if len(pieces) > 1:
        ranges = []
        for piece in pieces:
            sub = find_quote_ranges(full_text, piece, char_map, line_hint, corrected_by_id)
            if sub:
                ranges.extend(sub)
        return ranges

    positions = _find_all(full_text, quote)
    if positions:
        pos = _pick_occurrence(positions, len(quote), line_hint, char_map)
        return [(pos, pos + len(quote))]

    compact_full, compact_map = _compact(full_text)
    compact_quote = "".join(quote.split())
    positions = _find_all(compact_full, compact_quote)
    if positions:
        pos = _pick_occurrence(positions, len(compact_quote), line_hint, char_map)
        if pos >= 0:
            start = compact_map[pos]
            end = compact_map[min(len(compact_map) - 1, pos + len(compact_quote) - 1)] + 1
            return [(start, end)]

    norm_full, norm_map = _normalize_text(full_text)
    norm_quote, _ = _normalize_text(quote)
    positions = _find_all(norm_full, norm_quote)
    if positions:
        pos = _pick_occurrence(positions, len(norm_quote), line_hint, char_map)
        if pos >= 0:
            start = norm_map[pos]
            end = norm_map[min(len(norm_map) - 1, pos + len(norm_quote) - 1)] + 1
            return [(start, end)]

    fuzzy = _fuzzy_find(full_text, quote, char_map, line_hint, corrected_by_id)
    if fuzzy[0] >= 0:
        return [fuzzy]
    return []


def re_split_ellipsis(text: str) -> List[str]:
    for token in ("……", "...", "…"):
        if token in text:
            return text.replace(token, "\n").split("\n")
    return [text]


def _map_range_to_spans(
    start: int,
    end: int,
    char_map: List[Tuple[int, int]],
    line_by_id: Dict[int, dict],
    char_w: float,
) -> List[dict]:
    spans = []
    idx = start
    while idx < end:
        line_id, local_start = char_map[idx]
        seg_start = idx
        last_local = local_start
        idx += 1
        while idx < end:
            next_line, next_local = char_map[idx]
            if next_line != line_id or next_local != last_local + 1:
                break
            last_local = next_local
            idx += 1
        local_end = last_local + 1
        line = line_by_id.get(line_id)
        if not line:
            continue
        x0, y0, x1, y1 = line["box"]
        height = max(1.0, y1 - y0)
        line_char_w = float(line.get("char_w") or char_w)
        sx0 = x0 + local_start * line_char_w
        sx1 = x0 + local_end * line_char_w
        sx0 = max(x0 - 3.0, min(x1, sx0))
        sx1 = max(sx0 + 4.0, min(x1 + 4.0, sx1))
        sy0 = y0 + height * 0.04
        sy1 = y1 - height * 0.04
        spans.append(
            {
                "line_id": line_id,
                "page": int(line.get("page", 0)),
                "start": local_start,
                "end": local_end,
                "bbox": [round(sx0 - 1.5, 1), round(sy0 - 1.0, 1), round(sx1 + 1.5, 1), round(sy1 + 1.0, 1)],
                "char_start": seg_start,
                "char_end": idx,
            }
        )
    return spans


def locate_annotations(
    paragraphs: List[str],
    annotations: List[dict],
    lines: List[dict],
    char_w: float,
) -> List[dict]:
    body_lines = [line for line in sorted(lines, key=lambda x: x["id"]) if not line.get("is_title")]
    line_by_id = {line["id"]: line for line in body_lines}
    corrected_by_id = {line["id"]: (line.get("corrected_text") or line["text"]) for line in body_lines}
    full_text = "".join(corrected_by_id[line["id"]] for line in body_lines)
    char_map: List[Tuple[int, int]] = []
    for line in body_lines:
        text = corrected_by_id[line["id"]]
        for local_idx in range(len(text)):
            char_map.append((line["id"], local_idx))

    located = []
    for order, ann in enumerate(annotations):
        ann = dict(ann)
        ranges = find_quote_ranges(full_text, ann.get("quote", ""), char_map, ann.get("line_hint"), corrected_by_id)
        spans: List[dict] = []
        for s, e in ranges:
            if 0 <= s < e <= len(char_map):
                spans.extend(_map_range_to_spans(s, e, char_map, line_by_id, char_w))
        ann["located"] = bool(spans)
        ann["spans"] = spans
        ann["char_ranges"] = [[s, e] for s, e in ranges]
        ann["color_type"] = color_type(ann.get("type", "expression"))
        ann["_order"] = order
        if ann["located"]:
            ann["_sort"] = (0, ranges[0][0], order)
        else:
            ann["_sort"] = (1, 10**9, order)
        located.append(ann)

    located.sort(key=lambda x: x["_sort"])
    for idx, ann in enumerate(located, 1):
        ann["num"] = idx
        ann.pop("_sort", None)
        ann.pop("_order", None)
    return located


def _font(size: int) -> ImageFont.FreeTypeFont:
    for candidate in (
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _badge_position(x0: float, y0: float, x1: float, y1: float, w: int, h: int, placed: List[Tuple[int, int, int, int]]) -> Tuple[int, int]:
    cx = int(round((x0 + x1) / 2.0))
    cy = int(round(y0))
    r = 11
    offsets = [
        (0, -r - 2),
        (0, int(y1 - y0) + r + 2),
        (int(x1 - x0) // 2 + r + 2, 0),
        (-int(x1 - x0) // 2 - r - 2, 0),
        (0, -r - 14),
        (0, int(y1 - y0) + r + 14),
    ]
    for dx, dy in offsets:
        bx, by = cx + dx, cy + dy
        bx = max(r + 2, min(w - r - 2, bx))
        by = max(r + 2, min(h - r - 2, by))
        box = (bx - r - 1, by - r - 1, bx + r + 1, by + r + 1)
        if all(not _overlap(box, p) for p in placed):
            placed.append(box)
            return bx, by
    bx = max(r + 2, min(w - r - 2, cx))
    by = max(r + 2, min(h - r - 2, cy))
    placed.append((bx - r - 1, by - r - 1, bx + r + 1, by + r + 1))
    return bx, by


def _overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def render_annotated_image(image_path: Path, annotations: List[dict], out_path: Path, page: int = 0) -> Path:
    with Image.open(image_path) as im:
        base = ImageOps.exif_transpose(im).convert("RGBA")
    w, h = base.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    page_spans: List[Tuple[dict, List[dict]]] = []
    for ann in annotations:
        spans = [s for s in (ann.get("spans") or []) if int(s.get("page", 0)) == page]
        if spans:
            page_spans.append((ann, spans))

    for ann, spans in page_spans:
        rgb = TYPE_COLORS.get(ann.get("type", "expression"), TYPE_COLORS["expression"])["rgb"]
        for span in spans:
            x0, y0, x1, y1 = span["bbox"]
            draw.rounded_rectangle(
                [x0, y0, x1, y1],
                radius=5,
                fill=(rgb[0], rgb[1], rgb[2], 46),
                outline=(rgb[0], rgb[1], rgb[2], 235),
                width=3,
            )

    composed = Image.alpha_composite(base, overlay).convert("RGBA")
    badge_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    badge_draw = ImageDraw.Draw(badge_layer)
    font = _font(14)
    placed: List[Tuple[int, int, int, int]] = []
    for ann, spans in page_spans:
        rgb = TYPE_COLORS.get(ann.get("type", "expression"), TYPE_COLORS["expression"])["rgb"]
        first = spans[0]["bbox"]
        bx, by = _badge_position(first[0], first[1], first[2], first[3], w, h, placed)
        r = 11
        badge_draw.ellipse([bx - r, by - r, bx + r, by + r], fill=rgb + (255,), outline=(255, 255, 255, 255), width=2)
        text = str(ann.get("num", ""))
        bbox = badge_draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        badge_draw.text((bx - tw / 2 - bbox[0], by - th / 2 - bbox[1]), text, font=font, fill=(255, 255, 255, 255))

    final = Image.alpha_composite(composed, badge_layer).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path, format="PNG", optimize=True)
    return out_path


def _mark_class(ann: dict) -> str:
    ct = ann.get("color_type")
    if ct == "blue":
        return "good"
    if ct == "red":
        return "red"
    return "amber"


def inline_marked_paragraphs(paragraphs: List[str], annotations: List[dict]) -> List[str]:
    offsets = []
    cursor = 0
    for p in paragraphs:
        offsets.append((cursor, cursor + len(p)))
        cursor += len(p)

    results = []
    for p_idx, text in enumerate(paragraphs):
        p_start, p_end = offsets[p_idx]
        pieces = []
        for ann in annotations:
            if not ann.get("char_ranges"):
                continue
            for s, e in ann["char_ranges"]:
                s2, e2 = max(s, p_start), min(e, p_end)
                if s2 < e2:
                    pieces.append((s2 - p_start, e2 - p_start, ann))

        if not pieces:
            results.append(html.escape(text))
            continue

        boundaries = {0, len(text)}
        for s, e, _ in pieces:
            boundaries.add(s)
            boundaries.add(e)
        bounds = sorted(boundaries)
        shown = set()
        html_parts: List[str] = []
        for a, b in zip(bounds, bounds[1:]):
            if a >= b:
                continue
            active = [ann for s, e, ann in pieces if s <= a < e]
            if not active:
                html_parts.append(html.escape(text[a:b]))
                continue
            starts_here = [ann for s, e, ann in pieces if s == a and ann.get("num") not in shown]
            for ann in starts_here:
                shown.add(ann.get("num"))
                cls = _mark_class(ann)
                html_parts.append(f'<sup class="inline-tag tag-{cls}">{ann.get("num")}</sup>')
            cls_set = {_mark_class(ann) for ann in active}
            cls = "red" if "red" in cls_set else ("amber" if "amber" in cls_set else "good")
            html_parts.append(f'<mark class="mark-{cls}">{html.escape(text[a:b])}</mark>')
        results.append("".join(html_parts))
    return results
