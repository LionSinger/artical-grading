"""大模型服务：逐行 OCR 校对 + 作文批改。"""
from __future__ import annotations

import base64
import io
import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import requests
from PIL import Image, ImageOps

from config import LLM_API_KEY, LLM_MODEL, LLM_TIMEOUT, llm_chat_url

logger = logging.getLogger(__name__)

ALLOWED_TYPES = {"good", "typo", "grammar", "punctuation", "expression", "logic"}
TYPE_LABELS = {
    "good": "好句赏析",
    "typo": "错别字",
    "grammar": "病句",
    "punctuation": "标点规范",
    "expression": "用词不当",
    "logic": "逻辑衔接",
}
TYPE_ALIASES = {
    "highlight": "good",
    "praise": "good",
    "excellent": "good",
    "spelling": "typo",
    "wrong": "typo",
    "error": "grammar",
    "sentence": "grammar",
    "style": "expression",
    "wording": "expression",
    "structure": "logic",
    "coherence": "logic",
    "mark": "punctuation",
}

TRANSCRIBE_SYSTEM = """你是精确的作文手写体 OCR 校对员。请对照图片逐行校对 OCR 文本。
规则：
1. 只修正 OCR 识别错误；必须保留学生原本的用字、错别字、病句和标点，绝不把学生的错别字改成正确字（例如学生把“即使”写成“既使”、把“遗憾”写成“遗撼”、把“享受”写成“享爱”，都要原样保留）。
2. 当两路 OCR 结果不同时，以图片笔画为准判断；若两路都显示为某个错别字且图片吻合，必须保留错别字。
3. 返回与输入完全相同数量、相同编号的 lines 数组，顺序一致；每个编号对应原图中从上到下的一行（含 OCR 未识别出的行），不要整体错位、合并或拆分成不同编号，也不要跨页搬字；不要漏字，也不要重复。
4. 如果某编号的 OCR 文本为空或标注“OCR 未识别”，必须对照原图补全该行；它是独立的一行，不要跳过，也不要把文字挪到相邻编号。
5. title 单独给出（只填标题行文本）。
6. 若提供多张图片，它们是同一篇作文按页顺序的图片；行编号是全文连续编号，跨页内容保持顺序与语义连续，不要重复或遗漏页间衔接处的文字。
7. 只输出一个 JSON 对象：{"title":"","lines":[{"id":1,"text":"..."}]}，不要输出 Markdown 或解释。"""

GRADE_SYSTEM = """你是一位资深高中语文阅卷教师。下面是一篇经过 OCR 校对的高中手写作文（满分60分）。请按高考作文评分标准批改，只输出一个 JSON 对象，不要 Markdown 或解释。

要求：
1. 评分严格但鼓励，有区分度，避免虚高。四个维度：内容立意20、结构章法15、语言表达20、书写规范5，整数分，之和等于 total；grade 用 A+/A/B+/B/C+/C。
2. annotations 共 12 条，按原文顺序排列：至少 4 条 good（好词好句/修辞/细节/有力议论/引用），其余为问题（typo 错别字、grammar 病句、punctuation 标点、expression 表达、logic 逻辑结构）。好句可从反问句、引用句、对比句、首尾呼应句中选取。
3. 每条 quote 必须逐字摘自下面的作文原文，是连续原文子串（不改字、不省略、不加字），长度 6-28 字，尽量全文唯一；quote 中不得出现省略号（……或...）或任何删节符号，也不要包含换行。
4. 只标学生真实可改进之处，不要把正确表述强行改写，不要编造原文没有的字；事实性偏差用 expression，不要标 typo；typo 只用于明确错别字。
5. type 只能是 good/typo/grammar/punctuation/expression/logic；label 用简短中文，如“好句赏析”“错别字”“病句”“标点规范”“用词不当”“逻辑衔接”。
6. 对问题，suggestion 给出可直接替换 quote 的修改文本或明确改法；reason 用一两句说明原因。对 good，suggestion 写亮点赏析，reason 写表达效果。
7. 同时给出 overall_comment（120-180字）、strengths（3-4条）、improvements（3-4条）、next_steps（3-4条）、revised_excerpt（约120-180字升格示范，保留原意、提升文采与逻辑）。
8. 输出 JSON 字段：
{"title":"","corrected_paragraphs":[""],"score":{"total":0,"max":60,"grade":"B+","dimensions":[{"name":"内容立意","score":0,"max":20,"comment":""},{"name":"结构章法","score":0,"max":15,"comment":""},{"name":"语言表达","score":0,"max":20,"comment":""},{"name":"书写规范","score":0,"max":5,"comment":""}]},"overall_comment":"","strengths":[""],"improvements":[""],"next_steps":[""],"annotations":[{"type":"good","label":"好句赏析","quote":"","suggestion":"","reason":""}],"revised_excerpt":""}"""


class LLMError(RuntimeError):
    pass


def _encode_image(image_path: Path, max_side: int = 1600) -> str:
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        w, h = im.size
        scale = min(1.0, max_side / float(max(w, h)))
        if scale < 1.0:
            im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json(text: str) -> dict:
    if not text:
        raise LLMError("模型返回为空")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    if start < 0:
        raise LLMError("模型返回中没有 JSON 对象")
    payload = cleaned[start:]
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(payload)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    for end in range(len(payload), 0, -1):
        if payload[end - 1] != "}":
            continue
        candidate = payload[:end]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    raise LLMError("无法解析模型返回的 JSON：" + cleaned[:160])


def _chat(messages: List[dict], max_tokens: int, temperature: float = 0.15) -> str:
    url = llm_chat_url()
    if not url or not LLM_API_KEY:
        raise LLMError("未配置 LLM_API_KEY / LLM_BASE_URL")
    headers = {"Authorization": f"Bearer {LLM_API_KEY}", "Content-Type": "application/json"}
    body = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "enable_thinking": False,
        "response_format": {"type": "json_object"},
    }
    last_error = None
    for attempt in range(2):
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=LLM_TIMEOUT)
            if resp.status_code != 200:
                snippet = resp.text[:300].replace(LLM_API_KEY, "***")
                raise LLMError(f"模型接口返回 {resp.status_code}：{snippet}")
            data = resp.json()
            content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
            if not content:
                raise LLMError("模型未返回内容")
            return content
        except Exception as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1.5)
    raise LLMError(str(last_error))


def transcribe_lines(image_paths, lines: List[dict]) -> Tuple[str, Dict[int, str]]:
    if isinstance(image_paths, (str, Path)):
        image_paths = [Path(image_paths)]
    else:
        image_paths = [Path(p) for p in image_paths]
    multi_page = len(image_paths) > 1
    ocr_lines = []
    for line in lines:
        prefix = f"[{line['id']}]"
        if multi_page:
            prefix += f" (第{int(line.get('page', 0)) + 1}页)"
        text = line.get("text", "")
        alt = line.get("alt_text")
        if not text.strip():
            ocr_lines.append(f"{prefix} （该行 OCR 未识别出文字，请对照原图补全本行）")
        elif alt:
            ocr_lines.append(f"{prefix} 识别A：{text} ｜ 识别B：{alt}")
        else:
            ocr_lines.append(f"{prefix} {text}")
    ocr_text = "\n".join(ocr_lines)

    content = []
    for path in image_paths:
        image_b64 = _encode_image(path)
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}})
    page_hint = f"（按第1页到第{len(image_paths)}页顺序）" if multi_page else ""
    content.append(
        {
            "type": "text",
            "text": f"OCR 结果（共 {len(lines)} 行，可能有两路结果）{page_hint}：\n{ocr_text}",
        }
    )
    messages = [
        {"role": "system", "content": TRANSCRIBE_SYSTEM},
        {"role": "user", "content": content},
    ]
    max_tokens = 6000 if len(lines) > 40 else 4000
    raw = _chat(messages, max_tokens=max_tokens, temperature=0.0)
    obj = _extract_json(raw)
    title = str(obj.get("title") or "").strip()
    corrected: Dict[int, str] = {}
    for item in obj.get("lines") or []:
        try:
            line_id = int(item.get("id"))
        except Exception:
            continue
        text = str(item.get("text") or "").strip()
        if text:
            corrected[line_id] = text
    if len(corrected) < max(1, int(len(lines) * 0.6)):
        raise LLMError("逐行校对结果行数不足")
    raw_by_id = {line["id"]: line["text"] for line in lines}
    for line in lines:
        corrected.setdefault(line["id"], raw_by_id[line["id"]])
    if not title:
        title = corrected.get(1) or lines[0]["text"] if lines else ""
    return title, corrected


def _safe_str(value, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, (list, dict)):
        return default
    return str(value).strip()


def _grade_from_total(total: int) -> str:
    if total >= 54:
        return "A+"
    if total >= 50:
        return "A"
    if total >= 45:
        return "B+"
    if total >= 40:
        return "B"
    if total >= 35:
        return "C+"
    return "C"


def _normalize_dimensions(raw_dims, total: int) -> List[dict]:
    defaults = [
        ("内容立意", 20),
        ("结构章法", 15),
        ("语言表达", 20),
        ("书写规范", 5),
    ]
    raw_map = {}
    for item in raw_dims or []:
        if isinstance(item, dict) and item.get("name"):
            raw_map[str(item["name"]).strip()] = item
    dims = []
    for name, max_score in defaults:
        item = raw_map.get(name, {})
        try:
            score = int(round(float(item.get("score", 0))))
        except Exception:
            score = 0
        score = max(0, min(max_score, score))
        dims.append(
            {
                "name": name,
                "score": score,
                "max": max_score,
                "comment": _safe_str(item.get("comment")),
            }
        )
    return dims


def _normalize_annotations(raw_annotations) -> List[dict]:
    out: List[dict] = []
    seen = set()
    for item in raw_annotations or []:
        if not isinstance(item, dict):
            continue
        typ = _safe_str(item.get("type")).lower()
        typ = TYPE_ALIASES.get(typ, typ)
        if typ not in ALLOWED_TYPES:
            typ = "expression"
        quote = _safe_str(item.get("quote")).replace("\n", "")
        if not quote:
            continue
        key = (typ, quote)
        if key in seen:
            continue
        seen.add(key)
        label = _safe_str(item.get("label")) or TYPE_LABELS[typ]
        suggestion = _safe_str(item.get("suggestion"))
        reason = _safe_str(item.get("reason"))
        line_hint = item.get("line_hint")
        try:
            line_hint = int(line_hint) if line_hint is not None else None
        except Exception:
            line_hint = None
        out.append(
            {
                "type": typ,
                "label": label,
                "quote": quote,
                "suggestion": suggestion,
                "reason": reason,
                "line_hint": line_hint,
            }
        )
    return out


def grade_essay(title: str, paragraphs: List[str]) -> dict:
    full_text = "\n\n".join(paragraphs)
    user = f"标题：{title}\n\n作文原文（已校对）：\n{full_text}"
    messages = [
        {"role": "system", "content": GRADE_SYSTEM},
        {"role": "user", "content": user},
    ]
    raw = _chat(messages, max_tokens=3200, temperature=0.15)
    obj = _extract_json(raw)

    dims = _normalize_dimensions((obj.get("score") or {}).get("dimensions"), 60)
    total = sum(d["score"] for d in dims)
    total = max(0, min(60, total))

    annotations = _normalize_annotations(obj.get("annotations"))
    result = {
        "title": _safe_str(obj.get("title")) or title,
        "score": {
            "total": total,
            "max": 60,
            "grade": _grade_from_total(total),
            "dimensions": dims,
        },
        "overall_comment": _safe_str(obj.get("overall_comment")),
        "strengths": [s for s in (_safe_str(x) for x in (obj.get("strengths") or [])) if s][:4],
        "improvements": [s for s in (_safe_str(x) for x in (obj.get("improvements") or [])) if s][:4],
        "next_steps": [s for s in (_safe_str(x) for x in (obj.get("next_steps") or [])) if s][:4],
        "annotations": annotations,
        "revised_excerpt": _safe_str(obj.get("revised_excerpt")),
    }
    if not result["overall_comment"]:
        result["overall_comment"] = "本报告由 AI 辅助生成，请结合原文与批注明细进行复核。"
    return result


def fallback_grade(title: str, paragraphs: List[str]) -> dict:
    full_text = "".join(paragraphs)
    sentences = [s.strip() for s in re.split(r"(?<=[。！？])", full_text) if len(s.strip()) >= 8]
    good_quotes = sorted(
        [s for s in sentences if ("？" in s or "《" in s or "似乎" in s or "意义" in s)],
        key=len,
        reverse=True,
    )[:3]
    annotations = []
    for q in good_quotes:
        quote = q[:28]
        annotations.append(
            {
                "type": "good",
                "label": "好句赏析",
                "quote": quote,
                "suggestion": "语句有画面感或思辨色彩，可作为亮点保留。",
                "reason": "表达较有感染力，能支撑中心观点。",
                "line_hint": None,
            }
        )
    dims = [
        {"name": "内容立意", "score": 15, "max": 20, "comment": "中心基本明确，材料较丰富，论证还可深入。"},
        {"name": "结构章法", "score": 11, "max": 15, "comment": "分段较清晰，首尾有呼应，段内衔接可加强。"},
        {"name": "语言表达", "score": 13, "max": 20, "comment": "语句总体通顺，可进一步减少错别字与病句。"},
        {"name": "书写规范", "score": 4, "max": 5, "comment": "卷面基本整洁，注意标点规范。"},
    ]
    total = sum(d["score"] for d in dims)
    return {
        "title": title,
        "score": {"total": total, "max": 60, "grade": _grade_from_total(total), "dimensions": dims},
        "overall_comment": "AI 批改服务暂时不可用，当前展示为本地规则初评结果。文章能围绕目标与过程展开，结构完整，建议结合原文继续打磨语言与论证。",
        "strengths": ["中心明确，能围绕题目展开。", "材料较丰富，有一定的结构意识。"],
        "improvements": ["加强材料与观点之间的分析。", "减少错别字和病句，提升语言规范。"],
        "next_steps": ["通读全文，逐句检查错别字与标点。", "在每个事例后补一两句议论。", "结尾回扣中心，增强力度。"],
        "annotations": annotations,
        "revised_excerpt": "",
        "llm_error": True,
    }
