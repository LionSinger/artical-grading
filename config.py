"""应用配置：路径、LLM 接入信息与运行参数。"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
JOBS_DIR = DATA_DIR / "jobs"
CACHE_DIR = DATA_DIR / "cache"
BACKUP_DIR = DATA_DIR / "backup"
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

SAMPLE_IMAGE = BASE_DIR / "作文.jpg"
DEFAULT_OUTPUT_PDF = BASE_DIR / "批改结果.pdf"

LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.8-flash")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "180"))

MAX_IMAGE_SIDE = 2400
OCR_CACHE_VERSION = 8

for _d in (DATA_DIR, JOBS_DIR, CACHE_DIR, BACKUP_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def llm_chat_url() -> str:
    override = os.getenv("LLM_CHAT_URL", "").strip()
    if override:
        return override
    base = LLM_BASE_URL
    if not base:
        return ""
    if base.endswith("/compatible-mode/v1"):
        return base + "/chat/completions"
    if base.endswith("/chat/completions"):
        return base
    if "/api/" in base:
        base = base.split("/api/", 1)[0]
    return base.rstrip("/") + "/compatible-mode/v1/chat/completions"
