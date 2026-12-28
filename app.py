"""网页版作文批改应用：Flask 后端。

启动：python app.py  →  http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_file

from config import JOBS_DIR, SAMPLE_IMAGE
from pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("app")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024
app.config["JSON_AS_ASCII"] = False

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_jobs_lock = threading.Lock()
_jobs: dict[str, dict] = {}


def _update(job_id: str, **fields) -> None:
    with _jobs_lock:
        job = _jobs.setdefault(job_id, {"job_id": job_id})
        job.update(fields)


def _get_job(job_id: str) -> dict | None:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if job:
            return dict(job)
    # 重启后回落到磁盘上的历史任务
    result_file = JOBS_DIR / job_id / "result.json"
    if result_file.is_file():
        try:
            result = json.loads(result_file.read_text(encoding="utf-8"))
        except Exception:
            return None
        job = {
            "job_id": job_id,
            "status": "done",
            "percent": 100,
            "step": "done",
            "message": "批改完成",
            "result": result,
            "error": None,
        }
        with _jobs_lock:
            _jobs[job_id] = job
        return dict(job)
    return None


def _run_job(job_id: str, image_paths, output_pdf: Path) -> None:
    def on_progress(percent: int, step: str, message: str) -> None:
        _update(job_id, percent=percent, step=step, message=message)

    try:
        result = run_pipeline(
            image_paths=image_paths,
            output_pdf=output_pdf,
            job_id=job_id,
            progress=on_progress,
            use_cache=True,
        )
        _update(job_id, status="done", percent=100, step="done", message="批改完成", result=result)
    except Exception as exc:  # noqa: BLE001
        logger.exception("job %s failed", job_id)
        _update(job_id, status="error", step="error", message="批改失败", error=str(exc))


@app.get("/")
def index():
    return render_template("index.html", sample_available=SAMPLE_IMAGE.is_file())


@app.post("/api/grade")
def api_grade():
    files = [f for f in request.files.getlist("images") if f and f.filename]
    if not files:
        files = [f for f in request.files.getlist("image") if f and f.filename]
    if not files:
        return jsonify({"error": "请上传作文图片"}), 400
    if len(files) > 12:
        return jsonify({"error": "一次最多上传 12 页图片"}), 400
    for file in files:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            return jsonify({"error": f"仅支持图片格式：{', '.join(sorted(ALLOWED_EXT))}（{file.filename}）"}), 400

    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    upload_paths = []
    for idx, file in enumerate(files, 1):
        ext = Path(file.filename).suffix.lower()
        upload_path = job_dir / f"upload_{idx:02d}{ext}"
        file.save(upload_path)
        upload_paths.append(upload_path)

    output_pdf = job_dir / "批改结果.pdf"
    _new_job_with_id(job_id)
    thread = threading.Thread(
        target=_run_job,
        args=(job_id, upload_paths, output_pdf),
        name=f"grade-{job_id}",
        daemon=True,
    )
    thread.start()
    return jsonify({"job_id": job_id}), 200


def _new_job_with_id(job_id: str) -> None:
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "running",
            "percent": 0,
            "step": "queued",
            "message": "任务已排队…",
            "result": None,
            "error": None,
        }


@app.post("/api/sample")
def api_sample():
    if not SAMPLE_IMAGE.is_file():
        return jsonify({"error": "示例作文图片不存在"}), 404
    job_id = uuid.uuid4().hex[:10]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    output_pdf = job_dir / "批改结果.pdf"
    _new_job_with_id(job_id)
    thread = threading.Thread(
        target=_run_job,
        args=(job_id, [SAMPLE_IMAGE], output_pdf),
        name=f"grade-{job_id}",
        daemon=True,
    )
    thread.start()
    return jsonify({"job_id": job_id}), 200


@app.get("/api/job/<job_id>")
def api_job(job_id: str):
    job = _get_job(job_id)
    if not job:
        return jsonify({"error": "任务不存在"}), 404
    payload = {
        "job_id": job["job_id"],
        "status": job["status"],
        "percent": job["percent"],
        "step": job["step"],
        "message": job["message"],
        "error": job.get("error"),
    }
    if job["status"] == "done" and job.get("result"):
        result = job["result"]
        payload["result"] = {
            "job_id": result["job_id"],
            "title": result["title"],
            "score": result["score"],
            "overall_comment": result["overall_comment"],
            "strengths": result.get("strengths", []),
            "improvements": result.get("improvements", []),
            "next_steps": result.get("next_steps", []),
            "revised_excerpt": result.get("revised_excerpt", ""),
            "paragraphs": result.get("paragraphs", []),
            "marked_paragraphs": result.get("marked_paragraphs", []),
            "annotations": result.get("annotations", []),
            "stats": result.get("stats", {}),
            "mode": result.get("mode"),
            "llm_notice": result.get("llm_notice", ""),
            "model": result.get("model"),
            "elapsed": result.get("elapsed"),
            "created_at": result.get("created_at"),
            "image_name": result.get("image_name"),
            "page_count": result.get("page_count") or len(result.get("pages") or []) or 1,
            "pdf_url": f"/download/{job_id}",
            "image_url": result.get("image_url") or f"/media/{job_id}/annotated.png",
            "original_url": result.get("original_url") or f"/media/{job_id}/input",
            "annotated_urls": result.get("annotated_urls")
            or [result.get("image_url") or f"/media/{job_id}/annotated.png"],
            "original_urls": result.get("original_urls")
            or [result.get("original_url") or f"/media/{job_id}/input"],
            "pdf_filename": "批改结果.pdf",
        }
    return jsonify(payload)


@app.get("/download/<job_id>")
def download_pdf(job_id: str):
    path = JOBS_DIR / job_id / "report.pdf"
    if not path.is_file():
        path = JOBS_DIR / job_id / "批改结果.pdf"
    if not path.is_file():
        abort(404)
    return send_file(
        path,
        mimetype="application/pdf",
        as_attachment=True,
        download_name="批改结果.pdf",
    )


@app.get("/media/<job_id>/annotated.png")
def media_annotated_compat(job_id: str):
    return media_annotated(job_id, 1)


@app.get("/media/<job_id>/annotated/<int:page>")
def media_annotated(job_id: str, page: int):
    job_dir = JOBS_DIR / job_id
    path = job_dir / f"annotated_{page:02d}.png"
    if not path.is_file() and page == 1:
        path = job_dir / "annotated.png"
    if not path.is_file():
        abort(404)
    return send_file(path, mimetype="image/png")


@app.get("/media/<job_id>/input")
def media_input_compat(job_id: str):
    return media_input(job_id, 1)


@app.get("/media/<job_id>/input/<int:page>")
def media_input(job_id: str, page: int):
    job_dir = JOBS_DIR / job_id
    pages_dir = job_dir / "pages"
    if pages_dir.is_dir():
        for ext in sorted(ALLOWED_EXT):
            candidate = pages_dir / f"page_{page:02d}{ext}"
            if candidate.is_file():
                return send_file(candidate)
    if page == 1:
        for ext in sorted(ALLOWED_EXT):
            candidate = job_dir / f"input{ext}"
            if candidate.is_file():
                return send_file(candidate)
    abort(404)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
