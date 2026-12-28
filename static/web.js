/* 作文批改前端逻辑：多页上传 → 轮询进度 → 渲染报告 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const STEPS = ["ocr", "transcribe", "grade", "locate", "annotate", "pdf", "done"];
  const ALLOWED_EXT = /\.(jpe?g|png|bmp|webp)$/i;
  const MAX_PAGES = 12;
  const MAX_SIZE = 30 * 1024 * 1024;

  const stages = {
    upload: $("stage-upload"),
    progress: $("stage-progress"),
    result: $("stage-result"),
    error: $("stage-error"),
  };

  let pollTimer = null;
  let currentJob = null;
  let currentResult = null;
  let pendingFiles = [];
  let showingOriginal = false;

  function showStage(name) {
    Object.keys(stages).forEach((k) => stages[k].classList.toggle("hidden", k !== name));
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function escapeHtml(value) {
    return String(value == null ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeClass(colorType) {
    if (colorType === "red") return "red";
    if (colorType === "amber") return "amber";
    return "blue";
  }

  function formatSize(bytes) {
    if (bytes >= 1024 * 1024) return (bytes / 1024 / 1024).toFixed(1) + " MB";
    return Math.max(1, Math.round(bytes / 1024)) + " KB";
  }

  function stopPolling() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  function renderProgress(data) {
    const percent = Math.max(0, Math.min(100, data.percent || 0));
    $("progress-percent").textContent = percent + "%";
    $("progress-fill").style.width = percent + "%";
    $("progress-message").textContent = data.message || "处理中…";

    const idx = STEPS.indexOf(data.step);
    document.querySelectorAll("#step-list li").forEach((li) => {
      const step = li.getAttribute("data-step");
      const stepIdx = STEPS.indexOf(step);
      li.classList.toggle("done", idx > 0 && stepIdx < idx);
      li.classList.toggle("active", stepIdx === idx && data.step !== "done");
    });
  }

  function startPolling(jobId) {
    stopPolling();
    currentJob = jobId;
    pollTimer = setInterval(async () => {
      try {
        const res = await fetch("/api/job/" + encodeURIComponent(jobId));
        if (!res.ok) {
          throw new Error("查询任务状态失败（" + res.status + "）");
        }
        const data = await res.json();
        renderProgress(data);
        if (data.status === "done" && data.result) {
          stopPolling();
          renderResult(data.result);
        } else if (data.status === "error") {
          stopPolling();
          showError(data.error || data.message || "批改过程出错");
        }
      } catch (err) {
        stopPolling();
        showError(err.message || "网络异常，请重试");
      }
    }, 900);
  }

  function showError(message) {
    $("error-message").textContent = message;
    showStage("error");
  }

  /* ---------- 多页选择与排序 ---------- */

  function addFiles(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length) return;
    for (const file of files) {
      if (!ALLOWED_EXT.test(file.name)) {
        showError("仅支持 JPG / PNG / BMP / WEBP 图片（" + file.name + "）");
        return;
      }
      if (file.size > MAX_SIZE) {
        showError("图片大小超过 30 MB 限制（" + file.name + "）");
        return;
      }
    }
    for (const file of files) {
      if (pendingFiles.length >= MAX_PAGES) {
        showError("一次最多批改 " + MAX_PAGES + " 页图片");
        return;
      }
      pendingFiles.push(file);
    }
    renderPending();
  }

  function renderPending() {
    const panel = $("pending-panel");
    const list = $("pending-list");
    panel.classList.toggle("hidden", pendingFiles.length === 0);
    $("pending-count").textContent = "共 " + pendingFiles.length + " 页";
    $("btn-start").textContent = "开始批改（" + pendingFiles.length + " 页）";
    list.innerHTML = "";
    pendingFiles.forEach((file, idx) => {
      const item = document.createElement("div");
      item.className = "pending-item";

      const thumb = document.createElement("img");
      thumb.alt = file.name;
      thumb.src = URL.createObjectURL(file);
      thumb.onload = () => URL.revokeObjectURL(thumb.src);

      const info = document.createElement("div");
      info.className = "pi-info";
      info.innerHTML =
        '<div class="pi-name">第 ' + (idx + 1) + " 页 · " + escapeHtml(file.name) + "</div>" +
        '<div class="pi-meta">' + formatSize(file.size) + "</div>";

      const ops = document.createElement("div");
      ops.className = "pi-ops";

      const btnUp = document.createElement("button");
      btnUp.className = "icon-btn";
      btnUp.type = "button";
      btnUp.title = "上移";
      btnUp.textContent = "↑";
      btnUp.disabled = idx === 0;
      btnUp.addEventListener("click", () => moveFile(idx, -1));

      const btnDown = document.createElement("button");
      btnDown.className = "icon-btn";
      btnDown.type = "button";
      btnDown.title = "下移";
      btnDown.textContent = "↓";
      btnDown.disabled = idx === pendingFiles.length - 1;
      btnDown.addEventListener("click", () => moveFile(idx, 1));

      const btnDel = document.createElement("button");
      btnDel.className = "icon-btn danger";
      btnDel.type = "button";
      btnDel.title = "移除";
      btnDel.textContent = "✕";
      btnDel.addEventListener("click", () => {
        pendingFiles.splice(idx, 1);
        renderPending();
      });

      ops.append(btnUp, btnDown, btnDel);
      item.append(thumb, info, ops);
      list.appendChild(item);
    });
  }

  function moveFile(index, delta) {
    const target = index + delta;
    if (target < 0 || target >= pendingFiles.length) return;
    const tmp = pendingFiles[index];
    pendingFiles[index] = pendingFiles[target];
    pendingFiles[target] = tmp;
    renderPending();
  }

  function clearPending() {
    pendingFiles = [];
    $("file-input").value = "";
    renderPending();
  }

  async function uploadFiles() {
    if (!pendingFiles.length) {
      showError("请先选择作文图片");
      return;
    }
    const count = pendingFiles.length;
    showStage("progress");
    renderProgress({
      percent: 0,
      step: "queued",
      message: count > 1 ? "正在上传 " + count + " 页图片…" : "正在上传图片…",
    });

    const form = new FormData();
    pendingFiles.forEach((file) => form.append("images", file));
    try {
      const res = await fetch("/api/grade", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "上传失败");
      }
      renderProgress({ percent: 2, step: "queued", message: "图片已上传，开始识别…" });
      pendingFiles = [];
      renderPending();
      startPolling(data.job_id);
    } catch (err) {
      showError(err.message || "上传失败，请重试");
    }
  }

  async function runSample() {
    showStage("progress");
    renderProgress({ percent: 0, step: "queued", message: "正在准备示例作文…" });
    try {
      const res = await fetch("/api/sample", { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || "启动示例批改失败");
      }
      startPolling(data.job_id);
    } catch (err) {
      showError(err.message || "启动示例批改失败");
    }
  }

  /* ---------- 结果渲染 ---------- */

  function renderResult(result) {
    currentResult = result;
    const score = result.score || {};
    const stats = result.stats || {};
    const pageCount = result.page_count || (result.annotated_urls || []).length || 1;

    $("r-title").textContent = result.title || "未命名作文";
    let imageName = result.image_name || "作文图片";
    if (pageCount > 1 && imageName.indexOf("共") === -1) {
      imageName += " · 共 " + pageCount + " 页";
    }
    $("r-image-name").textContent = imageName;
    $("r-created").textContent = result.created_at || "";
    $("r-elapsed").textContent = result.elapsed ? "批改耗时 " + result.elapsed + " 秒" : "";

    const download = $("btn-download");
    download.href = result.pdf_url || "#";
    download.setAttribute("download", result.pdf_filename || "批改结果.pdf");

    const notice = $("r-notice");
    if (result.llm_notice) {
      notice.textContent = result.llm_notice;
      notice.classList.remove("hidden");
    } else {
      notice.classList.add("hidden");
    }

    $("r-score").textContent = score.total != null ? score.total : "—";
    $("r-score-max").textContent = score.max != null ? score.max : 60;
    $("r-grade").textContent = score.grade ? "等级 " + score.grade : "";

    $("stat-chars").querySelector("b").textContent = stats.chars != null ? stats.chars : "—";
    $("stat-paragraphs").querySelector("b").textContent = stats.paragraphs != null ? stats.paragraphs : "—";
    $("stat-annotations").querySelector("b").textContent = stats.annotations != null ? stats.annotations : "—";
    $("stat-issues").querySelector("b").textContent = stats.issues != null ? stats.issues : "—";
    $("stat-good").querySelector("b").textContent = stats.good != null ? stats.good : "—";
    $("stat-located").querySelector("b").textContent = stats.located != null ? stats.located : "—";

    $("r-comment").textContent = result.overall_comment || "暂无整体点评";

    const dims = $("r-dimensions");
    dims.innerHTML = "";
    (score.dimensions || []).forEach((d) => {
      const max = d.max || 1;
      const pct = Math.max(0, Math.min(100, Math.round((100 * (d.score || 0)) / max)));
      const row = document.createElement("div");
      row.className = "dim-row";
      row.innerHTML =
        '<div class="dim-head"><span>' + escapeHtml(d.name) + "</span><b>" +
        escapeHtml(d.score) + " / " + escapeHtml(d.max) + "</b></div>" +
        '<div class="bar"><i style="width:' + pct + '%"></i></div>' +
        (d.comment ? '<div class="dim-comment">' + escapeHtml(d.comment) + "</div>" : "");
      dims.appendChild(row);
    });

    fillList("r-strengths", result.strengths);
    fillList("r-improvements", result.improvements);
    fillList("r-next", result.next_steps);

    const revised = (result.revised_excerpt || "").trim();
    $("card-revised").classList.toggle("hidden", !revised);
    $("r-revised").textContent = revised;

    renderPages(result);

    const annotations = result.annotations || [];
    renderLegend(annotations);
    renderAnnotations(annotations);

    const paras = $("r-paragraphs");
    paras.innerHTML = "";
    const marked = result.marked_paragraphs || [];
    if (marked.length) {
      marked.forEach((html) => {
        const p = document.createElement("p");
        p.innerHTML = html;
        paras.appendChild(p);
      });
    } else {
      (result.paragraphs || []).forEach((text) => {
        const p = document.createElement("p");
        p.textContent = text;
        paras.appendChild(p);
      });
    }

    switchTab("overview");
    showStage("result");
  }

  function renderPages(result) {
    const stack = $("r-pages");
    stack.innerHTML = "";
    const annotated = result.annotated_urls && result.annotated_urls.length
      ? result.annotated_urls
      : [result.image_url || ""];
    const originals = result.original_urls && result.original_urls.length
      ? result.original_urls
      : [result.original_url || ""];
    showingOriginal = false;
    $("btn-toggle-original").textContent = "查看原图";

    annotated.forEach((url, idx) => {
      const block = document.createElement("div");
      block.className = "page-block";

      const caption = document.createElement("div");
      caption.className = "page-caption";
      caption.textContent = "第 " + (idx + 1) + " 页 / 共 " + annotated.length + " 页";

      const imgA = document.createElement("img");
      imgA.className = "img-annotated";
      imgA.src = url;
      imgA.alt = "批注后的作文原图 第 " + (idx + 1) + " 页";

      const imgO = document.createElement("img");
      imgO.className = "img-original hidden";
      imgO.src = originals[idx] || "";
      imgO.alt = "作文原图 第 " + (idx + 1) + " 页";

      block.append(caption, imgA, imgO);
      stack.appendChild(block);
    });
  }

  function fillList(id, items) {
    const ul = $(id);
    ul.innerHTML = "";
    (items || []).forEach((text) => {
      const li = document.createElement("li");
      li.textContent = text;
      ul.appendChild(li);
    });
  }

  function annotationTypeName(a) {
    const map = {
      good: "亮点",
      typo: "错别字",
      grammar: "病句",
      punctuation: "标点",
      expression: "表达",
      logic: "逻辑",
    };
    return a.label || map[a.type] || a.type || "批注";
  }

  function renderLegend(annotations) {
    const box = $("r-legend");
    box.innerHTML = "";
    if (!annotations.length) {
      box.innerHTML = '<p class="dim-comment">没有生成批注。</p>';
      return;
    }
    annotations.forEach((a) => {
      const color = safeClass(a.color_type);
      const item = document.createElement("div");
      item.className = "legend-item";
      item.innerHTML =
        '<span class="num-badge ' + color + '">' + escapeHtml(a.num) + "</span>" +
        '<div class="li-body"><div class="li-type">' + escapeHtml(annotationTypeName(a)) + "</div>" +
        '<div class="li-quote">' + escapeHtml(a.quote || "") + "</div></div>";
      item.addEventListener("click", () => {
        switchTab("details");
        const target = document.getElementById("anno-" + a.num);
        if (target) {
          target.scrollIntoView({ behavior: "smooth", block: "center" });
          target.style.boxShadow = "0 0 0 3px rgba(37,99,235,.25)";
          setTimeout(() => { target.style.boxShadow = ""; }, 1600);
        }
      });
      box.appendChild(item);
    });
  }

  function renderAnnotations(annotations) {
    const box = $("r-annotations");
    box.innerHTML = "";
    if (!annotations.length) {
      box.innerHTML = '<p class="dim-comment">没有生成批注。</p>';
      return;
    }
    annotations.forEach((a) => {
      const color = safeClass(a.color_type);
      const item = document.createElement("div");
      item.className = "anno-item " + color;
      item.id = "anno-" + a.num;
      let html =
        '<div class="anno-head">' +
        '<span class="num-badge ' + color + '">' + escapeHtml(a.num) + "</span>" +
        "<b>" + escapeHtml(annotationTypeName(a)) + "</b>" +
        '<span class="tag ' + color + '">' + (a.located ? "已定位到原图" : "未定位") + "</span>" +
        "</div>" +
        '<div class="anno-quote">「' + escapeHtml(a.quote || "") + "」</div>";
      if (a.suggestion) {
        html += '<div class="anno-suggest">建议：' + escapeHtml(a.suggestion) + "</div>";
      }
      if (a.reason) {
        html += '<div class="anno-reason">' + escapeHtml(a.reason) + "</div>";
      }
      item.innerHTML = html;
      box.appendChild(item);
    });
  }

  function switchTab(name) {
    document.querySelectorAll(".tab").forEach((tab) => {
      tab.classList.toggle("active", tab.getAttribute("data-tab") === name);
    });
    ["overview", "annotated", "details"].forEach((panel) => {
      $("panel-" + panel).classList.toggle("hidden", panel !== name);
    });
  }

  function resetToUpload() {
    stopPolling();
    currentJob = null;
    currentResult = null;
    clearPending();
    showStage("upload");
  }

  /* ---------- 事件绑定 ---------- */

  const dropzone = $("dropzone");
  const fileInput = $("file-input");

  $("btn-choose").addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => {
    addFiles(fileInput.files);
    fileInput.value = "";
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length) addFiles(files);
  });

  const btnSample = $("btn-sample");
  if (btnSample) {
    btnSample.addEventListener("click", (e) => {
      e.stopPropagation();
      runSample();
    });
  }

  $("btn-start").addEventListener("click", (e) => {
    e.stopPropagation();
    uploadFiles();
  });
  $("btn-clear").addEventListener("click", (e) => {
    e.stopPropagation();
    clearPending();
  });

  $("btn-cancel-progress").addEventListener("click", resetToUpload);
  $("btn-again").addEventListener("click", resetToUpload);
  $("btn-retry").addEventListener("click", resetToUpload);

  $("btn-toggle-original").addEventListener("click", () => {
    showingOriginal = !showingOriginal;
    $("r-pages").querySelectorAll(".img-annotated").forEach((img) => {
      img.classList.toggle("hidden", showingOriginal);
    });
    $("r-pages").querySelectorAll(".img-original").forEach((img) => {
      img.classList.toggle("hidden", !showingOriginal);
    });
    $("btn-toggle-original").textContent = showingOriginal ? "查看批注图" : "查看原图";
  });

  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => switchTab(tab.getAttribute("data-tab")));
  });
})();
