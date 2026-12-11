"""FastAPI deployment server for Rice Leaf Disease Classification."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import UnidentifiedImageError

from inference import CLASS_NAMES, DEFAULT_MODEL_PATH, RiceLeafClassifier

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    model_path = os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH))
    num_threads = int(os.environ.get("NUM_THREADS", "2"))
    _state["classifier"] = RiceLeafClassifier(model_path=model_path, num_threads=num_threads)
    yield
    _state.clear()


app = FastAPI(
    title="Rice Leaf Disease Classifier",
    description="DenseNet121 TFLite inference API for BrownSpot, Healthy, Hispa, and LeafBlast.",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_classifier() -> RiceLeafClassifier:
    clf = _state.get("classifier")
    if clf is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return clf


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Rice Leaf Disease Classifier</title>
  <style>
    :root {
      --bg: #f3f7f4;
      --surface: #ffffff;
      --surface-alt: #f8faf9;
      --border: #dce5df;
      --text: #0f1f17;
      --muted: #52665a;
      --accent: #15803d;
      --accent-hover: #166534;
      --accent-soft: #dcfce7;
      --warn: #b45309;
      --warn-soft: #fef3c7;
      --danger: #b91c1c;
      --danger-soft: #fee2e2;
      --shadow: 0 10px 30px rgba(15, 31, 23, 0.07);
      font-family: "Inter", system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--text);
      background:
        radial-gradient(circle at top right, #e2f3e8 0%, transparent 42%),
        radial-gradient(circle at bottom left, #e9f2ec 0%, transparent 40%),
        var(--bg);
      min-height: 100vh;
    }
    .shell { max-width: 980px; margin: 0 auto; padding: 28px 20px 48px; }
    .topbar {
      display: flex; align-items: center; justify-content: space-between;
      gap: 16px; margin-bottom: 24px; flex-wrap: wrap;
    }
    .brand { display: flex; align-items: center; gap: 12px; }
    .logo {
      width: 44px; height: 44px; border-radius: 12px;
      background: linear-gradient(135deg, #16a34a, #065f46);
      display: grid; place-items: center; color: #fff; font-size: 1.35rem;
      box-shadow: 0 6px 16px rgba(21, 128, 61, 0.25);
    }
    h1 { margin: 0; font-size: 1.35rem; letter-spacing: -0.02em; }
    .subtitle { margin: 2px 0 0; color: var(--muted); font-size: 0.9rem; }
    .pill {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 600;
      background: var(--surface); border: 1px solid var(--border); color: var(--muted);
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: #22c55e; }
    .grid {
      display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 20px; align-items: start;
    }
    @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 16px; padding: 22px; box-shadow: var(--shadow);
    }
    .card-title {
      margin: 0 0 14px; font-size: 0.95rem; font-weight: 700;
      text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted);
    }
    .drop {
      border: 2px dashed #bfd0c5; border-radius: 14px; padding: 28px 18px;
      text-align: center; cursor: pointer; background: var(--surface-alt);
      transition: border-color .18s ease, background .18s ease, transform .18s ease;
    }
    .drop.dragover { border-color: var(--accent); background: #ecfdf3; transform: scale(1.01); }
    .drop:hover { border-color: var(--accent); }
    .drop-icon { font-size: 2rem; margin-bottom: 8px; }
    .drop-main { font-weight: 600; font-size: 0.98rem; }
    .drop-hint { margin-top: 4px; color: var(--muted); font-size: 0.82rem; }
    .preview-wrap {
      display: none; margin-top: 14px; border: 1px solid var(--border);
      border-radius: 12px; padding: 10px; background: var(--surface-alt);
    }
    .preview-wrap.show { display: block; }
    .preview-img {
      width: 100%; max-height: 280px; object-fit: contain;
      border-radius: 8px; display: block; background: #0f1f17;
    }
    .file-meta {
      display: flex; justify-content: space-between; align-items: center;
      margin-top: 8px; font-size: 0.82rem; color: var(--muted); gap: 8px;
    }
    .actions { display: flex; gap: 10px; margin-top: 16px; }
    button {
      border: 0; border-radius: 10px; padding: 11px 16px; font-size: 0.95rem;
      font-weight: 600; cursor: pointer; transition: background .15s ease, opacity .15s ease;
    }
    .btn-primary {
      flex: 1; background: var(--accent); color: #fff;
      display: inline-flex; align-items: center; justify-content: center; gap: 8px;
    }
    .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }
    .btn-primary:disabled { opacity: 0.45; cursor: not-allowed; }
    .btn-ghost {
      background: var(--surface-alt); color: var(--text); border: 1px solid var(--border);
    }
    .btn-ghost:hover:not(:disabled) { background: #edf2ee; }
    .spinner {
      width: 16px; height: 16px; border: 2px solid rgba(255,255,255,.35);
      border-top-color: #fff; border-radius: 50%; animation: spin .7s linear infinite;
      display: none;
    }
    .spinner.show { display: inline-block; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .err {
      margin-top: 12px; padding: 10px 12px; border-radius: 10px;
      background: var(--danger-soft); color: var(--danger);
      font-size: 0.88rem; display: none;
    }
    .err.show { display: block; }
    .empty-state {
      text-align: center; padding: 42px 16px; color: var(--muted);
    }
    .empty-state strong { display: block; color: var(--text); margin-bottom: 6px; }
    .result-box { display: none; }
    .result-box.show { display: block; }
    .verdict {
      display: flex; align-items: center; justify-content: space-between;
      gap: 12px; padding: 14px 16px; border-radius: 12px; margin-bottom: 16px;
    }
    .verdict.healthy { background: var(--accent-soft); color: #14532d; }
    .verdict.disease { background: var(--warn-soft); color: #78350f; }
    .verdict-label { font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; opacity: .8; }
    .verdict-name { font-size: 1.4rem; font-weight: 800; letter-spacing: -0.02em; }
    .verdict-conf { text-align: right; }
    .verdict-conf strong { font-size: 1.35rem; display: block; }
    .verdict-conf span { font-size: 0.78rem; opacity: .8; }
    .advice {
      background: var(--surface-alt); border-left: 3px solid var(--accent);
      padding: 10px 12px; border-radius: 0 10px 10px 0;
      font-size: 0.88rem; color: var(--muted); line-height: 1.45; margin-bottom: 18px;
    }
    .prob-row { margin-bottom: 11px; }
    .prob-head { display: flex; justify-content: space-between; font-size: 0.88rem; font-weight: 600; margin-bottom: 4px; }
    .bar-wrap { background: #e5ece7; border-radius: 999px; height: 9px; overflow: hidden; }
    .bar { height: 100%; border-radius: 999px; background: #94a3b8; transition: width .35s ease; }
    .bar.top { background: var(--accent); }
    .history { margin-top: 20px; display: none; }
    .history.show { display: block; }
    .history-list { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 10px; }
    .hist-item {
      display: flex; align-items: center; gap: 10px; padding: 8px;
      border: 1px solid var(--border); border-radius: 10px; background: var(--surface-alt);
    }
    .hist-item img { width: 42px; height: 42px; border-radius: 6px; object-fit: cover; }
    .hist-item strong { display: block; font-size: 0.86rem; }
    .hist-item span { font-size: 0.76rem; color: var(--muted); }
  </style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="logo">&#127806;</div>
        <div>
          <h1>Rice Leaf Disease Classifier</h1>
          <p class="subtitle">DenseNet121 TFLite &middot; BrownSpot, Healthy, Hispa &amp; LeafBlast</p>
        </div>
      </div>
      <div class="pill"><span class="dot"></span> Model Ready &middot; <a href="/docs" style="color:inherit;text-decoration:none;">API Docs</a></div>
    </header>

    <div class="grid">
      <section class="card">
        <h2 class="card-title">1. Upload Leaf Image</h2>
        <div id="drop" class="drop">
          <input id="file" type="file" accept="image/*" hidden />
          <div class="drop-icon">&#128247;</div>
          <div class="drop-main">Drop image here, click to browse, or paste (Ctrl+V)</div>
          <div class="drop-hint">Supports JPG, PNG, WEBP up to 10 MB</div>
        </div>
        <div id="previewWrap" class="preview-wrap">
          <img id="preview" class="preview-img" alt="Selected rice leaf preview" />
          <div class="file-meta">
            <span id="fileName"></span>
            <span id="fileSize"></span>
          </div>
        </div>
        <div class="actions">
          <button id="btn" class="btn-primary" disabled>
            <span id="spinner" class="spinner"></span>
            <span id="btnText">Analyze Leaf</span>
          </button>
          <button id="clearBtn" class="btn-ghost" type="button" disabled>Clear</button>
        </div>
        <div id="err" class="err"></div>
      </section>

      <section class="card">
        <h2 class="card-title">2. Diagnosis</h2>
        <div id="emptyState" class="empty-state">
          <strong>No leaf analyzed yet</strong>
          Upload a clear photo of a rice leaf to view class probabilities and inference latency.
        </div>
        <div id="resultBox" class="result-box">
          <div id="verdict" class="verdict">
            <div>
              <div class="verdict-label">Predicted Class</div>
              <div id="verdictName" class="verdict-name"></div>
            </div>
            <div class="verdict-conf">
              <strong id="verdictConf"></strong>
              <span id="latency"></span>
            </div>
          </div>
          <div id="advice" class="advice"></div>
          <div id="probs"></div>
        </div>
      </section>
    </div>

    <section id="historyCard" class="card history">
      <h2 class="card-title">Recent Scans (This Session)</h2>
      <div id="historyList" class="history-list"></div>
    </section>
  </div>

  <script>
    const ADVICE = {
      Healthy: "Leaf appears healthy with no visible disease lesions. Continue routine field monitoring and balanced fertilization.",
      BrownSpot: "Brown Spot (Bipolaris oryzae): Look for oval brown lesions with yellow halos. Check soil potassium/nitrogen balance and avoid water stress.",
      Hispa: "Rice Hispa (Dicladispa armigera): Characterized by white parallel feeding streaks on leaves. Inspect for adult beetles or grubs and remove grassy weeds.",
      LeafBlast: "Leaf Blast (Magnaporthe oryzae): Diamond/spindle-shaped lesions with gray centers. Avoid excess nitrogen and consider resistant varieties or targeted fungicide."
    };

    const fileIn = document.getElementById('file');
    const drop = document.getElementById('drop');
    const btn = document.getElementById('btn');
    const clearBtn = document.getElementById('clearBtn');
    const btnText = document.getElementById('btnText');
    const spinner = document.getElementById('spinner');
    const previewWrap = document.getElementById('previewWrap');
    const preview = document.getElementById('preview');
    const fileNameEl = document.getElementById('fileName');
    const fileSizeEl = document.getElementById('fileSize');
    const emptyState = document.getElementById('emptyState');
    const resultBox = document.getElementById('resultBox');
    const verdict = document.getElementById('verdict');
    const verdictName = document.getElementById('verdictName');
    const verdictConf = document.getElementById('verdictConf');
    const latency = document.getElementById('latency');
    const advice = document.getElementById('advice');
    const probsEl = document.getElementById('probs');
    const errEl = document.getElementById('err');
    const historyCard = document.getElementById('historyCard');
    const historyList = document.getElementById('historyList');

    let selected = null;
    let previewUrl = null;
    const scans = [];

    function showError(msg) {
      errEl.textContent = msg || '';
      errEl.classList.toggle('show', Boolean(msg));
    }

    function selectFile(file) {
      showError('');
      if (!file) return;
      if (!file.type.startsWith('image/')) {
        showError('Please select a valid image file (JPG, PNG, WEBP).');
        return;
      }
      if (file.size > 10 * 1024 * 1024) {
        showError('Image exceeds the 10 MB upload limit.');
        return;
      }
      selected = file;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(file);
      preview.src = previewUrl;
      fileNameEl.textContent = file.name;
      fileSizeEl.textContent = (file.size / 1024).toFixed(1) + ' KB';
      previewWrap.classList.add('show');
      btn.disabled = false;
      clearBtn.disabled = false;
    }

    drop.onclick = () => fileIn.click();
    fileIn.onchange = () => selectFile(fileIn.files[0]);

    drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('dragover'); });
    drop.addEventListener('dragleave', () => drop.classList.remove('dragover'));
    drop.addEventListener('drop', (e) => {
      e.preventDefault();
      drop.classList.remove('dragover');
      if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
    });

    window.addEventListener('paste', (e) => {
      const items = e.clipboardData?.items || [];
      for (const item of items) {
        if (item.type.startsWith('image/')) {
          selectFile(item.getAsFile());
          break;
        }
      }
    });

    clearBtn.onclick = () => {
      selected = null;
      fileIn.value = '';
      previewWrap.classList.remove('show');
      btn.disabled = true;
      clearBtn.disabled = true;
      showError('');
    };

    btn.onclick = async () => {
      if (!selected) return;
      btn.disabled = true;
      clearBtn.disabled = true;
      spinner.classList.add('show');
      btnText.textContent = 'Analyzing...';
      showError('');

      const fd = new FormData();
      fd.append('file', selected);

      try {
        const res = await fetch('/predict', { method: 'POST', body: fd });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Prediction failed');

        emptyState.style.display = 'none';
        resultBox.classList.add('show');

        const isHealthy = data.predicted_class === 'Healthy';
        verdict.className = 'verdict ' + (isHealthy ? 'healthy' : 'disease');
        verdictName.textContent = data.predicted_class;
        verdictConf.textContent = (data.confidence * 100).toFixed(1) + '%';
        latency.textContent = data.inference_ms + ' ms';
        advice.textContent = ADVICE[data.predicted_class] || '';

        probsEl.innerHTML = Object.entries(data.probabilities)
          .sort((a, b) => b[1] - a[1])
          .map(([cls, p], idx) => `
            <div class="prob-row">
              <div class="prob-head"><span>${cls}</span><span>${(p * 100).toFixed(1)}%</span></div>
              <div class="bar-wrap"><div class="bar ${idx === 0 ? 'top' : ''}" style="width:${(p * 100).toFixed(1)}%"></div></div>
            </div>
          `).join('');

        scans.unshift({
          img: previewUrl,
          cls: data.predicted_class,
          conf: (data.confidence * 100).toFixed(1) + '%',
          ms: data.inference_ms + ' ms'
        });
        if (scans.length > 6) scans.pop();
        historyCard.classList.add('show');
        historyList.innerHTML = scans.map((s) => `
          <div class="hist-item">
            <img src="${s.img}" alt="${s.cls}" />
            <div><strong>${s.cls} (${s.conf})</strong><span>${s.ms}</span></div>
          </div>
        `).join('');
      } catch (e) {
        showError(e.message);
      } finally {
        spinner.classList.remove('show');
        btnText.textContent = 'Analyze Leaf';
        btn.disabled = !selected;
        clearBtn.disabled = !selected;
      }
    };
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _HTML_PAGE


@app.get("/health")
def health() -> dict[str, Any]:
    clf = _get_classifier()
    return {
        "status": "ok",
        "model_loaded": True,
        "model_path": str(clf.model_path.name),
        "classes": CLASS_NAMES,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    clf = _get_classifier()
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 10 MB limit.")
    try:
        return clf.predict_bytes(data)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
