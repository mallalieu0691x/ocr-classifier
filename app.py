import os
import io
import json
import re
import uuid
import time
from typing import List, Tuple, Optional, Dict

import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

from PIL import Image, ImageSequence
import pytesseract
from pytesseract import Output
import joblib

# ---------------- Config ----------------
MODEL_PATH = os.environ.get("MODEL_PATH", "best_model.pkl")
DEFAULT_LANG = os.environ.get("OCR_LANG", "eng")
TESSERACT_CMD = os.environ.get("TESSERACT_CMD")  # optional path override
SAVE_OCR_JSON = os.environ.get("SAVE_OCR_JSON", "true").lower() == "true"
OCR_JSON_DIR = os.environ.get("OCR_JSON_DIR", "./_ocr_json_api")

os.makedirs(OCR_JSON_DIR, exist_ok=True)

# ---------------- OCR Helpers ----------------
IMAGE_EXTS = {".tif", ".tiff"}

def _ensure_tesseract():
    if TESSERACT_CMD:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    else:
        # Common Linux path fallback not required; apt package exposes on PATH
        pass

def _union_bbox(boxes: List[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    if not boxes:
        return (0, 0, 0, 0)
    xs = [x for x, _, _, _ in boxes]
    ys = [y for _, y, _, _ in boxes]
    xe = [x + w for x, _, w, _ in boxes]
    ye = [y + h for _, y, _, h in boxes]
    x0, y0, x1, y1 = min(xs), min(ys), max(xe), max(ye)
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))

def _ocr_page_to_simple_json(img: Image.Image, page_index: int, lang: str, config: Optional[str]) -> Dict:
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    data = pytesseract.image_to_data(img, lang=lang, config=config or "", output_type=Output.DICT)
    n = len(data["text"])
    words = []
    line_groups: Dict[Tuple[int, int, int], List[int]] = {}
    for i in range(n):
        text = (data["text"][i] or "").strip()
        raw_conf = data["conf"][i]
        try:
            conf = float(raw_conf) if raw_conf not in ("", "-1") else -1.0
        except ValueError:
            conf = -1.0
        if not text or conf < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        blk, par, ln = data["block_num"][i], data["par_num"][i], data["line_num"][i]
        words.append({
            "text": text,
            "bbox": [int(x), int(y), int(w), int(h)],
            "confidence": conf,
            "block_num": int(blk),
            "par_num": int(par),
            "line_num": int(ln),
            "word_index": i
        })
        line_groups.setdefault((int(blk), int(par), int(ln)), []).append(i)

    lines = []
    for (blk, par, ln), idxs in line_groups.items():
        idxs_sorted = sorted(idxs, key=lambda j: data["left"][j])
        line_text = " ".join([(data["text"][j] or "").strip()
                              for j in idxs_sorted if (data["text"][j] or "").strip()])
        boxes = [(int(data["left"][j]), int(data["top"][j]),
                  int(data["width"][j]), int(data["height"][j])) for j in idxs_sorted]
        bbox = _union_bbox(boxes)
        confs = []
        for j in idxs_sorted:
            try:
                cj = float(data["conf"][j]) if data["conf"][j] not in ("", "-1") else None
            except ValueError:
                cj = None
            if cj is not None:
                confs.append(cj)
        avg_conf = sum(confs) / len(confs) if confs else -1.0
        lines.append({
            "text": line_text,
            "bbox": [bbox[0], bbox[1], bbox[2], bbox[3]],
            "confidence": avg_conf,
            "block_num": blk,
            "par_num": par,
            "line_num": ln
        })
    w, h = img.size
    return {
        "page_index": page_index,
        "width": w,
        "height": h,
        "lines": lines,
        "words": words
    }

def ocr_bytes_to_json_dict(raw: bytes, filename: str, lang: str, config: Optional[str]) -> Dict:
    with Image.open(io.BytesIO(raw)) as im:
        pages = []
        for i, frame in enumerate(ImageSequence.Iterator(im)):
            pages.append(_ocr_page_to_simple_json(frame, i, lang, config))
    return {
        "schema": "simple-ocr-json/v1",
        "filename": filename,
        "num_pages": len(pages),
        "lang": lang,
        "pages": pages
    }

# ---------------- Text Extraction ----------------
_token_re = re.compile(r"\b\w+\b", flags=re.UNICODE)

def _tokenize_to_words(text: str) -> List[str]:
    return _token_re.findall((text or "").lower())

def extract_words_from_ocr_json(data: Dict) -> List[str]:
    words = []
    try:
        for page in data.get("pages", []):
            for w in page.get("words", []):
                words.extend(_tokenize_to_words(w.get("text", "")))
            for ln in page.get("lines", []):
                words.extend(_tokenize_to_words(ln.get("text", "")))
    except Exception:
        pass
    if not words and isinstance(data.get("text"), str):
        words = _tokenize_to_words(data["text"])
    return words

# ---------------- Model Loading ----------------
MODEL = None
MODEL_LOAD_ERROR = None
MODEL_LAST_LOADED = None

def load_model():
    global MODEL, MODEL_LOAD_ERROR, MODEL_LAST_LOADED
    if MODEL is not None:
        return MODEL
    if not os.path.exists(MODEL_PATH):
        MODEL_LOAD_ERROR = f"Model not found at {MODEL_PATH}"
        raise FileNotFoundError(MODEL_LOAD_ERROR)
    MODEL = joblib.load(MODEL_PATH)
    MODEL_LAST_LOADED = time.time()
    return MODEL

def classify_text(model, text: str) -> Tuple[str, Optional[float]]:
    pred = model.predict([text])[0]
    conf = None
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba([text])[0]
            conf = float(np.max(proba))
        elif hasattr(model, "decision_function"):
            scores = model.decision_function([text])
            scores = np.atleast_2d(scores)
            e = np.exp(scores - scores.max(axis=1, keepdims=True))
            softmax = e / e.sum(axis=1, keepdims=True)
            conf = float(softmax.max())
    except Exception:
        conf = None
    return pred, conf

# ---------------- FastAPI App ----------------
app = FastAPI(title="OCR + Document Classifier", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
    allow_credentials=True
)

@app.on_event("startup")
def startup_event():
    _ensure_tesseract()
    try:
        load_model()
        print(f"[INIT] Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"[INIT] Model load failed: {e}")

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_path": MODEL_PATH,
        "tesseract_cmd": getattr(pytesseract.pytesseract, "tesseract_cmd", "PATH"),
        "last_loaded": MODEL_LAST_LOADED
    }

@app.post("/api/classify")
async def classify_endpoint(
    file: UploadFile = File(...),
    lang: str = Form(DEFAULT_LANG),
    tess_config: str = Form("")
):
    filename = file.filename or "upload.tif"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"File must be TIF/TIFF. Got {ext}")

    data_bytes = await file.read()

    try:
        model = load_model()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model load error: {e}")

    try:
        ocr_json = ocr_bytes_to_json_dict(data_bytes, filename, lang, tess_config or None)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR failed: {e}")

    words = extract_words_from_ocr_json(ocr_json)
    if not words:
        raise HTTPException(status_code=422, detail="No text extracted from image.")
    text = " ".join(words)

    pred, conf = classify_text(model, text)

    json_path = None
    if SAVE_OCR_JSON:
        uid = uuid.uuid4().hex
        json_path = os.path.join(OCR_JSON_DIR, f"{os.path.splitext(filename)[0]}_{uid}.json")
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(ocr_json, f, ensure_ascii=False, indent=2)
        except Exception:
            json_path = None

    return {
        "filename": filename,
        "predicted_category": pred,
        "confidence": (round(conf, 4) if isinstance(conf, float) else None),
        "word_count": len(words),
        "saved_json": json_path
    }

@app.post("/api/batch")
async def batch_classify(
    files: List[UploadFile] = File(...),
    lang: str = Form(DEFAULT_LANG),
    tess_config: str = Form("")
):
    try:
        model = load_model()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model load error: {e}")

    results = []
    for f in files:
        name = f.filename
        ext = os.path.splitext(name)[1].lower()
        if ext not in IMAGE_EXTS:
            results.append({"filename": name, "error": "Unsupported extension"})
            continue
        raw = await f.read()
        try:
            ocr_json = ocr_bytes_to_json_dict(raw, name, lang, tess_config or None)
            words = extract_words_from_ocr_json(ocr_json)
            if not words:
                results.append({"filename": name, "error": "No text"})
                continue
            text = " ".join(words)
            pred, conf = classify_text(model, text)
            json_path = None
            if SAVE_OCR_JSON:
                uid = uuid.uuid4().hex
                json_path = os.path.join(OCR_JSON_DIR, f"{os.path.splitext(name)[0]}_{uid}.json")
                with open(json_path, "w", encoding="utf-8") as jf:
                    json.dump(ocr_json, jf, ensure_ascii=False, indent=2)
            results.append({
                "filename": name,
                "predicted_category": pred,
                "confidence": (round(conf, 4) if isinstance(conf, float) else None),
                "word_count": len(words),
                "saved_json": json_path
            })
        except Exception as e:
            results.append({"filename": name, "error": str(e)})
    return {"count": len(results), "results": results}

_HTML_PAGE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>OCR + Classifier</title>
<style>
:root { --bg:#0f172a; --fg:#e2e8f0; --muted:#94a3b8; --accent:#22c55e; --warn:#f59e0b; --err:#ef4444; }
html,body{height:100%}
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,Arial;background:#0b1220;color:var(--fg);margin:0}
.container{max-width:960px;margin:24px auto;padding:0 16px}
.card{background:var(--bg);border:1px solid #1f2937;border-radius:10px;padding:16px;margin-bottom:16px}
h1{font-size:22px;margin:8px 0 12px}
h2{font-size:18px;margin:0 0 8px}
label{display:block;margin:10px 0 6px}
input,button{padding:8px 10px;border-radius:8px;border:1px solid #334155;background:#0b1220;color:var(--fg)}
button{cursor:pointer;background:#2563eb;border-color:#2563eb}
button:disabled{opacity:.6;cursor:not-allowed}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;margin-left:8px}
.ok{background:#115e59}
.warn{background:#7c2d12}
.mono{font-family:ui-monospace,Consolas,monospace}
pre{white-space:pre-wrap;background:#0a0f1a;border:1px solid #1f2937;border-radius:8px;padding:10px;overflow:auto}
hr{border:none;border-top:1px solid #1f2937;margin:16px 0}
.small{color:var(--muted);font-size:12px}
.table{width:100%;border-collapse:collapse;margin-top:8px}
.table th,.table td{border:1px solid #1f2937;padding:6px 8px;text-align:left;font-size:14px}
a{color:#60a5fa;text-decoration:none}
a:hover{text-decoration:underline}
</style>
</head>
<body>
<div class="container">
  <div class="card">
    <h1>Upload TIF → OCR → Classify <span class="small">(<a href="/docs" target="_blank">Swagger</a>)</span></h1>
    <div id="status" class="small">Loading health...</div>
  </div>

  <div class="card">
    <h2>Single file</h2>
    <form id="f1">
      <label>File (TIF/TIFF)</label>
      <input type="file" name="file" accept=".tif,.tiff" required>
      <div style="display:flex;gap:12px;margin-top:8px;flex-wrap:wrap">
        <label>Language <input type="text" name="lang" value="eng" style="margin-left:8px"></label>
        <label>Extra config <input type="text" name="tess_config" placeholder="--oem 1 --psm 6" style="margin-left:8px;width:280px"></label>
      </div>
      <div style="margin-top:10px">
        <button id="b1" type="submit">Classify</button>
      </div>
    </form>
    <div id="out1" style="margin-top:12px"></div>
  </div>

  <div class="card">
    <h2>Batch files</h2>
    <form id="f2">
      <label>Files (TIF/TIFF)</label>
      <input type="file" name="files" accept=".tif,.tiff" multiple required>
      <div style="display:flex;gap:12px;margin-top:8px;flex-wrap:wrap">
        <label>Language <input type="text" name="lang" value="eng" style="margin-left:8px"></label>
        <label>Extra config <input type="text" name="tess_config" placeholder="--oem 1 --psm 6" style="margin-left:8px;width:280px"></label>
      </div>
      <div style="margin-top:10px">
        <button id="b2" type="submit">Batch classify</button>
      </div>
    </form>
    <div id="out2" style="margin-top:12px"></div>
  </div>

  <div class="card small">
    Tips:
    <ul>
      <li>Install Tesseract and set env var TESSERACT_CMD if not on PATH (Windows: C:\\Program Files\\Tesseract-OCR\\tesseract.exe).</li>
      <li>Model path is configurable via env var MODEL_PATH. Place best_model.pkl beside app.py by default.</li>
      <li>Swagger at <a href="/docs" target="_blank">/docs</a></li>
    </ul>
  </div>
</div>

<script>
const el = (id)=>document.getElementById(id);
const fmtConf = (v)=> (v==null || v===undefined) ? "N/A" : (typeof v==="number" ? (v*100).toFixed(1)+"%" : v);

async function loadHealth() {
  try {
    const r = await fetch('/health');
    const j = await r.json();
    const ok = r.ok && j.model_loaded;
    el('status').innerHTML = [
      'Status: ' + (r.ok ? '<span class="badge ok">OK</span>' : '<span class="badge warn">DOWN</span>'),
      'Model loaded: ' + (j.model_loaded ? 'Yes' : '<span class="badge warn">No</span>'),
      'Model path: <span class="mono">' + (j.model_path || '') + '</span>',
      'Tesseract: <span class="mono">' + (j.tesseract_cmd || 'PATH') + '</span>'
    ].join(' • ');
  } catch (e) {
    el('status').innerHTML = 'Status: <span class="badge warn">DOWN</span> Unable to reach /health';
  }
}

function renderSingleResult(j) {
  if (j.detail) {
    el('out1').innerHTML = '<div class="small" style="color:#ef4444">Error: ' + (j.detail || 'Unknown') + '</div>';
    return;
  }
  el('out1').innerHTML = `
    <div>Predicted: <b>${j.predicted_category}</b> • Confidence: <b>${fmtConf(j.confidence)}</b></div>
    <div class="small">Filename: <span class="mono">${j.filename}</span> • Words: ${j.word_count}</div>
    ${j.saved_json ? ('<div class="small">Saved OCR JSON: <span class="mono">'+ j.saved_json +'</span></div>') : ''}
    <hr>
    <pre class="mono">${JSON.stringify(j, null, 2)}</pre>
  `;
}

function renderBatchResult(j) {
  if (!j || !j.results) {
    el('out2').innerHTML = '<div class="small" style="color:#ef4444">No results</div>';
    return;
  }
  let rows = j.results.map(r => `
    <tr>
      <td>${r.filename || '-'}</td>
      <td>${r.error ? '<span style="color:#ef4444">'+r.error+'</span>' : (r.predicted_category || '-')}</td>
      <td>${r.error ? '-' : fmtConf(r.confidence)}</td>
      <td>${r.error ? '-' : (r.word_count ?? '-')}</td>
      <td class="mono small">${r.saved_json || ''}</td>
    </tr>
  `).join('');
  el('out2').innerHTML = `
    <div>Total: ${j.count}</div>
    <table class="table">
      <thead><tr><th>File</th><th>Prediction / Error</th><th>Conf</th><th>Words</th><th>Saved JSON</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <hr>
    <pre class="mono">${JSON.stringify(j, null, 2)}</pre>
  `;
}

document.getElementById('f1').addEventListener('submit', async (e)=>{
  e.preventDefault();
  const btn = el('b1'); btn.disabled = true; el('out1').textContent = 'Processing...';
  try {
    const fd = new FormData(e.target);
    const r = await fetch('/api/classify', { method:'POST', body: fd });
    const j = await r.json();
    renderSingleResult(j);
  } catch (err) {
    el('out1').innerHTML = '<div class="small" style="color:#ef4444">Request failed: '+ (err && err.message ? err.message : err) +'</div>';
  } finally {
    btn.disabled = false;
  }
});

document.getElementById('f2').addEventListener('submit', async (e)=>{
  e.preventDefault();
  const btn = el('b2'); btn.disabled = true; el('out2').textContent = 'Processing...';
  try {
    const fd = new FormData(e.target);
    const r = await fetch('/api/batch', { method:'POST', body: fd });
    const j = await r.json();
    renderBatchResult(j);
  } catch (err) {
    el('out2').innerHTML = '<div class="small" style="color:#ef4444">Request failed: '+ (err && err.message ? err.message : err) +'</div>';
  } finally {
    btn.disabled = false;
  }
});

loadHealth();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def root_page():
    return _HTML_PAGE

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)