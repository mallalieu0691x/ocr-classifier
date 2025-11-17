"""
OCR + Document Classifier (GUI + API)
- Upload TIF/TIFF → OCR → classify.
- Optional original_category for match (0/1), confidence shown in %.
- Threshold panel in UI (default 80%) computes TP/FP/TN/FN and accuracy (not saved).
- CSV download (Original Filename, Original Category, Predicted Category, Match, Confidence).
- In-memory history + persistent JSONL history with absolute paths when using server directory run.
- Server Directory Run: process a server-side directory (remembers absolute paths) with optional ground-truth CSV.
"""

import os
import io
import re
import json
import time
import uuid
from typing import List, Tuple, Optional, Dict
import hashlib
from datetime import datetime
import csv

import numpy as np
import joblib
from PIL import Image, ImageSequence
import pytesseract
from pytesseract import Output

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from pydantic import BaseModel

import uvicorn

# ---------------- Config ----------------
MODEL_PATH = os.environ.get("MODEL_PATH", "best_model.pkl")
DEFAULT_LANG = os.environ.get("OCR_LANG", "eng")
# Set Tesseract path for Windows - adjust if your installation is elsewhere
TESSERACT_CMD = os.environ.get("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
SAVE_OCR_JSON = os.environ.get("SAVE_OCR_JSON", "true").lower() == "true"
OCR_JSON_DIR = os.environ.get("OCR_JSON_DIR", "./_ocr_json_api")

HISTORY_DIR = os.environ.get("HISTORY_DIR", "./_history")
HISTORY_PATH = os.path.join(HISTORY_DIR, "api_history.jsonl")
MAX_HISTORY = int(os.environ.get("MAX_HISTORY", "500"))

# Map Windows host paths -> container paths (set in docker-compose)
PATH_MAP_FROM = os.environ.get("PATH_MAP_FROM", "")  # e.g. C:\Users\yash
PATH_MAP_TO = os.environ.get("PATH_MAP_TO", "")      # e.g. /host

os.makedirs(OCR_JSON_DIR, exist_ok=True)
os.makedirs(HISTORY_DIR, exist_ok=True)

# ---------------- In-memory History ----------------
_HISTORY: List[Dict] = []

def _push_history(item: Dict):
    item = dict(item)
    # strip fields we don't want to persist in history
    item.pop("saved_json", None)
    item.pop("abs_path", None)
    item["ts"] = time.time()
    _HISTORY.append(item)
    if len(_HISTORY) > MAX_HISTORY:
        del _HISTORY[: len(_HISTORY) - MAX_HISTORY]
    try:
        with open(HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    except Exception:
        pass

# ---------------- OCR Helpers ----------------
IMAGE_EXTS = {".tif", ".tiff"}
_token_re = re.compile(r"\b\w+\b", flags=re.UNICODE)

def _ensure_tesseract():
    """Configure Tesseract executable path."""
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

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

# ---------------- Server Directory Mapping + Run ----------------

EXPECTED_MAPPING_PATH = os.path.join(HISTORY_DIR, "expected_mapping.json")
SERVER_RUNS_DIR = os.path.join(HISTORY_DIR, "server_runs")
os.makedirs(SERVER_RUNS_DIR, exist_ok=True)

_EXPECTED_MAPPING: Dict = {}
_LAST_SERVER_RUN: Dict = {}

def _is_tif(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in IMAGE_EXTS

def _sha1_of_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def _now_iso() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")

class TestMappingScanReq(BaseModel):
    root_dir: str
    hash: Optional[bool] = True
    persist: Optional[bool] = True
    recursive: Optional[bool] = False

class ServerRunReq(BaseModel):
    uncategorized_dir: str
    save_csv: Optional[bool] = True

def _map_incoming_path(p: str) -> str:
    """
    Map a Windows-style host path to a container path using PATH_MAP_FROM/TO.
    No-op if mapping is not configured.
    """
    if not p:
        return p
    q = p.strip().strip('"').strip("'")
    # Normalize to forward slashes for prefix check
    q_norm = q.replace("\\", "/")
    pf = (PATH_MAP_FROM or "").replace("\\", "/").rstrip("/")
    if pf and q_norm.lower().startswith(pf.lower()):
        rest = q_norm[len(pf):]
        if rest and not rest.startswith("/"):
            rest = "/" + rest
        return (PATH_MAP_TO or "").rstrip("/") + rest
    return q

def _validate_dir(path: str) -> str:
    # Map Windows host path (from UI) to container path if configured
    mapped = _map_incoming_path(path)
    p = os.path.abspath(os.path.expanduser(mapped))
    if not os.path.exists(p):
        raise HTTPException(status_code=400, detail=f"Directory not found: {p}")
    if not os.path.isdir(p):
        raise HTTPException(status_code=400, detail=f"Not a directory: {p}")
    return p

def _scan_test_dataset(req: TestMappingScanReq) -> Dict:
    root = _validate_dir(req.root_dir)
    files = []  # (basename, relpath, sha1, category, abs_path)
    basename_counts: Dict[str, int] = {}

    # Categories are first-level subdirectories under root
    try:
        categories = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cannot list root: {e}")

    for cat in categories:
        cat_dir = os.path.join(root, cat)
        try:
            if req.recursive:
                for dirpath, _, filenames in os.walk(cat_dir):
                    for fn in filenames:
                        if not _is_tif(fn):
                            continue
                        abs_path = os.path.join(dirpath, fn)
                        rel_from_cat = os.path.relpath(abs_path, root)
                        sha1 = _sha1_of_file(abs_path) if req.hash else None
                        files.append((fn, rel_from_cat.replace("\\", "/"), sha1, cat, abs_path))
                        basename_counts[fn] = basename_counts.get(fn, 0) + 1
            else:
                for fn in os.listdir(cat_dir):
                    if not _is_tif(fn):
                        continue
                    abs_path = os.path.join(cat_dir, fn)
                    rel_from_cat = os.path.join(cat, fn)
                    sha1 = _sha1_of_file(abs_path) if req.hash else None
                    files.append((fn, rel_from_cat.replace("\\", "/"), sha1, cat, abs_path))
                    basename_counts[fn] = basename_counts.get(fn, 0) + 1
        except Exception as e:
            # Skip unreadable category with warning
            pass

    by_basename: Dict[str, str] = {b: None for b, c in basename_counts.items() if c == 1}
    collisions: Dict[str, List[str]] = {b: [] for b, c in basename_counts.items() if c > 1}
    by_relpath: Dict[str, str] = {}
    by_hash: Dict[str, str] = {}

    for (bn, relp, sha1, cat, _) in files:
        if bn in by_basename and by_basename[bn] is None:
            by_basename[bn] = cat
        if bn in collisions:
            if cat not in collisions[bn]:
                collisions[bn].append(cat)
        by_relpath[relp] = cat
        if sha1:
            by_hash[sha1] = cat

    # Remove None placeholders
    by_basename = {k: v for k, v in by_basename.items() if v is not None}

    mapping = {
        "root_dir": root,
        "by_basename": by_basename,
        "collisions": collisions,
        "by_relpath": by_relpath,
        "by_hash": by_hash,
        "total_files": len(files),
        "unique_basenames": len(by_basename),
        "collision_basenames": len(collisions),
        "created_at": _now_iso(),
    }

    global _EXPECTED_MAPPING
    _EXPECTED_MAPPING = mapping
    persisted_path = None
    if req.persist:
        try:
            with open(EXPECTED_MAPPING_PATH, "w", encoding="utf-8") as f:
                json.dump(mapping, f, ensure_ascii=False, indent=2)
            persisted_path = os.path.abspath(EXPECTED_MAPPING_PATH)
        except Exception:
            persisted_path = None

    return {
        "ok": True,
        "root_dir": root,
        "n_categories": len(categories),
        "total_files": len(files),
        "unique_basenames": len(by_basename),
        "collision_basenames": len(collisions),
        "by_hash_count": len(by_hash),
        "persisted_path": persisted_path,
    }

def _ensure_mapping_loaded() -> None:
    global _EXPECTED_MAPPING
    if _EXPECTED_MAPPING:
        return
    # try loading persisted mapping
    try:
        if os.path.exists(EXPECTED_MAPPING_PATH):
            with open(EXPECTED_MAPPING_PATH, "r", encoding="utf-8") as f:
                _EXPECTED_MAPPING = json.load(f)
    except Exception:
        _EXPECTED_MAPPING = {}

def _predict_text_for_file(abs_path: str, lang: str = DEFAULT_LANG, tess_config: Optional[str] = None) -> Tuple[str, Optional[float]]:
    with open(abs_path, "rb") as f:
        raw = f.read()
    ocr_json = ocr_bytes_to_json_dict(raw, os.path.basename(abs_path), lang, tess_config)
    words = extract_words_from_ocr_json(ocr_json)
    if not words:
        raise RuntimeError("No text extracted")
    text = " ".join(words)
    model = load_model()
    return classify_text(model, text)

def _lookup_expected(filename: str, abs_path: str) -> Tuple[Optional[str], Optional[str]]:
    # Returns (expected_category, reason_if_missing)
    mapping = _EXPECTED_MAPPING or {}
    if not mapping:
        return None, "mapping_not_loaded"
    # Earlier logic: use unique basename mapping only
    if filename in mapping.get("by_basename", {}):
        return mapping["by_basename"][filename], None
    # Ambiguity check
    if filename in mapping.get("collisions", {}):
        return None, "ambiguous_basename"
    return None, "no_expected"

def _write_csv(run_id: str, rows: List[Dict], summary: Optional[Dict] = None) -> str:
    csv_path = os.path.join(SERVER_RUNS_DIR, f"server_run_{run_id}.csv")
    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)

            # Per-file rows (only required columns; confidence as percentage)
            w.writerow(["filename", "expected", "predicted", "match", "confidence"])
            for r in rows:
                conf = r.get("confidence")
                conf_str = f"{float(conf)*100:.1f}%" if isinstance(conf, (int, float)) else ""
                w.writerow([
                    r.get("filename") or "",
                    r.get("expected") or "",
                    r.get("predicted") or "",
                    r.get("match") if r.get("match") is not None else "",
                    conf_str
                ])

            # Summary block (structured; percentages formatted)
            if summary:
                def pct(val: Optional[float], digits: int = 2) -> str:
                    if isinstance(val, (int, float)):
                        return f"{val*100:.{digits}f}%"
                    return ""

                w.writerow([])
                w.writerow(["Threshold Summary"])
                # threshold displayed in %
                thr = summary.get("threshold")
                w.writerow(["threshold_percent", pct(thr, 0) or (f"{int(round((thr or 0)*100))}%")])
                w.writerow(["evaluated_count", summary.get("evaluated_count", 0)])
                w.writerow(["accuracy", pct(summary.get("accuracy"), 2) or ""])
                w.writerow(["tp", summary.get("tp", 0)])
                w.writerow(["fp", summary.get("fp", 0)])
                w.writerow(["tn", summary.get("tn", 0)])
                w.writerow(["fn", summary.get("fn", 0)])

        return os.path.abspath(csv_path)
    except Exception:
        return None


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
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    _ensure_tesseract()
    try:
        load_model()
        print(f"[INIT] Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"[INIT] Model load failed: {e}")
    yield
    # Shutdown (if needed)

app = FastAPI(title="OCR + Document Classifier", version="1.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_headers=["*"],
    allow_methods=["*"],
    allow_credentials=True
)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_path": MODEL_PATH,
        "tesseract_cmd": getattr(pytesseract.pytesseract, "tesseract_cmd", "PATH"),
        "last_loaded": MODEL_LAST_LOADED,
        "ocr_json_dir": OCR_JSON_DIR,
        "history_path": HISTORY_PATH,
        "path_map_from": PATH_MAP_FROM,
        "path_map_to": PATH_MAP_TO,
    }

@app.get("/history")
def get_history(limit: int = 20):
    items = list(reversed(_HISTORY[-limit:])) if limit > 0 else []
    return {"count": len(items), "items": items}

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
    
    # Extract category from file path (parent folder name)
    original_category = None
    if "/" in filename:
        # Browser gives us path like "category_folder/file.tif"
        parts = filename.split("/")
        if len(parts) >= 2:
            original_category = parts[-2]  # Parent folder is the category
    elif "\\" in filename:
        # Windows path
        parts = filename.split("\\")
        if len(parts) >= 2:
            original_category = parts[-2]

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

    uid = uuid.uuid4().hex
    json_path = None
    if SAVE_OCR_JSON:
        base_name = os.path.basename(filename).rsplit('.', 1)[0]
        json_path = os.path.join(OCR_JSON_DIR, f"{base_name}_{uid}.json")
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(ocr_json, f, ensure_ascii=False, indent=2)
            json_path = os.path.abspath(json_path)
        except Exception:
            json_path = None
    
    match = None
    if original_category:
        match = 1 if str(pred).strip() == str(original_category).strip() else 0

    result = {
        "filename": os.path.basename(filename),
        "original_category": original_category,
        "predicted_category": pred,
        "confidence": (round(conf, 4) if isinstance(conf, float) else None),
        "word_count": len(words),
        "match": match,
        "saved_json": json_path
    }

    _push_history({
        "filename": os.path.basename(filename),
        "original_category": original_category,
        "predicted_category": pred,
        "confidence": result["confidence"]
    })

    return result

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
            results.append({"filename": os.path.basename(name), "error": "Unsupported extension"})
            continue
        
        # Extract category from file path (parent folder name)
        original_category = None
        if "/" in name:
            parts = name.split("/")
            if len(parts) >= 2:
                original_category = parts[-2]
        elif "\\" in name:
            parts = name.split("\\")
            if len(parts) >= 2:
                original_category = parts[-2]
        
        raw = await f.read()
        
        uid = uuid.uuid4().hex
        base_name = os.path.basename(name).rsplit('.', 1)[0]
        
        try:
            ocr_json = ocr_bytes_to_json_dict(raw, name, lang, tess_config or None)
            words = extract_words_from_ocr_json(ocr_json)
            if not words:
                results.append({"filename": os.path.basename(name), "error": "No text", "original_category": original_category})
                continue
            text = " ".join(words)
            pred, conf = classify_text(model, text)
            json_path = None
            if SAVE_OCR_JSON:
                json_path = os.path.join(OCR_JSON_DIR, f"{base_name}_{uid}.json")
                try:
                    with open(json_path, "w", encoding="utf-8") as jf:
                        json.dump(ocr_json, jf, ensure_ascii=False, indent=2)
                    json_path = os.path.abspath(json_path)
                except Exception:
                    json_path = None
            
            match = None
            if original_category:
                match = 1 if str(pred).strip() == str(original_category).strip() else 0

            res = {
                "filename": os.path.basename(name),
                "original_category": original_category,
                "predicted_category": pred,
                "confidence": (round(conf, 4) if isinstance(conf, float) else None),
                "word_count": len(words),
                "match": match,
                "saved_json": json_path
            }
            results.append(res)

            _push_history({
                "filename": os.path.basename(name),
                "original_category": original_category,
                "predicted_category": pred,
                "confidence": res["confidence"]
            })
        except Exception as e:
            results.append({"filename": name, "error": str(e)})
    return {"count": len(results), "results": results}

# -------- New API: Test Mapping + Server Directory Run --------

@app.post("/api/test-mapping/scan")
def test_mapping_scan(req: TestMappingScanReq):
    return _scan_test_dataset(req)

@app.get("/api/test-mapping/status")
def test_mapping_status():
    _ensure_mapping_loaded()
    loaded = bool(_EXPECTED_MAPPING)
    resp = {"loaded": loaded}
    if loaded:
        m = _EXPECTED_MAPPING
        resp.update({
            "root_dir": m.get("root_dir"),
            "total_files": m.get("total_files", 0),
            "unique_basenames": m.get("unique_basenames", 0),
            "collision_basenames": m.get("collision_basenames", 0),
            "by_hash_count": len(m.get("by_hash", {})),
            "created_at": m.get("created_at")
        })
    return resp

@app.post("/api/server-run")
def server_run(req: ServerRunReq):
    _ensure_mapping_loaded()
    if not _EXPECTED_MAPPING:
        raise HTTPException(status_code=400, detail="Mapping not loaded. Call /api/test-mapping/scan first.")

    uncat = _validate_dir(req.uncategorized_dir)
    try:
        candidates = [os.path.join(uncat, f) for f in os.listdir(uncat)]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cannot list directory: {e}")

    tif_paths = [p for p in candidates if os.path.isfile(p) and _is_tif(p)]
    results = []
    evaluated = 0
    matches = 0
    errors = []
    warnings = []
    threshold = 0.8
    tp_c = fp_c = tn_c = fn_c = 0

    for path in tif_paths:
        fn = os.path.basename(path)
        expected, reason = _lookup_expected(fn, path)
        try:
            pred, conf = _predict_text_for_file(path)
        except Exception as e:
            results.append({
                "filename": fn,
                "abs_path": os.path.abspath(path),
                "predicted": None,
                "expected": expected,
                "match": 0,
                "reason": (reason or "classify_error")
            })
            continue

        match = 0
        if expected is not None:
            evaluated += 1
            match = 1 if str(pred).strip() == str(expected).strip() else 0
            matches += match

        # threshold metrics (only when confidence is available)
        thr_class = None
        if expected is not None and isinstance(conf, (int, float)):
            if match == 1 and conf >= threshold:
                tp_c += 1
                thr_class = "TP"
            elif match == 0 and conf >= threshold:
                fp_c += 1
                thr_class = "FP"
            elif match == 1 and conf < threshold:
                tn_c += 1
                thr_class = "TN"
            elif match == 0 and conf < threshold:
                fn_c += 1
                thr_class = "FN"

        results.append({
            "filename": fn,
            "abs_path": os.path.abspath(path),
            "predicted": pred,
            "expected": expected,
            "match": match,
            "thr_class": thr_class,
            "confidence": (round(float(conf), 3) if isinstance(conf, (int, float)) else None),
            "reason": reason
        })

    accuracy = (matches / evaluated) if evaluated > 0 else None
    run_id = datetime.utcnow().strftime("%Y%m%d-%H%M%S")

    # percentages over evaluated_count
    def pct(n: int) -> float:
        return round((n * 100.0 / evaluated), 1) if evaluated > 0 else 0.0

    summary = {
        "threshold": threshold,
        "evaluated_count": evaluated,
        "accuracy": accuracy,
        "tp": tp_c, "fp": fp_c, "tn": tn_c, "fn": fn_c,
        "tp_percent": pct(tp_c),
        "fp_percent": pct(fp_c),
        "tn_percent": pct(tn_c),
        "fn_percent": pct(fn_c),
    }

    csv_path = _write_csv(run_id, results, summary) if req.save_csv else None

    global _LAST_SERVER_RUN
    _LAST_SERVER_RUN = {
        "run_id": run_id,
        "uncategorized_dir": uncat,
        "processed_count": len(tif_paths),
        "tif_count": len(tif_paths),
        "evaluated_count": evaluated,
        "accuracy": accuracy,
        "results": results,
        "csv_path": csv_path,
        "created_at": _now_iso(),
        "threshold": threshold,
        "tp": tp_c, "fp": fp_c, "tn": tn_c, "fn": fn_c,
        "tp_percent": pct(tp_c),
        "fp_percent": pct(fp_c),
        "tn_percent": pct(tn_c),
        "fn_percent": pct(fn_c),
    }

    resp = {
        "processed_count": len(tif_paths),
        "tif_count": len(tif_paths),
        "evaluated_count": evaluated,
        "accuracy": accuracy,
        "run_id": run_id,
        "csv_url": f"/api/server-run/csv/{run_id}" if csv_path else None,
        "results": results,
        "errors": errors,
        "warnings": warnings,
        "threshold": threshold,
        "tp": tp_c, "fp": fp_c, "tn": tn_c, "fn": fn_c,
        "tp_percent": pct(tp_c),
        "fp_percent": pct(fp_c),
        "tn_percent": pct(tn_c),
        "fn_percent": pct(fn_c),
    }
    return resp

@app.get("/api/server-run/csv/{run_id}")
def server_run_csv(run_id: str):
    if run_id == "last":
        path = _LAST_SERVER_RUN.get("csv_path") if _LAST_SERVER_RUN else None
    else:
        path = os.path.join(SERVER_RUNS_DIR, f"server_run_{run_id}.csv")
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="CSV not found")
    return FileResponse(path, media_type="text/csv", filename=os.path.basename(path))

# ---------------- HTML + JS ----------------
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

    <div class="card">
        <h2>Server Directory Run</h2>
        <div>
            <label>Test dataset root (16 categories)</label>
            <input type="text" id="testRootDir" placeholder="C:\\data\\test" style="width:100%">
            <div style="margin-top:8px">
                <button type="button" onclick="scanTestDataset()">Scan Dataset</button>
            </div>
            <div id="srvStatus" class="small" style="margin-top:8px"></div>
        </div>
        <hr>
        <div>
            <label>UNCATEGORIZED directory (TIF/TIFF)</label>
            <input type="text" id="uncatDir" placeholder="C:\\data\\uncategorized" style="width:100%">
            <div style="margin-top:8px">
                <button type="button" onclick="runServerClassify()">Classify Directory</button>
            </div>
        </div>
        <div id="srvOut" style="margin-top:12px"></div>
    </div>

  <div class="card small">
    Tips:
    <ul>
      <li>Install Tesseract and set env var TESSERACT_CMD if not on PATH (Windows: C:\\Program Files\\Tesseract-OCR\\tesseract.exe).</li>
      <li>Model path via env MODEL_PATH. OCR JSON is saved to """ + json.dumps(OCR_JSON_DIR) + """</li>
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
        </tr>
    `).join('');
    el('out2').innerHTML = `
        <div>Total: ${j.count}</div>
        <table class="table">
            <thead><tr><th>File</th><th>Prediction / Error</th><th>Conf</th><th>Words</th></tr></thead>
            <tbody>${rows}</tbody>
        </table>
        <hr>
        <pre class="mono">${JSON.stringify(j, null, 2)}</pre>
    `;
}

// --- Server Directory Run UI ---
async function scanTestDataset() {
    const root = el('testRootDir').value.trim();
    el('srvStatus').textContent = 'Scanning...';
    try {
        const r = await fetch('/api/test-mapping/scan', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ root_dir: root, hash: true, persist: true })
        });
        const j = await r.json();
        if (!r.ok) throw new Error(j.detail || 'Scan failed');
        el('srvStatus').innerHTML = `Loaded mapping from <span class="mono">${j.root_dir}</span> • Files: ${j.total_files} • Unique basenames: ${j.unique_basenames} • Collisions: ${j.collision_basenames}`;
    } catch (e) {
        el('srvStatus').innerHTML = '<span style="color:#ef4444">'+ (e.message || e) +'</span>';
    }
}

async function runServerClassify() {
    const dir = el('uncatDir').value.trim();
    el('srvOut').textContent = 'Running...';
    try {
        const r = await fetch('/api/server-run', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ uncategorized_dir: dir, save_csv: true })
        });
        const j = await r.json();
        if (!r.ok) throw new Error(j.detail || 'Run failed');
        renderServerRun(j);
    } catch (e) {
        el('srvOut').innerHTML = '<div class="small" style="color:#ef4444">'+ (e.message || e) +'</div>';
    }
}

function renderServerRun(j) {
    const acc = (j.accuracy==null) ? 'N/A' : (j.accuracy*100).toFixed(1)+'%';
    let rows = (j.results||[]).map(r => `
        <tr>
            <td>${r.filename}</td>
            <td>${r.expected ?? '-'}</td>
            <td>${r.predicted ?? '-'}</td>
            <td>${(r.match==null) ? '-' : r.match}</td>
            <td>${(typeof r.confidence === 'number') ? (r.confidence*100).toFixed(1)+'%' : '—'}</td>
        </tr>
    `).join('');
    const csvLink = j.csv_url ? `<a href="${j.csv_url}" target="_blank">Download CSV</a>` : '';
    el('srvOut').innerHTML = `
        <div>Evaluated: ${j.evaluated_count} / ${j.tif_count} • Accuracy: <b>${acc}</b> ${csvLink?('• '+csvLink):''}</div>
        <table class="table" style="margin-top:8px">
            <thead><tr><th>Filename</th><th>Expected</th><th>Predicted</th><th>Match</th><th>Confidence</th></tr></thead>
            <tbody>${rows}</tbody>
        </table>
        <div style="margin-top:12px">
          <h3 style="margin:6px 0">Threshold (${(j.threshold??0.8)*100|0}%)</h3>
          <table class="table">
            <thead><tr><th>Class</th><th>Count</th><th>Percent</th></tr></thead>
            <tbody>
              <tr><td>True Positive (match=1, ≥ thr)</td><td>${j.tp ?? 0}</td><td>${(j.tp_percent ?? 0).toFixed(1)}%</td></tr>
              <tr><td>False Positive (match=0, ≥ thr)</td><td>${j.fp ?? 0}</td><td>${(j.fp_percent ?? 0).toFixed(1)}%</td></tr>
              <tr><td>True Negative (match=1, < thr)</td><td>${j.tn ?? 0}</td><td>${(j.tn_percent ?? 0).toFixed(1)}%</td></tr>
              <tr><td>False Negative (match=0, < thr)</td><td>${j.fn ?? 0}</td><td>${(j.fn_percent ?? 0).toFixed(1)}%</td></tr>
            </tbody>
          </table>
        </div>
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
  # Point uvicorn to this module's app when running directly.
  uvicorn.run("p2:app", host="127.0.0.1", port=8000, reload=True)