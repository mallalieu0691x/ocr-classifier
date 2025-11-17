import os
import re
import csv
import json
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox
from collections import Counter
from typing import Dict, List, Optional, Tuple
import numpy as np

# OCR deps
from PIL import Image, ImageSequence
import pytesseract
from pytesseract import Output


# ---------------- OCR helpers (from ocr_json.py, simplified) ----------------

IMAGE_EXTS = {".tif", ".tiff"}

def _ensure_tesseract(tess_cmd: Optional[str] = None) -> None:
    if tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd
        return
    default_win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.exists(default_win):
        pytesseract.pytesseract.tesseract_cmd = default_win

def _is_tif(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS

def _list_tifs(src_root: str, recursive: bool = True) -> List[str]:
    if not os.path.isdir(src_root):
        return []
    if not recursive:
        return [os.path.join(src_root, f) for f in os.listdir(src_root) if _is_tif(f)]
    out = []
    for dp, _, fns in os.walk(src_root):
        for f in fns:
            if _is_tif(f):
                out.append(os.path.join(dp, f))
    out.sort(key=lambda p: (os.path.basename(p).lower(), p.lower()))
    return out

def _union_bbox(boxes: List[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    if not boxes:
        return (0, 0, 0, 0)
    xs = [x for x, _, _, _ in boxes]
    ys = [y for _, y, _, _ in boxes]
    xe = [x + w for x, _, w, _ in boxes]
    ye = [y + h for _, y, _, h in boxes]
    x0, y0, x1, y1 = min(xs), min(ys), max(xe), max(ye)
    return (x0, y0, max(0, x1 - x0), max(0, y1 - y0))

def _ocr_page_to_simple_json(img: Image.Image, page_index: int, lang: str, config: Optional[str] = None) -> Dict:
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    data = pytesseract.image_to_data(img, lang=lang, config=config or "", output_type=Output.DICT)
    n = len(data["text"])
    words = []
    line_groups: Dict[Tuple[int, int, int], List[int]] = {}
    for i in range(n):
        text = (data["text"][i] or "").strip()
        conf_raw = data["conf"][i]
        try:
            conf = float(conf_raw) if conf_raw not in ("", "-1") else -1.0
        except ValueError:
            conf = -1.0
        if not text or conf < 0:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        blk, par, line = data["block_num"][i], data["par_num"][i], data["line_num"][i]
        words.append({
            "text": text,
            "bbox": [int(x), int(y), int(w), int(h)],
            "confidence": conf,
            "block_num": int(blk),
            "par_num": int(par),
            "line_num": int(line),
            "word_index": i
        })
        key = (int(blk), int(par), int(line))
        line_groups.setdefault(key, []).append(i)

    lines = []
    for (blk, par, ln), idxs in line_groups.items():
        idxs_sorted = sorted(idxs, key=lambda j: data["left"][j])
        line_text = " ".join([(data["text"][j] or "").strip() for j in idxs_sorted if (data["text"][j] or "").strip()])
        boxes = [(int(data["left"][j]), int(data["top"][j]), int(data["width"][j]), int(data["height"][j])) for j in idxs_sorted]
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
            "bbox": [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])],
            "confidence": avg_conf,
            "block_num": blk,
            "par_num": par,
            "line_num": ln
        })

    w, h = img.size
    return {
        "page_index": int(page_index),
        "width": int(w),
        "height": int(h),
        "lines": lines,
        "words": words
    }

def ocr_image_to_json_dict(image_path: str, lang: str = "eng", config: Optional[str] = None) -> Dict:
    pages = []
    with Image.open(image_path) as im:
        for i, frame in enumerate(ImageSequence.Iterator(im)):
            pages.append(_ocr_page_to_simple_json(frame, i, lang=lang, config=config))
    return {
        "schema": "simple-ocr-json/v1",
        "source_path": os.path.abspath(image_path),
        "filename": os.path.basename(image_path),
        "num_pages": len(pages),
        "lang": lang,
        "pages": pages
    }

def _dst_path_for_image(src_file: str, src_root: str, dst_root: str) -> str:
    rel = os.path.relpath(src_file, src_root)
    base, _ = os.path.splitext(rel)
    dst_rel = base + ".json"
    return os.path.join(dst_root, dst_rel)

def ocr_batch_to_json(src_root: str, dst_root: str, limit: Optional[int] = None, lang: str = "eng",
                      overwrite: bool = False, recursive: bool = True,
                      tess_cmd: Optional[str] = None, config: Optional[str] = None,
                      progress_cb=None) -> List[str]:
    _ensure_tesseract(tess_cmd)
    os.makedirs(dst_root, exist_ok=True)
    images = _list_tifs(src_root, recursive=recursive)
    if limit is not None:
        images = images[: max(0, int(limit))]
    out_paths: List[str] = []
    total = len(images)
    for idx, img_path in enumerate(images, start=1):
        dst_path = _dst_path_for_image(img_path, src_root, dst_root)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        if not overwrite and os.path.exists(dst_path):
            out_paths.append(dst_path)
            if progress_cb:
                progress_cb(f"[OCR] [{idx}/{total}] Skipped (exists): {img_path}")
            continue
        ocr_dict = ocr_image_to_json_dict(img_path, lang=lang, config=config)
        with open(dst_path, "w", encoding="utf-8") as f:
            json.dump(ocr_dict, f, ensure_ascii=False, indent=2)
        out_paths.append(dst_path)
        if progress_cb:
            progress_cb(f"[OCR] [{idx}/{total}] {img_path} -> {dst_path}")
    return out_paths


# ---------------- Classification helpers (from local_testing.py, adapted) ----------------

def _tokenize_to_words(text: str):
    return re.findall(r"\b\w+\b", (text or "").lower())

def _extract_words_from_ocr_json(data: dict):
    words = []
    try:
        pages = data.get("pages", []) if isinstance(data, dict) else []
        for page in pages:
            for w in page.get("words", []):
                words.extend(_tokenize_to_words(w.get("text", "")))
            for ln in page.get("lines", []):
                words.extend(_tokenize_to_words(ln.get("text", "")))
    except Exception:
        pass
    if not words and isinstance(data, dict) and isinstance(data.get("text"), str):
        words = _tokenize_to_words(data.get("text", ""))
    return words


# ---------------- Unified Tk App ----------------

class OCRClassifyApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("TIF -> OCR-JSON -> Classify")
        self.root.geometry("780x560")

        self.src_folder = ""
        self.out_folder = ""
        self.model_path = ""
        self.lang = tk.StringVar(value="eng")
        self.limit = tk.StringVar(value="")
        self.overwrite = tk.BooleanVar(value=False)
        self.recursive = tk.BooleanVar(value=True)
        self.tess_cmd = tk.StringVar(value="")
        self.config = tk.StringVar(value="")  # e.g., --oem 1 --psm 6

        self._build_ui()

    def _build_ui(self):
        pad = {"padx": 16, "pady": 8}

        # Section: Source TIF folder
        frm_src = tk.LabelFrame(self.root, text="1) Select TIF/TIFF Source")
        frm_src.pack(fill="x", **pad)

        tk.Button(frm_src, text="Browse TIF Folder", command=self._pick_src, bg="#2196F3", fg="white").pack(fill="x", pady=4)
        self.lbl_src = tk.Label(frm_src, text="No folder selected", fg="gray")
        self.lbl_src.pack(anchor="w")

        # Section: OCR output folder
        frm_out = tk.LabelFrame(self.root, text="2) Select OCR-JSON Output Folder (or leave blank for <src>/_ocr_json)")
        frm_out.pack(fill="x", **pad)

        tk.Button(frm_out, text="Browse Output Folder", command=self._pick_out, bg="#607D8B", fg="white").pack(fill="x", pady=4)
        self.lbl_out = tk.Label(frm_out, text="Will default to <src>/_ocr_json", fg="gray")
        self.lbl_out.pack(anchor="w")

        # Section: Model
        frm_model = tk.LabelFrame(self.root, text="3) Select Trained Model (.pkl)")
        frm_model.pack(fill="x", **pad)

        tk.Button(frm_model, text="Browse best_model.pkl", command=self._pick_model, bg="#4CAF50", fg="white").pack(fill="x", pady=4)
        self.lbl_model = tk.Label(frm_model, text="No model selected", fg="gray")
        self.lbl_model.pack(anchor="w")

        # Options
        frm_opts = tk.LabelFrame(self.root, text="Options")
        frm_opts.pack(fill="x", **pad)

        opt_row = tk.Frame(frm_opts)
        opt_row.pack(fill="x", pady=4)
        tk.Label(opt_row, text="Language (lang):").grid(row=0, column=0, sticky="w")
        tk.Entry(opt_row, textvariable=self.lang, width=12).grid(row=0, column=1, sticky="w", padx=6)

        tk.Label(opt_row, text="Limit (first N images, optional):").grid(row=0, column=2, sticky="w")
        tk.Entry(opt_row, textvariable=self.limit, width=12).grid(row=0, column=3, sticky="w", padx=6)

        tk.Checkbutton(frm_opts, text="Recursive", variable=self.recursive).pack(anchor="w")
        tk.Checkbutton(frm_opts, text="Overwrite existing JSON", variable=self.overwrite).pack(anchor="w")

        opt_row2 = tk.Frame(frm_opts)
        opt_row2.pack(fill="x", pady=4)
        tk.Label(opt_row2, text="Tesseract path (optional):").grid(row=0, column=0, sticky="w")
        tk.Entry(opt_row2, textvariable=self.tess_cmd).grid(row=0, column=1, sticky="we", padx=6)
        opt_row2.columnconfigure(1, weight=1)

        opt_row3 = tk.Frame(frm_opts)
        opt_row3.pack(fill="x", pady=4)
        tk.Label(opt_row3, text="Extra Tesseract config (optional):").grid(row=0, column=0, sticky="w")
        tk.Entry(opt_row3, textvariable=self.config).grid(row=0, column=1, sticky="we", padx=6)
        opt_row3.columnconfigure(1, weight=1)

        # Run
        self.btn_run = tk.Button(self.root, text="Run OCR + Classification", command=self._run_all, bg="#FF9800", fg="white", font=("Arial", 12), state="disabled")
        self.btn_run.pack(pady=10, padx=16, fill="x")

        # Results
        frm_res = tk.LabelFrame(self.root, text="Results")
        frm_res.pack(fill="both", expand=True, **pad)
        self.txt = tk.Text(frm_res, wrap="word")
        sb = tk.Scrollbar(frm_res, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

        # Footer
        tk.Button(self.root, text="Save CSV", command=self._save_csv, bg="#795548", fg="white").pack(padx=16, pady=(0, 12), fill="x")

        # Track predictions for CSV
        self._predictions: List[Dict] = []

    def _pick_src(self):
        p = filedialog.askdirectory(title="Select TIF/TIFF Source Folder")
        if p:
            self.src_folder = p
            self.lbl_src.config(text=p, fg="green")
            self._update_run_state()

    def _pick_out(self):
        p = filedialog.askdirectory(title="Select OCR-JSON Output Folder")
        if p:
            self.out_folder = p
            self.lbl_out.config(text=p, fg="green")
            self._update_run_state()

    def _pick_model(self):
        p = filedialog.askopenfilename(title="Select best_model.pkl", filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")])
        if p:
            self.model_path = p
            self.lbl_model.config(text=os.path.basename(p), fg="green")
            self._update_run_state()

    def _update_run_state(self):
        ready = bool(self.src_folder) and bool(self.model_path)
        self.btn_run.config(state=("normal" if ready else "disabled"))

    def log(self, msg: str):
        self.txt.insert("end", msg + "\n")
        self.txt.see("end")
        self.root.update_idletasks()

    def _save_csv(self):
        if not self._predictions:
            messagebox.showinfo("Save CSV", "No results to save yet.")
            return
        path = filedialog.asksaveasfilename(title="Save predictions as CSV", defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            fields = ["tif_file", "json_path", "predicted_category", "confidence", "word_count"]
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for p in self._predictions:
                w.writerow({
                    "tif_file": p.get("tif_file", ""),
                    "json_path": p.get("json_path", ""),
                    "predicted_category": p.get("predicted_category", ""),
                    "confidence": p.get("confidence", ""),
                    "word_count": p.get("word_count", 0),
                })
        self.log(f"💾 Saved CSV: {path}")

    def _run_all(self):
        if not self.src_folder or not self.model_path:
            messagebox.showerror("Missing input", "Please select source folder and model first.")
            return

        # Resolve output folder default
        out_dir = self.out_folder.strip()
        if not out_dir:
            out_dir = os.path.join(self.src_folder, "_ocr_json")
            self.lbl_out.config(text=out_dir, fg="green")

        # Parse options
        lang = self.lang.get().strip() or "eng"
        overwrite = self.overwrite.get()
        recursive = self.recursive.get()
        tess_cmd = self.tess_cmd.get().strip() or None
        config = self.config.get().strip() or None
        limit_val = None
        if self.limit.get().strip():
            try:
                limit_val = int(self.limit.get().strip())
            except ValueError:
                messagebox.showerror("Invalid limit", "Limit must be an integer.")
                return

        # Clear previous output
        self.txt.delete(1.0, "end")
        self._predictions = []

        try:
            self.log("🚀 Starting OCR + Classification pipeline")
            self.log(f"📦 Loading model: {self.model_path}")
            model = joblib.load(self.model_path)
            self.log(f"✅ Model loaded: {type(model).__name__}")

            # List input images
            images = _list_tifs(self.src_folder, recursive=recursive)
            if limit_val is not None:
                images = images[: max(0, int(limit_val))]
            if not images:
                self.log("❌ No TIF/TIFF images found in the selected folder.")
                return
            self.log(f"🖼️ Found {len(images)} images to process")

            # OCR step
            self.log(f"📝 OCR to JSON → {out_dir} (overwrite={overwrite}, lang={lang})")
            json_paths = ocr_batch_to_json(
                src_root=self.src_folder,
                dst_root=out_dir,
                limit=limit_val,
                lang=lang,
                overwrite=overwrite,
                recursive=recursive,
                tess_cmd=tess_cmd,
                config=config,
                progress_cb=self.log
            )
            if not json_paths:
                self.log("❌ No OCR JSON produced.")
                return
            self.log(f"📁 OCR complete. JSON files: {len(json_paths)}")

            # Build map: JSON -> TIF source (embedded)
            total = len(json_paths)
            for i, jp in enumerate(json_paths, start=1):
                try:
                    with open(jp, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception as e:
                    self.log(f"❌ [{i}/{total}] {os.path.basename(jp)}: Failed to read JSON - {e}")
                    continue

                tif_src = data.get("source_path") or data.get("filename") or ""
                words = _extract_words_from_ocr_json(data)
                if not words:
                    self.log(f"❌ [{i}/{total}] {os.path.basename(jp)}: No usable words")
                    continue

                text = " ".join(words)

                # Predict
                try:
                    pred = model.predict([text])[0]
                except Exception as e:
                    self.log(f"❌ [{i}/{total}] {os.path.basename(jp)}: Prediction failed - {e}")
                    continue

                # Confidence
                conf_val = ""
                try:
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba([text])[0]
                        conf_val = float(np.max(proba))
                    elif hasattr(model, "decision_function"):
                        scores = model.decision_function([text])
                        scores = np.atleast_2d(scores)
                        e = np.exp(scores - scores.max(axis=1, keepdims=True))
                        softmax = e / e.sum(axis=1, keepdims=True)
                        conf_val = float(softmax.max())
                except Exception:
                    conf_val = ""

                if isinstance(conf_val, float):
                    self.log(f"✓ [{i}/{total}] {os.path.basename(tif_src) or os.path.basename(jp)} → {pred} ({conf_val:.1%})")
                else:
                    self.log(f"✓ [{i}/{total}] {os.path.basename(tif_src) or os.path.basename(jp)} → {pred}")

                self._predictions.append({
                    "tif_file": tif_src,
                    "json_path": jp,
                    "predicted_category": pred,
                    "confidence": round(conf_val, 4) if isinstance(conf_val, float) else "",
                    "word_count": len(words),
                })

            # Summary
            self.log("\n" + "="*56)
            self.log("📊 CLASSIFICATION SUMMARY")
            self.log("="*56)
            self.log(f"✅ Classified: {len(self._predictions)} images")

            if self._predictions:
                cats = [p["predicted_category"] for p in self._predictions]
                counts = Counter(cats)
                self.log("\n📈 Predicted Categories:")
                for c, k in counts.most_common():
                    self.log(f"  {c}: {k} files")

            self.log("\n✅ Pipeline complete. Use 'Save CSV' to export results.")

        except Exception as e:
            self.log(f"❌ Error: {e}")
            messagebox.showerror("Error", str(e))

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    app = OCRClassifyApp()
    app.run()