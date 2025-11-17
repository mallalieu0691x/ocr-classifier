r"""
TIF -> OCR-JSON converter using Tesseract (pytesseract).

CLI example:
  py ocr_json.py --src "C:\Users\yash\Downloads\500" --dst "C:\Users\yash\Downloads\500_ocr" --limit 500 --lang eng

Programmatic usage (for local_training.py):
  from ocr_json import ocr_batch_to_json
  json_paths = ocr_batch_to_json(
      src_root=r"C:\Users\yash\Downloads\test_first500",
      dst_root=r"C:\Users\yash\Downloads\test_first500_ocr",
      limit=200, lang="eng"
  )
"""

# If this line exists in your file, comment or delete it (it breaks Python if left bare):
# C:\Program Files\Tesseract-OCR\tesseract.exe

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageSequence
import pytesseract
from pytesseract import Output

IMAGE_EXTS = {".tif", ".tiff"}

def _ensure_tesseract(tess_cmd: Optional[str] = None) -> None:
    # Prefer explicit path if given
    if tess_cmd:
        pytesseract.pytesseract.tesseract_cmd = tess_cmd
        return
    # Try Windows default if present
    default_win = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.name == "nt" and os.path.exists(default_win):
        pytesseract.pytesseract.tesseract_cmd = default_win

def _is_tif(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS

def _list_tifs(src_root: str, recursive: bool = True) -> List[str]:
    if not recursive:
        return [os.path.join(src_root, f) for f in os.listdir(src_root) if _is_tif(f)]
    out = []
    for dp, _, fns in os.walk(src_root):
        for f in fns:
            if _is_tif(f):
                out.append(os.path.join(dp, f))
    # Sort by name (case-insensitive), stable across runs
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

def _ocr_page_to_simple_json(
    img: Image.Image,
    page_index: int,
    lang: str,
    config: Optional[str] = None
) -> Dict:
    # Ensure a mode Tesseract likes
    if img.mode not in ("L", "RGB"):
        img = img.convert("RGB")
    data = pytesseract.image_to_data(img, lang=lang, config=config or "", output_type=Output.DICT)

    n = len(data["text"])
    words = []
    # Group key for lines: (block_num, par_num, line_num)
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

    # Build lines from grouped word indices
    lines = []
    for (blk, par, ln), idxs in line_groups.items():
        # Preserve order by x position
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

def ocr_image_to_json_dict(
    image_path: str,
    lang: str = "eng",
    config: Optional[str] = None
) -> Dict:
    """Return OCR-JSON dict for a single image (multi-page TIF supported)."""
    pages = []
    with Image.open(image_path) as im:
        # Iterate all frames (pages)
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

def ocr_batch_to_json(
    src_root: str,
    dst_root: str,
    limit: Optional[int] = None,
    lang: str = "eng",
    overwrite: bool = False,
    recursive: bool = True,
    tess_cmd: Optional[str] = None,
    config: Optional[str] = None
) -> List[str]:
    """
    OCR the first `limit` TIF/TIFF images under `src_root` to JSON in `dst_root`,
    preserving the subfolder structure. Returns list of JSON paths.
    """
    _ensure_tesseract(tess_cmd)
    os.makedirs(dst_root, exist_ok=True)
    images = _list_tifs(src_root, recursive=recursive)
    if limit is not None:
        images = images[: max(0, int(limit))]
    out_paths: List[str] = []
    for idx, img_path in enumerate(images, start=1):
        dst_path = _dst_path_for_image(img_path, src_root, dst_root)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        if not overwrite and os.path.exists(dst_path):
            print(f"[skip {idx}/{len(images)}] {dst_path} exists")
            out_paths.append(dst_path)
            continue
        ocr_dict = ocr_image_to_json_dict(img_path, lang=lang, config=config)
        with open(dst_path, "w", encoding="utf-8") as f:
            json.dump(ocr_dict, f, ensure_ascii=False, indent=2)
        out_paths.append(dst_path)
        print(f"[{idx}/{len(images)}] {img_path} -> {dst_path}")
    return out_paths

def main():
    ap = argparse.ArgumentParser(description="Convert TIF/TIFF images to OCR-JSON using Tesseract.")
    ap.add_argument("--src", required=True, help="Source root directory containing TIF/TIFF")
    ap.add_argument("--dst", required=True, help="Destination root directory for OCR-JSON")
    ap.add_argument("--limit", type=int, default=None, help="Max images to process (e.g., 200 or 500)")
    ap.add_argument("--lang", default="eng", help="Tesseract language(s), e.g., 'eng' or 'eng+hin'")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing JSON files")
    ap.add_argument("--no-recursive", action="store_true", help="Do not scan subfolders")
    ap.add_argument("--tesseract-cmd", default=None, help="Full path to tesseract.exe (optional)")
    ap.add_argument("--config", default=None, help="Extra Tesseract config, e.g., '--oem 1 --psm 6'")
    args = ap.parse_args()

    paths = ocr_batch_to_json(
        src_root=os.path.abspath(args.src),
        dst_root=os.path.abspath(args.dst),
        limit=args.limit,
        lang=args.lang,
        overwrite=args.overwrite,
        recursive=not args.no_recursive,
        tess_cmd=args.tesseract_cmd,
        config=args.config
    )
    print(f"Done. JSON files: {len(paths)}")

if __name__ == "__main__":
    main()