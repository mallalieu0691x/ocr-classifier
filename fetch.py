#!/usr/bin/env python3
r"""
Copy the first N TIF/TIFF images from a source tree to a destination tree,
preserving subfolder structure.

Usage (Windows):
  py fetch.py --src "C:\Users\yash\Downloads\test" --dst "C:\Users\yash\Downloads\test" --limit 500 --mode per-subfolder --order name --direction last
  
  py fetch.py --src "C:\Users\yash\Downloads\test" --dst "C:\Users\yash\Downloads\last_1000" --limit 16000 --direction last
"""

import argparse
import os
import shutil
import sys

IMAGE_EXTS = {'.tif', '.tiff'}

def is_tif(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in IMAGE_EXTS

def get_sort_key(order: str):
    if order == 'name':
        return lambda p: (os.path.basename(p).lower(), p.lower())
    if order == 'ctime':
        return lambda p: (os.path.getctime(p), os.path.basename(p).lower())
    if order == 'mtime':
        return lambda p: (os.path.getmtime(p), os.path.basename(p).lower())
    return lambda p: (os.path.basename(p).lower(), p.lower())

def safe_relpath(path: str, start: str) -> str:
    rel = os.path.relpath(path, start)
    return "." if rel == "." else rel

def copy_preserving_tree(src_file: str, src_root: str, dst_root: str, overwrite: bool, dry_run: bool) -> str:
    rel = os.path.relpath(src_file, src_root)
    dst_file = os.path.join(dst_root, rel)
    os.makedirs(os.path.dirname(dst_file), exist_ok=True)
    if not overwrite and os.path.exists(dst_file):
        return "skipped (exists)"
    if dry_run:
        print(f"DRY RUN: {src_file} -> {dst_file}")
        return "dry"
    shutil.copy2(src_file, dst_file)
    return "copied"

def select_slice(items, limit: int, direction: str):
    if limit <= 0:
        return []
    if direction == "first":
        return items[:limit]
    else:  # last
        return items[-limit:]

def per_subfolder(src: str, dst: str, limit: int, order: str, direction: str, overwrite: bool, dry_run: bool) -> int:
    sort_key = get_sort_key(order)
    total_copied = 0
    for dirpath, _, filenames in os.walk(src):
        tif_files = [os.path.join(dirpath, f) for f in filenames if is_tif(f)]
        if not tif_files:
            continue
        tif_files.sort(key=sort_key)
        selected = select_slice(tif_files, limit, direction)
        rel_dir = os.path.relpath(dirpath, src)
        rel_dir_disp = "." if rel_dir == "." else rel_dir
        print(f"Processing {rel_dir_disp} -> selecting {len(selected)} {direction} of {len(tif_files)} (order={order})")
        for f in selected:
            status = copy_preserving_tree(f, src, dst, overwrite, dry_run)
            if status == "copied":
                total_copied += 1
    return total_copied

def global_limit(src: str, dst: str, limit: int, order: str, direction: str, overwrite: bool, dry_run: bool) -> int:
    sort_key = get_sort_key(order)
    all_tifs = []
    for dirpath, _, filenames in os.walk(src):
        for f in filenames:
            if is_tif(f):
                all_tifs.append(os.path.join(dirpath, f))
    all_tifs.sort(key=sort_key)
    selected = select_slice(all_tifs, limit, direction)
    print(f"Found {len(all_tifs)} TIFs. Copying {len(selected)} ({direction}) by {order}.")
    total_copied = 0
    for f in selected:
        status = copy_preserving_tree(f, src, dst, overwrite, dry_run)
        if status == "copied":
            total_copied += 1
    return total_copied

def main():
    parser = argparse.ArgumentParser(description="Copy first/last N TIF/TIFF images preserving folder structure.")
    parser.add_argument("--src", required=True, help="Source root directory")
    parser.add_argument("--dst", required=True, help="Destination root directory")
    parser.add_argument("--limit", type=int, default=100, help="Max images to copy (default: 100)")
    parser.add_argument("--mode", choices=["per-subfolder", "global"], default="per-subfolder",
                        help="per-subfolder: up to N per folder; global: N total from entire tree")
    parser.add_argument("--order", choices=["name", "ctime", "mtime"], default="name",
                        help="Ordering basis before selecting first/last")
    parser.add_argument("--direction", choices=["first", "last"], default="first",
                        help="Take first or last N after sorting (default: first)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files at destination")
    parser.add_argument("--dry-run", action="store_true", help="Show actions without copying")
    args = parser.parse_args()

    src = os.path.abspath(args.src)
    dst = os.path.abspath(args.dst)

    if not os.path.isdir(src):
        print(f"Source does not exist or is not a directory: {src}", file=sys.stderr)
        sys.exit(1)

    try:
        if os.path.commonpath([dst, src]) == src:
            print("Destination cannot be inside the source directory.", file=sys.stderr)
            sys.exit(1)
    except ValueError:
        pass

    os.makedirs(dst, exist_ok=True)

    if args.mode == "per-subfolder":
        copied = per_subfolder(src, dst, args.limit, args.order, args.direction, args.overwrite, args.dry_run)
    else:
        copied = global_limit(src, dst, args.limit, args.order, args.direction, args.overwrite, args.dry_run)

    print(f"Done. Files copied: {copied}")

if __name__ == "__main__":
    main()