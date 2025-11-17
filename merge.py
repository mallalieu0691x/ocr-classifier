"""Merge all files from all subdirectories of a user-provided path into a
single directory.

You will be prompted for the SOURCE ROOT directory after running the script.
Alternatively you can pass the path as the first command-line argument.

Example (interactive):
	python merge.py
	Enter source directory: C:\\Users\\yash\\OneDrive\\Python

Example (argument):
	python merge.py C:\\Users\\yash\\OneDrive\\Python

Features:
	- Skips the target directory itself (prevents copying merged copies again).
	- Preserves original file modification times (`copy2`).
	- Handles duplicate filenames via optional path prefix then numeric suffixes.
	- Source path validation and clear error messages.

Customize TARGET_DIR_NAME or USE_PATH_PREFIX_ON_CONFLICT below.
"""

from __future__ import annotations

import shutil
from pathlib import Path
import sys

# Configuration -------------------------------------------------------------
# Name of the output directory placed at the project root.
TARGET_DIR_NAME = "merged_files"

# If True, when a filename conflict occurs we will first attempt to create a
# name that includes part of the original relative path before falling back
# to numeric suffixes. Keeps more context.
USE_PATH_PREFIX_ON_CONFLICT = True

# Maximum attempts for numeric suffix before giving up.
MAX_SUFFIX_ATTEMPTS = 9999


def build_target_dir(root: Path) -> Path:
	target = root / TARGET_DIR_NAME
	target.mkdir(exist_ok=True)
	return target


def iter_source_files(root: Path, target_dir: Path):
	for path in root.rglob("*"):
		if path.is_file():
			# Skip files already in target directory
			try:
				path.relative_to(target_dir)
				# It's inside target_dir; skip
				continue
			except ValueError:
				pass
			yield path


def unique_destination(original: Path, target_dir: Path, root: Path) -> Path:
	"""Return a unique destination path inside target_dir for original.

	Strategy:
	  1. Try the plain filename.
	  2. If conflict and USE_PATH_PREFIX_ON_CONFLICT, try adding flattened
		 relative path components before the stem.
	  3. If still conflict, append _2, _3, ... before extension.
	"""
	candidate = target_dir / original.name
	if not candidate.exists():
		return candidate

	rel = original.relative_to(root)
	if USE_PATH_PREFIX_ON_CONFLICT:
		# Remove the filename itself, flatten remaining parts with dashes.
		parts = rel.parts[:-1]
		if parts:
			prefix = "-".join(parts[-3:])  # limit length
			candidate = target_dir / f"{prefix}-{original.name}"
			if not candidate.exists():
				return candidate

	stem = candidate.stem
	suffix = original.suffix
	for i in range(2, MAX_SUFFIX_ATTEMPTS + 2):
		candidate = target_dir / f"{stem}_{i}{suffix}"
		if not candidate.exists():
			return candidate
	raise RuntimeError(f"Could not allocate unique name for {original}")


def merge_all(root: Path) -> int:
	target_dir = build_target_dir(root)
	count = 0
	for src in iter_source_files(root, target_dir):
		dst = unique_destination(src, target_dir, root)
		shutil.copy2(src, dst)
		count += 1
	return count


def get_source_root(argv: list[str]) -> Path:
	if argv:
		provided = Path(argv[0]).expanduser()
	else:
		raw = input("Enter source directory (blank for current): ").strip()
		provided = Path(raw).expanduser() if raw else Path.cwd()

	if not provided.exists():
		raise SystemExit(f"ERROR: Path does not exist: {provided}")
	if not provided.is_dir():
		raise SystemExit(f"ERROR: Not a directory: {provided}")
	return provided.resolve()


def main(argv: list[str]) -> int:
	root = get_source_root(argv)
	print(f"Source root: {root}")
	copied = merge_all(root)
	print(f"Merged {copied} files into '{TARGET_DIR_NAME}' directory (located at: {root / TARGET_DIR_NAME}).")
	return 0


if __name__ == "__main__":  # pragma: no cover
	raise SystemExit(main(sys.argv[1:]))

