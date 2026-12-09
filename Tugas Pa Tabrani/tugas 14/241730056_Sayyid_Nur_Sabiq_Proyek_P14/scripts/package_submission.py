"""Skrip resmi pengemasan arsip pengumpulan (.zip) tanpa dataset mentah, cache, atau path lokal."""

from __future__ import annotations

import argparse
import re
import shutil
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ZIP = PROJECT_ROOT.parent / "dist" / f"{PROJECT_ROOT.name}.zip"

EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".venv", "venv", "dist"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp", ".bak", ".part"}
TEXT_SCAN_SUFFIXES = {".py", ".md", ".json", ".txt", ".yml", ".bib", ".ipynb", ".csv"}
LOCAL_ABS_PATH_REGEX = re.compile(
    r"(?:[A-Za-z]:[/\\](?:Users|Documents and Settings)[/\\][^/\\\s\"']+)",
    flags=re.IGNORECASE,
)


def build_submission_zip(
    project_root: Path = PROJECT_ROOT,
    output_zip: Path = DEFAULT_OUTPUT_ZIP,
    clean_caches: bool = True,
) -> Path:
    """Membangun arsip ZIP distribusi dengan satu root folder, pemisah '/', dan tanpa raw CSV."""
    root_name = project_root.name

    if clean_caches:
        for cache_name in ("__pycache__", ".pytest_cache", ".ipynb_checkpoints"):
            for found in project_root.rglob(cache_name):
                if found.is_dir():
                    shutil.rmtree(found, ignore_errors=True)

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(project_root.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(project_root)
            if any(part in EXCLUDED_DIRS for part in rel.parts):
                continue
            if item.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            # Kecualikan seluruh berkas CSV mentah di data/raw/ (izin redistribusi belum terverifikasi)
            if len(rel.parts) >= 3 and rel.parts[0] == "data" and rel.parts[1] == "raw" and item.suffix.lower() == ".csv":
                continue

            if item.suffix.lower() in TEXT_SCAN_SUFFIXES and rel.as_posix() != "scripts/package_submission.py":
                content = item.read_text(encoding="utf-8", errors="ignore")
                match = LOCAL_ABS_PATH_REGEX.search(content)
                if match:
                    raise ValueError(f"Terdeteksi absolute path lokal '{match.group(0)}' pada berkas: {rel}")

            arcname = f"{root_name}/{rel.as_posix()}"
            zf.write(item, arcname=arcname)

    verify_submission_zip(output_zip, expected_root=root_name)
    return output_zip


def verify_submission_zip(zip_path: Path, expected_root: str = PROJECT_ROOT.name) -> dict[str, object]:
    """Memverifikasi integritas ZIP, satu folder root, pemisah '/', dan ketiadaan data mentah."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Arsip ZIP rusak pada entri: {bad_member}")
        names = zf.namelist()

    if not names:
        raise ValueError("Arsip ZIP kosong!")
    if not all(name.startswith(f"{expected_root}/") for name in names):
        raise ValueError(f"Tidak semua entri berada di dalam satu folder root '{expected_root}/'.")
    if any("\\" in name for name in names):
        raise ValueError("Ditemukan pemisah backslash di dalam nama entri ZIP.")
    if any(name.lower().startswith(f"{expected_root.lower()}/data/raw/") and name.lower().endswith(".csv") for name in names):
        raise ValueError("Berkas dataset mentah (.csv) di data/raw/ tidak boleh masuk ke ZIP distribusi!")
    if any(part in name for name in names for part in ("__pycache__", ".pytest_cache", ".ipynb_checkpoints")):
        raise ValueError("Folder cache Python/Jupyter tidak boleh masuk ke ZIP distribusi!")

    return {
        "zip_path": str(zip_path),
        "size_bytes": zip_path.stat().st_size,
        "entry_count": len(names),
        "raw_csv_excluded": True,
        "testzip_ok": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kemas arsip pengumpulan proyek P14 tanpa raw CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ZIP,
        help="Path tujuan berkas ZIP keluaran.",
    )
    args = parser.parse_args()
    out = build_submission_zip(project_root=PROJECT_ROOT, output_zip=args.output)
    summary = verify_submission_zip(out)
    print(f"ZIP berhasil dibuat & diverifikasi: {summary['zip_path']}")
    print(f"Ukuran: {summary['size_bytes']:,} byte | Entri: {summary['entry_count']} | Raw CSV excluded: {summary['raw_csv_excluded']}")


if __name__ == "__main__":
    main()
