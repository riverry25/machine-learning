"""Check reference environment and source dataset without running training."""
from pathlib import Path
import hashlib
import importlib.metadata as metadata
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "16320C9C1EC72448DB59AA0A26A0B95401046BEF5D02FD3AEB906448E3055E91"

def main():
    problems = []
    actual = platform.python_version()
    print(f"Python: {actual} (referensi 3.13.18)")
    if actual != "3.13.18":
        problems.append("Pilih Python 3.13.18 untuk reproduksi konfigurasi referensi.")
    count = 0
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==", 1)
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "belum terpasang"
        print(f"{name}: {installed} (referensi {expected})")
        if installed != expected:
            problems.append(f"{name}: instal versi {expected} dari requirements.txt.")
        count += 1
    csv = ROOT / "data/raw/Telco-Customer-Churn.csv"
    if not csv.is_file():
        problems.append("CSV belum ada: simpan Telco-Customer-Churn.csv di data/raw/ sesuai README.")
    else:
        digest = hashlib.sha256(csv.read_bytes().replace(b"\r\n", b"\n")).hexdigest().upper()
        if digest != EXPECTED:
            problems.append("Checksum CSV berbeda: unduh ulang data asli IBM, jangan mengedit CSV.")
        else:
            print("Checksum CSV: valid")
    if problems:
        print("\nBELUM SIAP UNTUK REPRODUKSI REFERENSI:")
        for problem in problems:
            print("- " + problem)
        return 1
    print(f"\nSIAP MENJALANKAN NOTEBOOK ({count} pustaka sesuai).")
    return 0

if __name__ == "__main__":
    sys.exit(main())
