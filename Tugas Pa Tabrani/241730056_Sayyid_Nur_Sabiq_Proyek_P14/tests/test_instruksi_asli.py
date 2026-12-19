from pathlib import Path
import hashlib, json, nbformat, re
ROOT=Path(__file__).resolve().parents[1]
def test_all_original_instruction_markdown_preserved():
    m=json.loads((ROOT/'docs/instruksi_asli_manifest.json').read_text())
    nb=nbformat.read(ROOT/'241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb',4)
    actual=[hashlib.sha256(re.sub(r"^- \[([xX])\]", "- [ ]", c.source, flags=re.M).encode()).hexdigest() for c in nb.cells if c.metadata.get('role')=='instruksi_dosen_asli']
    assert len(actual)==m['instruction_markdown_count']==18
    assert actual==m['markdown_sha256']
