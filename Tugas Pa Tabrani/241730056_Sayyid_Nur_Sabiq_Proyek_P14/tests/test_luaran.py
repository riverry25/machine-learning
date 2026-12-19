"""Check expanded deliverables against the same experiment artifacts."""
from pathlib import Path
import pandas as pd
from docx import Document
ROOT=Path(__file__).resolve().parents[1]
def test_word_and_markdown_deliverables():
    r=pd.read_csv(ROOT/'outputs/tables/01_nested_cv.csv').iloc[0]
    for p in ['article/Draf_Metode_dan_Hasil_Artikel_UAS_P14.docx','docs/Model_Card_P14.docx','docs/Analisis_Visualisasi_dan_Kesalahan.docx']:
        d=Document(ROOT/p); text='\n'.join(x.text for x in d.paragraphs)+'\n'+'\n'.join(c.text for t in d.tables for row in t.rows for c in row.cells)
        assert f'{r.ROC_AUC:.4f}' in text and 'historical holdout' in text.lower()
    card=(ROOT/'MODEL_CARD.md').read_text(); assert all(f'## {i}.' in card for i in range(1,9))
    report=(ROOT/'docs/analisis_visualisasi_dan_kesalahan.md').read_text()
    assert all(p.name in report for p in (ROOT/'outputs/figures').glob('*.png'))
    assert (ROOT/'docs/checklist_kepatuhan_P14.md').is_file()


def test_overfit_evidence():
    import numpy as np
    t=ROOT/'outputs/tables'; d=pd.read_csv(t/'10_overfit_per_fold.csv'); s=pd.read_csv(t/'10_overfit_summary.csv')
    assert len(d)==25 and len(s)==5 and not d.duplicated(['Model','Fold']).any()
    assert np.allclose(d.AUC_gap,d.Train_AUC-d.Validation_AUC)
    assert np.allclose(d.F1_gap,d.Train_F1-d.Validation_F1)
    assert '10_overfit_summary.csv' in (ROOT/'README.md').read_text()
    assert '10_overfit_summary.csv' in (ROOT/'article/hasil.md').read_text()
