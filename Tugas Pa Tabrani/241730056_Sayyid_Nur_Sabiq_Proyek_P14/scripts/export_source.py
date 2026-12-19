from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
nb=nbformat.read(ROOT/'241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb',as_version=4)
(ROOT/'src/experiment.py').write_text('# Generated from the final notebook; do not edit separately.\n# Run from project root: python -m src.experiment\n\n'+'\n\n'.join(f'# %% Notebook cell {i}\n{c.source}' for i,c in enumerate(nb.cells) if c.cell_type=='code')+'\n',encoding='utf-8')
