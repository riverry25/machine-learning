"""Re-run the canonical notebook on a clean kernel, then verify generated artifacts."""
from pathlib import Path
from nbclient import NotebookClient
import nbformat
from src.verify_artifacts import verify
ROOT=Path(__file__).resolve().parents[1]
NOTEBOOK=ROOT/'241730056_Sayyid_Nur_Sabiq_Proyek_P14.ipynb'
def main():
    nb=nbformat.read(NOTEBOOK,as_version=4)
    client=NotebookClient(nb,timeout=1800,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
    client.execute()
    nbformat.write(nb,NOTEBOOK)
    verify(ROOT)
    print('Run All completed and artifacts verified.')
if __name__=='__main__': main()
