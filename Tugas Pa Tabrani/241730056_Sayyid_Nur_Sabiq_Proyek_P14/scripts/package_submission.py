"""Package only current project files; never include raw data or credentials."""
from pathlib import Path
import zipfile
from src.verify_artifacts import verify
ROOT=Path(__file__).resolve().parents[1]
def package():
    verify(ROOT)
    target=ROOT.parent/(ROOT.name+'.zip')
    ignore={'__pycache__','.pytest_cache','.ipynb_checkpoints','.venv','.git','dist'}
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(ROOT.rglob('*')):
            if not p.is_file(): continue
            r=p.relative_to(ROOT)
            if any(x in ignore for x in r.parts) or p.suffix in {'.zip','.pyc','.part'} or p.name.startswith('.env'): continue
            if r.parts[:2]==('data','raw') and p.name!='README.md': continue
            if p.name.lower() in {'credentials.json','secrets.json','token.json','id_rsa','id_ed25519'} or p.suffix in {'.pem','.key'}: continue
            z.write(p,Path(ROOT.name)/r)
    print(target)
    return target
if __name__=='__main__': package()
