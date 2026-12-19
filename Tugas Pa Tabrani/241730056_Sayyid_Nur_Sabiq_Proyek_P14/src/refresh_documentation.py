"""Refresh the academic deliverables without retraining."""
from pathlib import Path
from src.sync_artifacts import synchronize
from src.verify_artifacts import verify
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    synchronize(root)
    verify(root)
