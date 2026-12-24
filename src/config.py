"""Global configuration for the Flow Matching reproduction project."""
from pathlib import Path
import os
import torch

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
DATA = ROOT / "data"

for _d in (RESULTS, FIGURES, DATA):
    _d.mkdir(parents=True, exist_ok=True)

# CPU is the target environment; set torch threads to use available cores efficiently.
torch.set_num_threads(min(8, os.cpu_count() or 4))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 2026
