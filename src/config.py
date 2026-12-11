from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
CHARTS = OUTPUTS / "charts"
METRICS = OUTPUTS / "metrics"
MODEL = ROOT / "models" / "cinematch.npz"
