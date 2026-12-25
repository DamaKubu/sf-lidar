"""Where recordings (data/) and results (out/) live. Set DATA_DIR to change it; the default is this repository's folder."""
import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parent.parent)).resolve()
