import shutil
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

from exp.config import RESULTS, ROOT


def export_architecture():
    RESULTS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "figure" / "Neural.png", RESULTS / "Neural.png")


if __name__ == "__main__":
    export_architecture()
