import argparse
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.relpath(Path(__file__).parent.parent))

from exp.exp1_gradient_norm import run as gradient_analysis
from exp.exp2_real_world import run as real_world_experiments
from exp.exp3_fractional_order import run as fractional_order_analysis
from figure.fig1_architecture import export_architecture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    export_architecture()
    gradient_analysis(resume=args.resume)
    real_world_experiments(device=args.device, resume=args.resume, search=args.search)
    fractional_order_analysis(device=args.device, resume=args.resume)


if __name__ == "__main__":
    main()
