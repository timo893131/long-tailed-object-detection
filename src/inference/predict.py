"""Inference CLI: run a trained checkpoint over a directory of images and
write a submission CSV in the format:

    Image_ID,PredictionString
    1,<conf> <bb_left> <bb_top> <bb_width> <bb_height> <class> ...

Kept for format compatibility with the reference Kaggle competition format
even though this project does not submit to Kaggle (see SPEC.md §1.2) — it
doubles as the format for any external evaluation against held-out images.
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference and write a submission CSV.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to a trained checkpoint (.pt).")
    parser.add_argument("--images", type=Path, required=True, help="Directory of images to run inference on.")
    parser.add_argument("--out", type=Path, default=Path("outputs/submissions/submission.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raise NotImplementedError(f"Inference pipeline not implemented yet (weights={args.weights}).")


if __name__ == "__main__":
    main()
