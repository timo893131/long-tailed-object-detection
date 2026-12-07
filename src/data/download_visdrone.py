"""Download VisDrone2019-DET and convert it to YOLO format, using Ultralytics' own recipe.

    python -m src.data.download_visdrone --out data/visdrone

Ultralytics ships `VisDrone.yaml` with the download URLs (its GitHub release
mirror) and the annotation converter (ignored regions skipped, class ids
shifted to 0..9). Reusing it instead of a hand-written converter keeps the
labels identical to what every other Ultralytics user trains on. Result:
<out>/images/{train,val,test}/*.jpg and <out>/labels/{train,val,test}/*.txt
(test = test-dev). The data is never committed (`data/` is gitignored).
"""

import argparse
import tempfile
from pathlib import Path

import yaml

EXPECTED_IMAGES = {"train": 6471, "val": 548}  # as documented in Ultralytics' VisDrone.yaml


def ultralytics_visdrone_cfg() -> dict:
    """The dataset definition bundled with the installed Ultralytics."""
    import ultralytics

    return yaml.safe_load((Path(ultralytics.__file__).parent / "cfg" / "datasets" / "VisDrone.yaml").read_text())


def download(out: Path) -> Path:
    """Download + convert into `out` (skipped when already there); returns `out`. Checks the image counts."""
    from ultralytics.data.utils import check_det_dataset

    out = out.resolve()
    cfg = {**ultralytics_visdrone_cfg(), "path": str(out)}
    with tempfile.TemporaryDirectory() as tmp:
        cfg_path = Path(tmp) / "VisDrone.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        check_det_dataset(str(cfg_path), autodownload=True)
    verify(out)
    return out


def verify(root: Path) -> None:
    """Raise unless every split has the documented number of images, each with a label file."""
    for split, expected in EXPECTED_IMAGES.items():
        images = sorted((root / "images" / split).glob("*.jpg"))
        labels = {p.stem for p in (root / "labels" / split).glob("*.txt")}
        if len(images) != expected:
            raise RuntimeError(f"{root}/images/{split}: {len(images)} images, expected {expected}")
        missing = [p.name for p in images if p.stem not in labels]
        if missing:
            raise RuntimeError(f"{len(missing)} {split} images without labels, e.g. {missing[:3]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    print(download(parser.parse_args().out))


if __name__ == "__main__":
    main()
