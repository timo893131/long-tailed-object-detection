"""Build a train / val / test split that keeps model selection and final scoring apart.

Design (see the project plan in the S1 PR):
- The original 95-image `images/val` becomes the **test** set. It is never used
  for checkpoint selection, so earlier single-run numbers on the same images
  stay comparable.
- A new validation set (for `best.pt` selection) is carved out of the original
  855 training images.
- Aerial datasets are often cut from video, so near-identical frames can sit
  on both sides of a split and inflate scores. Every image gets a 64-bit
  difference hash (dHash); training images within `near_duplicate_hamming`
  bits of any test image are dropped from training (if that removes more than
  `max_leak_drop_fraction` of training data the split is kept as-is and the
  report flags the overlap instead of silently shrinking the data), and
  near-duplicate training images are grouped so a group never straddles
  train/val.
- Among many seeded random group selections, the validation set whose
  per-class instance shares are closest to the training pool (and that
  contains every class) wins.
- Optional `train_subset`: after the validation set is carved out of the full
  pool, a seeded random sample of this many images is kept for training, so a
  large dataset fits the GPU budget. Validation is chosen first, from the whole
  pool, so it stays representative; the sample is listed in train.txt.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from src.data.classes import list_images, load_class_names


def dhash(image_path: Path, hash_size: int = 8) -> int:
    """64-bit difference hash: robust to resizing/compression, sensitive to scene content."""
    with Image.open(image_path) as img:
        small = np.asarray(img.convert("L").resize((hash_size + 1, hash_size), Image.BILINEAR), dtype=float)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_matrix(hashes_a: list[int], hashes_b: list[int], chunk: int = 512) -> np.ndarray:
    """Pairwise Hamming distances between two lists of 64-bit hashes.

    Computed in row chunks with a byte popcount table: unpacking every bit of
    an all-pairs XOR needs 64 bytes per pair (2.7 GB for 6.5k images).
    """
    a = np.array(hashes_a, dtype=np.uint64)
    b = np.array(hashes_b, dtype=np.uint64)[None, :]
    out = np.empty((len(a), b.shape[1]), dtype=np.uint8)
    for start in range(0, len(a), chunk):
        xor = np.ascontiguousarray(a[start:start + chunk, None] ^ b)
        out[start:start + chunk] = _POPCOUNT[xor.view(np.uint8)].reshape(*xor.shape, 8).sum(axis=-1)
    return out


def near_duplicate_groups(hashes: list[int], threshold: int) -> list[int]:
    """Union-find group id per item: items within `threshold` bits are transitively grouped."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if hashes:
        dist = hamming_matrix(hashes, hashes)
        for i, j in zip(*np.nonzero(np.triu(dist <= threshold, k=1))):
            parent[find(int(i))] = find(int(j))
    return [find(i) for i in range(len(hashes))]


def _class_shares(counts_list: list[dict[int, int]], num_classes: int) -> np.ndarray:
    total = np.zeros(num_classes)
    for counts in counts_list:
        for c, n in counts.items():
            total[c] += n
    return total / total.sum() if total.sum() else total


def choose_val_groups(
    group_ids: list[int], class_counts: list[dict[int, int]], val_size: int, seed: int, num_classes: int, trials: int = 500
) -> list[int]:
    """Indices of items for validation: whole groups, about `val_size` items, class mix closest to the pool."""
    if val_size >= len(group_ids):
        raise ValueError(f"val_size={val_size} must be smaller than the training pool ({len(group_ids)} images)")
    members: dict[int, list[int]] = {}
    for idx, g in enumerate(group_ids):
        members.setdefault(g, []).append(idx)
    pool_shares = _class_shares(class_counts, num_classes)
    rng = random.Random(seed)
    best, best_score = None, float("inf")
    for _ in range(trials):
        order = list(members)
        rng.shuffle(order)
        chosen: list[int] = []
        for g in order:
            if len(chosen) >= val_size:
                break
            chosen.extend(members[g])
        shares = _class_shares([class_counts[i] for i in chosen], num_classes)
        missing = sum(1 for c in range(num_classes) if shares[c] == 0 and pool_shares[c] > 0)
        score = float(np.abs(shares - pool_shares).sum()) + 10.0 * missing + 0.01 * abs(len(chosen) - val_size)
        if score < best_score:
            best, best_score = sorted(chosen), score
    return best


def label_path_for(image_path: Path) -> Path:
    """YOLO label file for an image: last `images` path component -> `labels`, suffix -> .txt."""
    parts = list(image_path.parts)
    idx = len(parts) - 1 - parts[::-1].index("images")
    parts[idx] = "labels"
    return Path(*parts).with_suffix(".txt")


def image_class_counts(image_path: Path) -> dict[int, int]:
    """Instances per class id in one image's label file (missing file -> error)."""
    label = label_path_for(image_path)
    if not label.exists():
        raise FileNotFoundError(f"label file missing for {image_path}: expected {label}")
    counts: dict[int, int] = {}
    for line in label.read_text().splitlines():
        if line.strip():
            class_id = int(line.split()[0])
            counts[class_id] = counts.get(class_id, 0) + 1
    return counts


def image_size_histogram(image_paths: list[Path]) -> dict[str, int]:
    """{"WxH": count}, most common first -- frame sizes matter for resolution and slicing choices."""
    sizes: dict[str, int] = {}
    for path in image_paths:
        with Image.open(path) as img:
            key = f"{img.width}x{img.height}"
        sizes[key] = sizes.get(key, 0) + 1
    return dict(sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0])))


def class_image_frequency(image_paths: list[Path], class_names: dict[int, str]) -> dict[str, float]:
    """Share of images containing each class (the f(c) of Repeat Factor Sampling)."""
    present = [set(image_class_counts(p)) for p in image_paths]
    n = max(len(present), 1)
    return {name: sum(cid in classes for classes in present) / n for cid, name in class_names.items()}


def build_split(dataset_root: Path, settings: dict, class_names: dict[int, str]) -> dict:
    """Compute the split and a report; pure function of the data, `settings` and the class names."""
    train_dir = dataset_root / settings["train_pool"]
    test_dir = dataset_root / settings["test_from"]
    train_images = list_images(train_dir) if train_dir.is_dir() else []
    test_images = list_images(test_dir) if test_dir.is_dir() else []
    if not train_images or not test_images:
        raise FileNotFoundError(f"no images under {train_dir} or {test_dir}")

    train_hashes = [dhash(p) for p in train_images]
    test_hashes = [dhash(p) for p in test_images]
    to_test = hamming_matrix(train_hashes, test_hashes).min(axis=1)
    threshold = int(settings["near_duplicate_hamming"])
    leaking = to_test <= threshold
    drop_fraction = float(leaking.mean())
    drop = leaking if drop_fraction <= float(settings["max_leak_drop_fraction"]) else np.zeros_like(leaking)

    keep = [i for i in range(len(train_images)) if not drop[i]]
    counts = [image_class_counts(train_images[i]) for i in keep]
    groups = near_duplicate_groups([train_hashes[i] for i in keep], threshold)
    val_local = set(
        choose_val_groups(groups, counts, int(settings["val_size"]), int(settings["seed"]), len(class_names))
    )
    train_rest = [train_images[keep[i]] for i in range(len(keep)) if i not in val_local]
    subset = settings.get("train_subset")
    if subset is not None:
        subset = int(subset)
        if not 0 < subset <= len(train_rest):
            raise ValueError(f"train_subset={subset} must be in 1..{len(train_rest)} (training images left after val)")
        train_rest = sorted(random.Random(int(settings["seed"])).sample(train_rest, subset), key=lambda p: p.name)

    split = {
        "train": train_rest,
        "val": [train_images[keep[i]] for i in sorted(val_local)],
        "test": test_images,
    }
    report = {
        "settings": settings,
        "dataset_root": str(dataset_root.resolve()),
        "names": {int(k): v for k, v in class_names.items()},
        "sizes": {k: len(v) for k, v in split.items()},
        "leakage": {
            "near_duplicate_hamming": threshold,
            "train_images_near_a_test_image": int(leaking.sum()),
            "fraction": drop_fraction,
            "dropped_from_train": int(drop.sum()),
            "unresolved": bool(leaking.any() and not drop.any()),
            "min_hamming_to_test_histogram": {str(d): int((to_test == d).sum()) for d in range(0, 17)},
        },
        "train_pool_after_val": len(keep) - len(val_local),
        "train_subset": subset,
        "train_pool_near_duplicate_groups": {
            "num_groups": len(set(groups)),
            "largest_group": max(groups.count(g) for g in set(groups)),
        },
        "image_sizes": {k: image_size_histogram(v) for k, v in split.items()},
        "train_class_image_frequency": class_image_frequency(split["train"], class_names),
        "class_counts": {
            name: {k: count_class(v, cid) for k, v in split.items()}
            for cid, name in class_names.items()
        },
    }
    return {"split": split, "report": report}


def count_class(image_paths: list[Path], class_id: int) -> int:
    """Instances of `class_id` across the label files of `image_paths`."""
    return sum(image_class_counts(p).get(class_id, 0) for p in image_paths)


def write_split(result: dict, out_dir: Path, dataset_root: Path, class_names: dict[int, str]) -> Path:
    """Write train/val/test lists, the report and an Ultralytics data YAML; return the YAML path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, paths in result["split"].items():
        (out_dir / f"{name}.txt").write_text("".join(f"{p.resolve()}\n" for p in paths))
    (out_dir / "split_report.json").write_text(json.dumps(result["report"], indent=2, default=str))
    data_yaml = out_dir / "data.yaml"
    content = {
        "path": str(dataset_root.resolve()),
        "train": str((out_dir / "train.txt").resolve()),
        "val": str((out_dir / "val.txt").resolve()),
        "test": str((out_dir / "test.txt").resolve()),
        "names": class_names,
    }
    data_yaml.write_text(yaml.safe_dump(content, sort_keys=False))
    return data_yaml


def materialize_split(split_config_path: Path, out_dir: Path) -> Path:
    """Create the split once (idempotent: reused if the same settings were already written)."""
    settings = yaml.safe_load(split_config_path.read_text())
    dataset_cfg_path = (split_config_path.parent / settings["dataset"]).resolve()
    dataset_cfg = yaml.safe_load(dataset_cfg_path.read_text())
    dataset_root = (dataset_cfg_path.parent / dataset_cfg["path"]).resolve()
    class_names = load_class_names(dataset_cfg_path)
    report_path = out_dir / "split_report.json"
    if report_path.exists():
        existing = json.loads(report_path.read_text())
        same = (existing["settings"] == settings and existing.get("dataset_root") == str(dataset_root)
                and {int(k): v for k, v in existing.get("names", {}).items()} == class_names)
        if same:
            return out_dir / "data.yaml"
        trained = [p for p in out_dir.parent.parent.glob("runs/*/train_done.json")]
        print(f"[split] {out_dir.name}: settings, dataset or class names changed -- rebuilding the split"
              + (f"; {len(trained)} finished runs under this output root used the old one" if trained else ""))
    return write_split(build_split(dataset_root, settings, class_names), out_dir, dataset_root, class_names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the leak-checked train/val/test split.")
    parser.add_argument("--config", type=Path, required=True, help="configs/data/split_*.yaml")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for lists and report.")
    args = parser.parse_args()
    data_yaml = materialize_split(args.config, args.out)
    print(json.dumps(json.loads((args.out / "split_report.json").read_text()), indent=2))
    print(f"Wrote {data_yaml}")


if __name__ == "__main__":
    main()
