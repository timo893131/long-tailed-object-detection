"""Per-class object count / imbalance-ratio statistics for the dataset.

Long-tail severity (car:hov ~= 17.3:1) is measured here so training configs
(see configs/train/longtail_lossreweight.yaml) can derive re-weighting
coefficients from real data rather than hardcoded guesses.
"""

from pathlib import Path


def count_objects_per_class(labels_dir: Path) -> dict[int, int]:
    """Count objects per class id across all YOLO-format .txt label files in labels_dir."""
    counts: dict[int, int] = {}
    if not labels_dir.is_dir():
        return counts

    for label_file in sorted(labels_dir.glob("*.txt")):
        for line_no, line in enumerate(label_file.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(
                    f"{label_file}: line {line_no} has {len(fields)} fields, expected 5: {line!r}"
                )
            try:
                class_id = int(fields[0])
            except ValueError as exc:
                raise ValueError(
                    f"{label_file}: line {line_no} has a non-integer class id: {line!r}"
                ) from exc
            counts[class_id] = counts.get(class_id, 0) + 1

    return counts


def class_weights_from_counts(counts: dict[int, int], beta: float = 0.999) -> dict[int, float]:
    """Derive class-balanced re-weighting coefficients (Cui et al., 2019) from raw counts."""
    if not counts:
        raise ValueError("counts is empty; cannot compute class weights")

    zero_count_classes = sorted(c for c, n in counts.items() if n <= 0)
    if zero_count_classes:
        raise ValueError(
            f"class(es) {zero_count_classes} have a non-positive count; "
            "class-balanced weights are undefined for unobserved classes"
        )

    raw_weights = {
        class_id: (1.0 - beta) / (1.0 - beta**n) for class_id, n in counts.items()
    }
    mean_raw_weight = sum(raw_weights.values()) / len(raw_weights)
    return {class_id: w / mean_raw_weight for class_id, w in raw_weights.items()}
