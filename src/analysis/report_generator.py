"""Generate the report's Result Analysis section from quantitative metrics via Gemini.

Ties the baseline-vs-long-tail comparison (per-class mAP, class-balanced weights)
to natural-language analysis text that goes straight into
a report's Result Analysis section (e.g. reports/result_analysis_yolo26s.md).

Uses Google's Gemini API (free tier available, no billing required) via the
Interactions API (client.interactions.create) in the google-genai SDK --
verified against the current SDK docs/README rather than assumed from
possibly-stale training knowledge, since the SDK moved from the older
generate_content() method to this interactions-based one.

Usage:
    python -m src.analysis.report_generator --metrics path/to/metrics.json
"""

import argparse
import json
from pathlib import Path

from google import genai

MODEL = "gemini-3.5-flash"

SYSTEM_PROMPT = (
    "You are a computer vision research assistant helping write the 'Result Analysis' "
    "section of a long-tailed object detection project report. You are given quantitative "
    "metrics comparing a baseline model against a model trained with class-balanced loss "
    "re-weighting. Write in a technical, evidence-based style: state numbers precisely, "
    "don't oversell small differences, and explicitly flag when a result could be noise "
    "from a single training run rather than a real effect. Output markdown suitable for "
    "pasting directly into a report."
)


def build_analysis_prompt(metrics: dict) -> str:
    """Render the metrics dict into the user-message text sent to Gemini."""
    class_names = metrics["class_names"]
    class_counts = metrics["class_counts"]
    baseline = metrics["baseline"]
    long_tail = metrics["long_tail"]

    lines = ["Dataset class distribution (train+val instance counts):"]
    for name, count in zip(class_names, class_counts):
        lines.append(f"- {name}: {count}")

    lines.append("\nOverall metrics:")
    lines.append(
        f"- Baseline: mAP50={baseline['mAP50']:.3f}, mAP50-95={baseline['mAP50_95']:.3f}"
    )
    lines.append(
        f"- Long-tail (class-balanced loss): mAP50={long_tail['mAP50']:.3f}, "
        f"mAP50-95={long_tail['mAP50_95']:.3f}"
    )

    lines.append("\nPer-class mAP50 (baseline -> long-tail):")
    for name in class_names:
        b = baseline["per_class_mAP50"][name]
        lt = long_tail["per_class_mAP50"][name]
        lines.append(f"- {name}: {b:.3f} -> {lt:.3f} ({(lt - b) * 100:+.1f}pp)")

    lines.append("\nClass-balanced loss weights applied (long-tail run only):")
    for name, weight in zip(class_names, long_tail["class_weights"]):
        lines.append(f"- {name}: {weight:.3f}")

    lines.append(
        "\nWrite the 'Result Analysis' section: summarize the quantitative improvement, "
        "call out the per-class pattern (does the rarest class improve the most?), and "
        "give a one-paragraph honest caveat about single-run statistical significance."
    )
    return "\n".join(lines)


def generate_result_analysis(metrics: dict, client: "genai.Client | None" = None) -> str:
    """Call Gemini to turn `metrics` into report-ready Result Analysis markdown."""
    client = client or genai.Client()
    interaction = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM_PROMPT,
        input=build_analysis_prompt(metrics),
    )
    return interaction.output_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the report's Result Analysis section via Gemini.")
    parser.add_argument("--metrics", type=Path, required=True, help="Path to a JSON file matching the metrics schema.")
    parser.add_argument("--out", type=Path, default=Path("reports/result_analysis.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = json.loads(args.metrics.read_text())
    analysis = generate_result_analysis(metrics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(analysis)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
