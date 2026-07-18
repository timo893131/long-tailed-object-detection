"""Tests for src.analysis.report_generator."""

from unittest.mock import MagicMock

from src.analysis.report_generator import (
    build_analysis_prompt,
    generate_result_analysis,
)

SAMPLE_METRICS = {
    "class_names": ["car", "hov", "person", "motorcycle"],
    "class_counts": [23275, 1345, 3363, 5348],
    "baseline": {
        "mAP50": 0.665,
        "mAP50_95": 0.239,
        "per_class_mAP50": {
            "car": 0.910,
            "hov": 0.822,
            "person": 0.267,
            "motorcycle": 0.661,
        },
    },
    "long_tail": {
        "mAP50": 0.673,
        "mAP50_95": 0.245,
        "per_class_mAP50": {
            "car": 0.909,
            "hov": 0.863,
            "person": 0.271,
            "motorcycle": 0.649,
        },
        "class_weights": [0.892, 1.273, 0.936, 0.899],
    },
}


class TestBuildAnalysisPrompt:
    def test_includes_overall_metrics(self):
        prompt = build_analysis_prompt(SAMPLE_METRICS)

        assert "0.665" in prompt
        assert "0.673" in prompt

    def test_includes_per_class_deltas(self):
        prompt = build_analysis_prompt(SAMPLE_METRICS)

        assert "hov" in prompt
        assert "0.822" in prompt
        assert "0.863" in prompt

    def test_includes_class_weights(self):
        prompt = build_analysis_prompt(SAMPLE_METRICS)

        assert "1.273" in prompt


class TestGenerateResultAnalysis:
    def test_calls_claude_and_extracts_text(self):
        fake_text_block = MagicMock()
        fake_text_block.type = "text"
        fake_text_block.text = "## Result Analysis\n\nThe long-tail model improves..."
        fake_response = MagicMock()
        fake_response.content = [fake_text_block]
        fake_client = MagicMock()
        fake_client.messages.create.return_value = fake_response

        result = generate_result_analysis(SAMPLE_METRICS, client=fake_client)

        assert result == "## Result Analysis\n\nThe long-tail model improves..."
        fake_client.messages.create.assert_called_once()
        call_kwargs = fake_client.messages.create.call_args.kwargs
        assert call_kwargs["model"] == "claude-opus-4-8"
        assert call_kwargs["thinking"] == {"type": "adaptive"}
