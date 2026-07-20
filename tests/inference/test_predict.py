"""Tests for src.inference.predict."""

from pathlib import Path

from src.inference.predict import (
    assign_image_ids,
    format_prediction_string,
    xyxy_to_ltwh,
)


class TestXyxyToLtwh:
    def test_converts_corner_format_to_left_top_width_height(self):
        assert xyxy_to_ltwh((10.0, 20.0, 30.0, 50.0)) == (10.0, 20.0, 20.0, 30.0)

    def test_zero_area_box(self):
        assert xyxy_to_ltwh((5.0, 5.0, 5.0, 5.0)) == (5.0, 5.0, 0.0, 0.0)


class TestFormatPredictionString:
    def test_empty_detections_returns_empty_string(self):
        assert format_prediction_string([], [], []) == ""

    def test_single_detection(self):
        result = format_prediction_string([2], [0.91], [(10.0, 20.0, 30.0, 40.0)])

        assert result == "0.910000 10.00 20.00 30.00 40.00 2"

    def test_multiple_detections_are_space_separated(self):
        result = format_prediction_string(
            [0, 3],
            [0.8, 0.5],
            [(1.0, 2.0, 3.0, 4.0), (5.0, 6.0, 7.0, 8.0)],
        )

        assert result == "0.800000 1.00 2.00 3.00 4.00 0 0.500000 5.00 6.00 7.00 8.00 3"


class TestAssignImageIds:
    def test_assigns_sequential_ids_in_sorted_filename_order(self):
        paths = [Path("img0003.png"), Path("img0001.png"), Path("img0002.png")]

        result = assign_image_ids(paths)

        assert result == {
            Path("img0001.png"): 1,
            Path("img0002.png"): 2,
            Path("img0003.png"): 3,
        }

    def test_empty_list_returns_empty_dict(self):
        assert assign_image_ids([]) == {}
