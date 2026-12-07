"""src.data.classes: class names and image listing read from the dataset."""

import pytest
import yaml

from src.data.classes import list_images, load_class_names, normalize_names


def test_list_and_mapping_names_are_normalized_to_int_ids():
    assert normalize_names(["a", "b"]) == {0: "a", 1: "b"}
    assert normalize_names({"1": "b", 0: "a"}) == {0: "a", 1: "b"}


@pytest.mark.parametrize("names", [[], {1: "b"}, {0: "a", 2: "c"}])
def test_ids_must_be_contiguous_from_zero(names):
    with pytest.raises(ValueError, match="0..n-1"):
        normalize_names(names)


def test_load_reads_names_and_rejects_a_yaml_without_them(tmp_path):
    good = tmp_path / "good.yaml"
    good.write_text(yaml.safe_dump({"names": {0: "pedestrian", 1: "car"}}))
    assert load_class_names(good) == {0: "pedestrian", 1: "car"}
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"path": "x"}))
    with pytest.raises(ValueError, match="names"):
        load_class_names(bad)


def test_list_images_takes_png_and_jpeg_sorted_and_skips_other_files(tmp_path):
    for name in ("b.JPG", "a.png", "c.jpeg", "notes.txt", "d.gif"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "sub.png").mkdir()
    assert [p.name for p in list_images(tmp_path)] == ["a.png", "b.JPG", "c.jpeg"]
