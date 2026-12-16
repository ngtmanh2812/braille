import pytest

from evaluation.benchmark import evaluate_manifest
from evaluation.metrics import _dot_counts, character_error_rate, levenshtein_distance


def test_levenshtein_and_cer():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert character_error_rate("abc", "axc") == 1 / 3
    assert character_error_rate("", "") == 0


def test_dot_counts_uses_optimal_bipartite_matching():
    assert _dot_counts([(3, 0), (-4, 0)], [(0, 0), (8, 0)], tolerance=5.0) == (2, 0, 0)


def test_evaluate_manifest_rejects_empty_or_unknown_split(tmp_path):
    manifest = tmp_path / "labels.csv"
    manifest.write_text("path,text,source_id,split,dot_centers_json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No evaluation entries"):
        evaluate_manifest(manifest, split="nonexistent")
