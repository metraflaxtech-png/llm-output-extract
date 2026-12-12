import pytest

import llm_output_extract as api


def test_extract_json_returns_best_candidate_value():
    assert api.extract_json('Draft: {"n": 1}\n```json\n{"n": 2}\n```') == {"n": 2}


def test_extract_json_filters_candidates_by_schema():
    assert api.extract_json('{"debug": true} then {"name": "Ada"}',
                            schema={"type": "object", "required": ["name"]}) == {"name": "Ada"}


@pytest.mark.parametrize("default", [None, False, 0, [], {}, ...])
def test_extract_json_preserves_explicit_default(default):
    assert api.extract_json("No structured answer", default=default) is default


def test_extract_json_raises_without_default():
    with pytest.raises(api.ExtractionError):
        api.extract_json("No structured answer")


def test_extract_json_default_for_schema_mismatch():
    assert api.extract_json('{"other": 1}', schema={"required": ["name"]}, default=None) is None
