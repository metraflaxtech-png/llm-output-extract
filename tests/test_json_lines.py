import json

import pytest

from llm_output_extract import ExtractionError, extract
from llm_output_extract.cli import main


def test_json_lines_objects_and_offsets():
    text = '  {"id": 1}\r\n\r\n {"id": 2}  \n'
    candidate = extract(text, json_lines=True)
    assert candidate.value == [{"id": 1}, {"id": 2}]
    assert candidate.repairs == ["json-lines"]
    assert text[candidate.start:candidate.end] == '{"id": 1}\r\n\r\n {"id": 2}'


def test_json_lines_accepts_all_json_value_types():
    assert extract('null\ntrue\n3\n"word"\n[1, 2]', json_lines=True).value == [None, True, 3, "word", [1, 2]]


def test_unicode_separators_inside_strings_are_not_record_boundaries():
    assert extract('"a\u2028b"\n"c\u2029d"', json_lines=True).value == ["a\u2028b", "c\u2029d"]


def test_json_lines_keeps_line_repairs():
    candidate = extract('{a: 1}\n{"a": 2, "a": 3}', json_lines=True)
    assert candidate.value == [{"a": 1}, {"a": 3}]
    assert candidate.repairs == ["json-lines", "unquoted-keys", "duplicate-keys"]


@pytest.mark.parametrize("text", ['{"a": 1}\nnot json', '{"a": 1} {"b": 2}\n{}', '{"a": 1}\n{"b":', '', ' \n '])
def test_json_lines_never_returns_a_partial_stream(text):
    with pytest.raises(ExtractionError):
        extract(text, json_lines=True)


def test_json_lines_no_repair_rejects_non_json_line():
    with pytest.raises(ExtractionError):
        extract('{a: 1}\n{"a": 2}', json_lines=True, lenient=False)


def test_json_lines_schema_applies_to_whole_list():
    candidate = extract('{"id": 1}\n{"id": 2}', json_lines=True,
                        schema={"type": "array", "minItems": 2})
    assert len(candidate.value) == 2


def test_default_extraction_is_unchanged():
    assert extract('{"id": 1}\n{"id": 2}').value == {"id": 2}


def test_json_lines_cli_report_and_strict(tmp_path, capsys):
    path = tmp_path / "reply.txt"
    path.write_text('{"id": 1}\n{"id": 2}', encoding="utf-8")
    assert main([str(path), "--json-lines", "--report"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["value"] == [{"id": 1}, {"id": 2}]
    assert report["repairs"] == ["json-lines"]
    assert main([str(path), "--json-lines", "--strict", "--check"]) == 3
    assert "json-lines" in capsys.readouterr().err
