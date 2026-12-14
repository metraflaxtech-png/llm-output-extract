import json

import pytest

from conftest import fence
from llm_output_extract.cli import main


@pytest.fixture
def reply(tmp_path):
    p = tmp_path / "reply.txt"
    p.write_text("Here you go:\n" + fence("{\n  name: 'Ada',\n  \"age\": 36,\n}") + "\nDone.", encoding="utf-8")
    return str(p)


def test_extract_from_file(reply, capsys):
    assert main([reply]) == 0
    assert json.loads(capsys.readouterr().out) == {"name": "Ada", "age": 36}


def test_extract_from_stdin(reply, capsys, monkeypatch):
    import io
    data = open(reply, "rb").read()
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(data)))
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out) == {"name": "Ada", "age": 36}


def test_report(reply, capsys):
    assert main([reply, "--report", "--compact"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["source"] == "fence"
    assert set(rep["repairs"]) == {"unquoted-keys", "single-quotes", "trailing-comma"}


def test_strict_exit_code(reply, capsys):
    assert main([reply, "--strict"]) == 3
    assert "needed repairs" in capsys.readouterr().err


def test_no_repair(reply, capsys):
    assert main([reply, "--no-repair"]) == 1


def test_nothing_found(tmp_path, capsys):
    p = tmp_path / "x.txt"
    p.write_text("plain text only", encoding="utf-8")
    assert main([str(p)]) == 1
    assert "no JSON" in capsys.readouterr().err


def test_schema_pass_and_fail(reply, tmp_path, capsys):
    ok = tmp_path / "ok.json"
    ok.write_text(json.dumps({"type": "object", "required": ["name", "age"]}), encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"type": "object", "properties": {"age": {"type": "string"}}}), encoding="utf-8")
    assert main([reply, "--schema", str(ok), "--compact"]) == 0
    assert capsys.readouterr().out.strip() == '{"name":"Ada","age":36}'
    assert main([reply, "--schema", str(bad)]) == 3
    err = capsys.readouterr().err
    assert "does not match the schema" in err and "$.age" in err


def test_schema_errors(reply, tmp_path, capsys):
    assert main([reply, "--schema", str(tmp_path / "missing.json")]) == 2
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert main([reply, "--schema", str(broken)]) == 2
    remote = tmp_path / "remote.json"
    remote.write_text(json.dumps({"$ref": "https://example.com/s.json"}), encoding="utf-8")
    assert main([reply, "--schema", str(remote)]) == 2


def test_missing_file(capsys):
    assert main(["/nonexistent/reply.txt"]) == 2


def test_all_and_report_all(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"a": 1}\n' + fence('{"b": 2}'), encoding="utf-8")
    assert main([str(p), "--all"]) == 0
    assert json.loads(capsys.readouterr().out) == [{"b": 2}, {"a": 1}]
    assert main([str(p), "--all", "--report"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert [r["value"] for r in rep] == [{"b": 2}, {"a": 1}]


def test_tag(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text("<answer>one</answer><answer>two</answer>", encoding="utf-8")
    assert main([str(p), "--tag", "answer"]) == 0
    assert capsys.readouterr().out.strip() == "two"
    assert main([str(p), "--tag", "answer", "--all"]) == 0
    assert capsys.readouterr().out.strip() == "one\ntwo"
    assert main([str(p), "--tag", "nope"]) == 1


def test_check_prints_nothing(reply, capsys):
    assert main([reply, "--check"]) == 0
    assert capsys.readouterr().out == ""


def test_unicode_output(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"city": "Pune", "note": "caf\u00e9 \u0928\u092e\u0938\u094d\u0924\u0947"}', encoding="utf-8")
    assert main([str(p), "--compact"]) == 0
    assert "caf\u00e9" in capsys.readouterr().out


def test_indent(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"a": 1, "b": {"c": 2}}', encoding="utf-8")
    assert main([str(p), "--indent", "4"]) == 0
    out = capsys.readouterr().out
    assert out == json.dumps({"a": 1, "b": {"c": 2}}, indent=4) + "\n"
    assert '    "a": 1' in out


def test_indent_default_is_two(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"a": 1}', encoding="utf-8")
    assert main([str(p)]) == 0
    assert capsys.readouterr().out == '{\n  "a": 1\n}\n'


@pytest.mark.parametrize("n", ["-1", "9", "x"])
def test_indent_out_of_range(n, tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        main([str(p), "--indent", n])
    assert e.value.code == 2
    assert "--indent" in capsys.readouterr().err


def test_indent_conflicts_with_compact(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        main([str(p), "--indent", "4", "--compact"])
    assert e.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert "0.1.0" in capsys.readouterr().out


@pytest.mark.parametrize("text", ['{"a": 1, "a": 2}', '{a: 1, a: 2,}'])
def test_strict_rejects_duplicate_keys(text, tmp_path, capsys):
    p = tmp_path / "duplicate.json"
    p.write_text(text, encoding="utf-8")
    assert main([str(p), "--report", "--strict"]) == 3
    captured = capsys.readouterr()
    assert "duplicate-keys" in captured.err
    report = json.loads(captured.out)
    assert report["value"] == {"a": 2}
    assert report["repairs"].count("duplicate-keys") == 1


def test_raw_string_and_non_string(tmp_path, capsys, monkeypatch):
    from llm_output_extract.extract import Candidate

    p = tmp_path / "str.txt"
    p.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(
        "llm_output_extract.cli.extract_all",
        lambda *a, **kw: [Candidate(value="hello world", source="json", label=None, start=0, end=5)],
    )
    assert main([str(p), "--raw"]) == 0
    assert capsys.readouterr().out == "hello world\n"

    monkeypatch.undo()
    p2 = tmp_path / "obj.txt"
    p2.write_text('{"a": 1}', encoding="utf-8")
    assert main([str(p2), "--raw"]) == 0
    assert json.loads(capsys.readouterr().out) == {"a": 1}


def test_raw_with_all_and_report_conflict(tmp_path, capsys, monkeypatch):
    from llm_output_extract.extract import Candidate

    p = tmp_path / "multi.txt"
    p.write_text("dummy", encoding="utf-8")
    monkeypatch.setattr(
        "llm_output_extract.cli.extract_all",
        lambda *a, **kw: [
            Candidate(value="first", source="json", label=None, start=0, end=1),
            Candidate(value={"b": 2}, source="json", label=None, start=2, end=3),
            Candidate(value="second", source="json", label=None, start=4, end=5),
        ],
    )
    assert main([str(p), "--all", "--raw", "--compact"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["first", '{"b":2}', "second"]

    assert main([str(p), "--raw", "--report"]) == 2
    assert "--raw cannot be used with --report" in capsys.readouterr().err


def test_pick_candidate(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"a": 1}\n' + fence('{"b": 2}'), encoding="utf-8")
    assert main([str(p), "--pick", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == {"b": 2}
    assert main([str(p), "--pick", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == {"a": 1}
    assert main([str(p), "--pick", "2", "--report"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["value"] == {"a": 1}


def test_pick_with_schema(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"a": 1}\n' + fence('{"b": 2}') + "\n" + fence('{"a": 3}'), encoding="utf-8")
    s = tmp_path / "s.json"
    s.write_text(json.dumps({"type": "object", "required": ["a"]}), encoding="utf-8")
    assert main([str(p), "--schema", str(s), "--pick", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == {"a": 1}


def test_pick_out_of_range_and_invalid(tmp_path, capsys):
    p = tmp_path / "r.txt"
    p.write_text('{"a": 1}', encoding="utf-8")
    assert main([str(p), "--pick", "2"]) == 1
    assert "only 1 candidate" in capsys.readouterr().err
    assert main([str(p), "--pick", "0"]) == 2
    assert "--pick must be >= 1" in capsys.readouterr().err


def _unsorted_reply(tmp_path):
    p = tmp_path / "reply.txt"
    p.write_text('{"b": 1, "a": {"z": 1, "y": 2}}', encoding="utf-8")
    return str(p)


def test_sort_keys_sorts_objects(tmp_path, capsys):
    assert main([_unsorted_reply(tmp_path), "--sort-keys"]) == 0
    out = capsys.readouterr().out
    assert out.index('"a"') < out.index('"b"')


def test_sort_keys_with_compact(tmp_path, capsys):
    assert main([_unsorted_reply(tmp_path), "--sort-keys", "--compact"]) == 0
    assert capsys.readouterr().out.strip() == '{"a":{"y":2,"z":1},"b":1}'


def test_sort_keys_with_indent_four(tmp_path, capsys):
    assert main([_unsorted_reply(tmp_path), "--sort-keys", "--indent", "4"]) == 0
    out = capsys.readouterr().out
    assert '"y": 2' in out
    assert out.index('"a"') < out.index('"b"')


def test_output_writes_the_json_to_a_file(tmp_path, capsys):
    p = tmp_path / "reply.txt"
    p.write_text(fence('{"name": "Ada"}'), encoding="utf-8")
    out = tmp_path / "result.json"

    assert main([str(p), "-o", str(out), "--compact"]) == 0
    assert capsys.readouterr().out == ""
    assert out.read_text(encoding="utf-8") == '{"name":"Ada"}\n'


def test_output_keeps_non_ascii_text(tmp_path):
    p = tmp_path / "reply.txt"
    p.write_text(fence('{"name": "Ada ünïcode"}'), encoding="utf-8")
    out = tmp_path / "result.json"

    assert main([str(p), "--output", str(out), "--compact"]) == 0
    assert out.read_bytes() == '{"name":"Ada ünïcode"}\n'.encode("utf-8")


def test_output_with_check_writes_nothing(tmp_path, capsys):
    p = tmp_path / "reply.txt"
    p.write_text(fence('{"name": "Ada"}'), encoding="utf-8")
    out = tmp_path / "result.json"

    assert main([str(p), "--check", "--output", str(out)]) == 0
    assert capsys.readouterr().out == ""
    assert not out.exists()


def test_output_error_is_a_cli_error_not_a_traceback(tmp_path, capsys):
    p = tmp_path / "reply.txt"
    p.write_text(fence('{"name": "Ada"}'), encoding="utf-8")
    out = tmp_path / "a-directory"
    out.mkdir()

    assert main([str(p), "--output", str(out)]) == 2
    err = capsys.readouterr().err
    assert "cannot write" in err
    assert "Traceback" not in err


def test_all_raw_output_writes_every_candidate(tmp_path):
    p = tmp_path / "reply.txt"
    p.write_text(
        'A: {"a": 1}\nB:\n' + fence('{"b": 2}') + '\nC:\n' + fence('{"c": 3}') + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "result.txt"

    assert main([str(p), "--all", "--raw", "--compact", "--output", str(out)]) == 0
    assert sorted(out.read_text(encoding="utf-8").splitlines()) == ['{"a":1}', '{"b":2}', '{"c":3}']
