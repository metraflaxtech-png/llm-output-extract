"""Command-line interface for llm-output-extract."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, List, Optional

from . import __version__
from .extract import ExtractionError, extract_all
from .schema import SchemaError, validate

EXIT_OK = 0
EXIT_NOT_FOUND = 1
EXIT_USAGE = 2
EXIT_INVALID = 3


def _read(path: Optional[str]) -> str:
    if path is None or path == "-":
        data = sys.stdin.buffer.read()
    else:
        with open(path, "rb") as f:
            data = f.read()
    return data.decode("utf-8-sig", errors="replace")


def _emit(text: str, args: argparse.Namespace) -> int:
    """Print the result, or write it to --output as UTF-8 with \\n endings.

    Returns EXIT_OK when the text reached its destination and EXIT_USAGE when
    the output file cannot be written, so an unusable path reports an error
    instead of a traceback.
    """
    if args.output:
        try:
            with open(args.output, "w", encoding="utf-8", newline="\n") as f:
                f.write(text + "\n")
        except OSError as exc:
            print(
                f"llm-output-extract: cannot write {args.output}: {exc.strerror or exc}",
                file=sys.stderr,
            )
            return EXIT_USAGE
        return EXIT_OK
    print(text)
    return EXIT_OK


def _dump(value: Any, compact: bool, indent: int = 2, sort_keys: bool = False) -> str:
    if compact:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)
    return json.dumps(value, ensure_ascii=False, indent=indent, sort_keys=sort_keys)


def _indent(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}")
    if not 0 <= n <= 8:
        raise argparse.ArgumentTypeError("must be between 0 and 8")
    return n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-output-extract",
        description="Extract structured data (JSON, or XML-style tags) from an LLM reply and optionally validate it against a JSON Schema.",
        epilog="Exit codes: 0 ok, 1 nothing found, 2 usage or input error, 3 found but invalid against --schema or repaired with --strict.",
    )
    p.add_argument("file", nargs="?", help="file with the LLM reply (default: stdin)")
    p.add_argument("--schema", metavar="SCHEMA.json", help="keep only candidates that validate against this JSON Schema")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="output every candidate, best first, instead of only the best")
    group.add_argument("--pick", type=int, metavar="N", help="output the Nth candidate (1-based, matching --all order)")
    p.add_argument("--report", action="store_true", help="output JSON with the value plus where it was found and which repairs were applied")
    p.add_argument("--strict", action="store_true", help="fail (exit 3) if the chosen candidate needed repairs")
    p.add_argument("--no-repair", action="store_true", help="only accept exact JSON; do not fix trailing commas, quotes, etc.")
    p.add_argument("--json-lines", action="store_true", help="read two or more complete JSON values on separate lines as a list")
    p.add_argument("--no-xml", action="store_true", help="do not convert XML-style tags to JSON")
    p.add_argument("--tag", metavar="NAME", help="print the text inside <NAME>...</NAME> instead of extracting JSON")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--compact", action="store_true", help="print JSON on one line")
    output.add_argument("--indent", type=_indent, metavar="N", help="indent JSON by N spaces (0-8, default 2)")
    p.add_argument("--sort-keys", action="store_true", help="sort object keys, so two runs with the same content produce the same output")
    p.add_argument("--raw", action="store_true", help="print string values without JSON quotes (incompatible with --report)")
    p.add_argument("--check", action="store_true", help="print nothing; use the exit code only")
    p.add_argument("-o", "--output", metavar="FILE", help="write the JSON result to FILE as UTF-8 instead of stdout")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.raw and args.report:
        print("llm-output-extract: --raw cannot be used with --report", file=sys.stderr)
        return EXIT_USAGE
    try:
        text = _read(args.file)
    except OSError as e:
        print(f"llm-output-extract: cannot read {args.file}: {e.strerror}", file=sys.stderr)
        return EXIT_USAGE

    if args.tag:
        from .extract import extract_tags
        tags = extract_tags(text, args.tag)
        if not tags:
            print(f"llm-output-extract: no <{args.tag}>...</{args.tag}> element found", file=sys.stderr)
            return EXIT_NOT_FOUND
        if not args.check:
            print("\n".join(tags) if args.all else tags[-1])
        return EXIT_OK

    schema = None
    if args.schema:
        try:
            with open(args.schema, "r", encoding="utf-8-sig") as f:
                schema = json.load(f)
            validate(None, schema) if isinstance(schema, bool) else None
        except OSError as e:
            print(f"llm-output-extract: cannot read schema {args.schema}: {e.strerror}", file=sys.stderr)
            return EXIT_USAGE
        except ValueError as e:
            print(f"llm-output-extract: schema {args.schema} is not valid JSON: {e}", file=sys.stderr)
            return EXIT_USAGE

    lenient = not args.no_repair
    cands = extract_all(text, lenient=lenient, xml=not args.no_xml, json_lines=args.json_lines)
    if not cands:
        print("llm-output-extract: no JSON or XML data found", file=sys.stderr)
        return EXIT_NOT_FOUND

    try:
        errors = {id(c): (validate(c.value, schema) if schema is not None else []) for c in cands}
    except SchemaError as e:
        print(f"llm-output-extract: bad schema: {e}", file=sys.stderr)
        return EXIT_USAGE

    if args.pick is not None and args.pick < 1:
        print(f"llm-output-extract: --pick must be >= 1, got {args.pick}", file=sys.stderr)
        return EXIT_USAGE

    if args.all:
        chosen = cands
        if schema is not None:
            chosen = [c for c in cands if not errors[id(c)]]
        if not chosen:
            _print_invalid(cands[0], errors[id(cands[0])])
            return EXIT_INVALID
    else:
        valid = [c for c in cands if not errors[id(c)]]
        if schema is not None and not valid:
            _print_invalid(cands[0], errors[id(cands[0])])
            return EXIT_INVALID
        pool = valid if schema is not None else cands
        if args.pick is not None:
            if args.pick > len(pool):
                print(
                    f"llm-output-extract: requested candidate #{args.pick}, but only {len(pool)} candidate(s) found",
                    file=sys.stderr,
                )
                return EXIT_NOT_FOUND
            chosen = [pool[args.pick - 1]]
        else:
            chosen = [pool[0]]

    failed_strict = args.strict and any(c.repairs for c in chosen)
    if failed_strict:
        for c in chosen:
            if c.repairs:
                print(f"llm-output-extract: needed repairs: {', '.join(c.repairs)}", file=sys.stderr)
    rc = EXIT_INVALID if failed_strict else EXIT_OK

    if args.check:
        return rc
    indent = 2 if args.indent is None else args.indent
    if args.report:
        items = []
        for c in chosen:
            d = c.to_dict()
            if schema is not None:
                d["valid"] = not errors[id(c)]
                d["errors"] = [str(e) for e in errors[id(c)]]
            items.append(d)
        emit_rc = _emit(_dump(items if args.all else items[0], args.compact, indent, args.sort_keys), args)
    elif args.raw and args.all:
        lines = [
            c.value if isinstance(c.value, str) else _dump(c.value, args.compact, indent, args.sort_keys)
            for c in chosen
        ]
        emit_rc = _emit("\n".join(lines), args)
    elif args.all:
        emit_rc = _emit(_dump([c.value for c in chosen], args.compact, indent, args.sort_keys), args)
    elif args.raw and isinstance(chosen[0].value, str):
        emit_rc = _emit(chosen[0].value, args)
    else:
        emit_rc = _emit(_dump(chosen[0].value, args.compact, indent, args.sort_keys), args)
    return emit_rc or rc


def _print_invalid(best, errs) -> None:
    print("llm-output-extract: structured data was found, but it does not match the schema:", file=sys.stderr)
    for e in errs:
        print(f"  {e}", file=sys.stderr)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
