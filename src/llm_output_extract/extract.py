"""Find and parse structured data (JSON or XML-style tags) in LLM replies."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ._lenient import loads_lenient, parse_at

__all__ = ["Candidate", "ExtractionError", "extract", "extract_json", "extract_all", "extract_tag", "extract_tags"]
_MISSING = object()


class ExtractionError(ValueError):
    """No structured data could be found or parsed."""


@dataclass
class Candidate:
    """One piece of structured data found in a reply."""

    value: Any
    source: str  # "fence", "tag", "bare" or "xml"
    start: int
    end: int
    repairs: List[str] = field(default_factory=list)
    label: Optional[str] = None  # fence language or tag name
    score: float = 0.0

    @property
    def repaired(self) -> bool:
        return bool(self.repairs)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "source": self.source,
            "label": self.label,
            "start": self.start,
            "end": self.end,
            "repairs": list(self.repairs),
        }


_FENCE_OPEN = re.compile(r"(?m)^[ \t]{0,3}(?P<f>`{3,}|~{3,})[ \t]*(?P<lang>[^\s`]*)[^\n]*\n")
_JSON_LANGS = {"json", "jsonc", "json5", "jsonl", "javascript", "js"}
_TAG_JSON = re.compile(r"<(?P<tag>json|output|answer|result|response|tool_call|function_call|tool_response)\b[^>]*>", re.I)
_THINK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.S | re.I)
_XML_TAG = re.compile(r"<(?P<close>/)?(?P<name>[A-Za-z_][\w.\-:]*)(?P<attrs>[^<>]*?)(?P<self>/)?>", re.S)
_PARAM = re.compile(
    r"<(?:parameter|arg|argument)\b[^>]*?\bname\s*=\s*[\"'](?P<name>[^\"']+)[\"'][^>]*>(?P<val>.*?)</(?:parameter|arg|argument)\s*>",
    re.S | re.I,
)
_INVOKE = re.compile(r"<(?P<tag>invoke|tool_call|function_call)\b(?P<attrs>[^>]*)>(?P<body>.*?)</(?P=tag)\s*>", re.S | re.I)
_NAME_ATTR = re.compile(r"\bname\s*=\s*[\"']([^\"']+)[\"']")
_NUMBER = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?")


def _fence_blocks(text: str) -> List[Tuple[int, int, int, int, str, bool]]:
    """(outer_start, inner_start, inner_end, outer_end, lang, closed) for each fenced block."""
    blocks = []
    pos = 0
    while True:
        m = _FENCE_OPEN.search(text, pos)
        if not m:
            break
        fence = m.group("f")
        close = re.compile(r"(?m)^[ \t]{0,3}" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*\r?$")
        c = close.search(text, m.end())
        if c:
            blocks.append((m.start(), m.end(), c.start(), c.end(), m.group("lang").lower(), True))
            pos = c.end()
        else:
            # Unclosed fence: the model forgot the closing fence or the reply was cut off.
            blocks.append((m.start(), m.end(), len(text), len(text), m.group("lang").lower(), False))
            break
    return blocks


def _scan_json(s: str, offset: int, source: str, label: Optional[str], lenient: bool) -> List[Candidate]:
    out: List[Candidate] = []
    covered_until = -1
    for i, ch in enumerate(s):
        if ch not in "{[" or i < covered_until:
            continue
        p = parse_at(s, i, lenient=lenient)
        if p is None or not isinstance(p.value, (dict, list)):
            continue
        out.append(Candidate(p.value, source, offset + p.start, offset + p.end, list(p.repairs), label))
        covered_until = p.end
    return out


def _coerce_scalar(raw: str, lenient: bool) -> Any:
    t = raw.strip()
    if t == "":
        return ""
    if t[0] in "{[\"" or t in ("true", "false", "null") or _NUMBER.fullmatch(t):
        try:
            if lenient:
                v, _ = loads_lenient(t)
            else:
                v = json.loads(t)
            return v
        except ValueError:
            return t
    return t


def _find_close(body: str, name: str, j: int) -> Optional[Tuple[int, int]]:
    depth = 1
    while True:
        n = _XML_TAG.search(body, j)
        if not n:
            return None
        if n.group("name") == name and not n.group("self"):
            depth += -1 if n.group("close") else 1
            if depth == 0:
                return n.start(), n.end()
        j = n.end()


def _xml_to_value(inner: str, lenient: bool) -> Any:
    """Convert simple XML child elements to dict/list/str. Repeated sibling names become lists."""
    pos = 0
    children: List[Tuple[str, Any]] = []
    text_parts: List[str] = []
    while True:
        m = _XML_TAG.search(inner, pos)
        if not m:
            text_parts.append(inner[pos:])
            break
        text_parts.append(inner[pos:m.start()])
        if m.group("close"):
            return None
        name = m.group("name")
        if m.group("self"):
            children.append((name, ""))
            pos = m.end()
            continue
        found = _find_close(inner, name, m.end())
        if found is None:
            return None
        close_start, after = found
        children.append((name, _xml_to_value(inner[m.end():close_start], lenient)))
        pos = after
    if not children:
        return _coerce_scalar("".join(text_parts), lenient)
    result: Dict[str, Any] = {}
    if any(t.strip() for t in text_parts):
        result["#text"] = "".join(text_parts).strip()
    for name, val in children:
        if name in result and name != "#text":
            if not isinstance(result[name], list):
                result[name] = [result[name]]
            result[name].append(val)
        else:
            result[name] = val
    return result


def _xml_candidates(body: str, offset: int, lenient: bool, label: Optional[str] = None,
                    require_children: bool = False) -> List[Candidate]:
    out: List[Candidate] = []
    pos = 0
    while True:
        m = _XML_TAG.search(body, pos)
        if not m:
            break
        name = m.group("name")
        if m.group("close") or m.group("self") or name.lower() in ("think", "thinking", "reasoning"):
            pos = m.end()
            continue
        found = _find_close(body, name, m.end())
        if found is None:
            pos = m.end()
            continue
        close_start, after = found
        inner = body[m.end():close_start]
        has_children = _XML_TAG.search(inner) is not None
        if has_children:
            val = _xml_to_value(inner, lenient)
            if isinstance(val, dict):
                out.append(Candidate(val, "xml", offset + m.start(), offset + after, [], label or name))
                pos = after
                continue
        elif not require_children:
            out.append(Candidate({name: _coerce_scalar(inner, lenient)}, "xml", offset + m.start(), offset + after, [], label or name))
        pos = m.end() if require_children else after
    return out


def _tool_calls_from_params(text: str, lenient: bool) -> List[Candidate]:
    """<invoke name="x"><parameter name="p">v</parameter></invoke> style tool calls."""
    out = []
    for m in _INVOKE.finditer(text):
        params = list(_PARAM.finditer(m.group("body")))
        if not params:
            continue
        name_m = _NAME_ATTR.search(m.group("attrs"))
        args = {p.group("name"): _coerce_scalar(p.group("val"), lenient) for p in params}
        value: Dict[str, Any] = {"name": name_m.group(1), "arguments": args} if name_m else args
        out.append(Candidate(value, "xml", m.start(), m.end(), [], m.group("tag").lower()))
    return out


def _json_lines(text: str, lenient: bool) -> List[Candidate]:
    values: List[Any] = []
    repairs = ["json-lines"]
    offset = 0
    start = end = 0
    for line in text.split("\n"):
        if line.strip():
            pos = len(line) - len(line.lstrip())
            parsed = parse_at(line, pos, lenient=lenient)
            if (parsed is None or line[parsed.end:].strip()
                    or any(r in parsed.repairs for r in ("truncated", "unquoted-value"))):
                return []
            if not values:
                start = offset + parsed.start
            end = offset + parsed.end
            values.append(parsed.value)
            repairs.extend(r for r in parsed.repairs if r not in repairs)
        offset += len(line) + 1
    if len(values) < 2:
        return []
    return [Candidate(values, "bare", start, end, repairs)]


def extract_all(text: str, lenient: bool = True, xml: bool = True, json_lines: bool = False) -> List[Candidate]:
    """Return every structured candidate found in ``text``, best first.

    With ``json_lines=True``, require two or more complete JSON values on
    separate lines and return one list-valued candidate. Blank lines are ignored;
    an invalid record rejects the whole stream.

    Ranking prefers fenced code blocks (especially ones labelled json), then
    JSON inside XML/tool-call tags, then bare JSON in prose, then generic XML.
    Ties go to the candidate that needed fewer repairs, then to the later one
    in the reply (models often show an example first and the answer last).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if json_lines:
        return _json_lines(text, lenient)
    cands: List[Candidate] = []

    # Ignore reasoning blocks, keeping offsets stable.
    masked = _THINK.sub(lambda m: " " * len(m.group(0)), text)

    fences = _fence_blocks(masked)
    fenced_spans = [(a, d) for a, _, _, d, _, _ in fences]

    def in_fence(i: int) -> bool:
        return any(a <= i < d for a, d in fenced_spans)

    for a, b, c, d, lang, closed in fences:
        body = masked[b:c]
        found = _scan_json(body, b, "fence", lang or None, lenient)
        for f in found:
            f.score = 100.0 if lang in _JSON_LANGS else 80.0
            if not closed:
                f.repairs = f.repairs + ["unclosed-fence"]
        if not found and xml and lang in ("xml", ""):
            found = _xml_candidates(body, b, lenient)
            for f in found:
                f.score = 40.0
        cands.extend(found)

    for m in _TAG_JSON.finditer(masked):
        if in_fence(m.start()):
            continue
        tag = m.group("tag")
        close = re.search(r"</" + re.escape(tag) + r"\s*>", masked[m.end():], re.I)
        inner_end = m.end() + close.start() if close else len(masked)
        raw = masked[m.end():inner_end]
        body = raw
        stripped = raw.strip()
        if stripped.startswith("<![CDATA[") and stripped.endswith("]]>"):
            cstart = raw.find("<![CDATA[") + 9
            body = " " * cstart + raw[cstart:raw.rfind("]]>")]
        found = _scan_json(body, m.end(), "tag", tag.lower(), lenient)
        is_xml = False
        if not found and xml and body.strip().startswith("<"):
            inner = body.strip()
            val = None
            if inner.startswith("<"):
                mm = _XML_TAG.match(inner)
                if mm and not mm.group("close"):
                    fc = _find_close(inner, mm.group("name"), mm.end())
                    if fc and not inner[fc[1]:].strip() and _XML_TAG.search(inner[mm.end():fc[0]]):
                        val = _xml_to_value(inner[mm.end():fc[0]], lenient)
                    elif fc and not inner[fc[1]:].strip():
                        val = {mm.group("name"): _coerce_scalar(inner[mm.end():fc[0]], lenient)}
            if isinstance(val, dict):
                st = m.end() + body.find(inner)
                found = [Candidate(val, "xml", st, st + len(inner), [], tag.lower())]
            else:
                found = []
            is_xml = True
        for f in found:
            f.score = 60.0 if is_xml else 90.0
            if not close:
                f.repairs = f.repairs + ["unclosed-tag"]
        cands.extend(found)

    if xml:
        for f in _tool_calls_from_params(masked, lenient):
            if not in_fence(f.start):
                f.score = 70.0
                cands.append(f)

    tool_spans = [(c.start, c.end) for c in cands if c.source == "xml"]

    covered = -1
    for i, ch in enumerate(masked):
        if ch not in "{[" or i < covered or in_fence(i):
            continue
        if ch == "[" and (masked.startswith("[CDATA[", i) or masked[:i].endswith("<![CDATA")):
            continue
        if any(cd.source == "tag" and cd.start <= i < cd.end for cd in cands):
            continue
        if any(a <= i < b for a, b in tool_spans):
            continue
        p = parse_at(masked, i, lenient=lenient)
        if p is None or not isinstance(p.value, (dict, list)):
            continue
        c = Candidate(p.value, "bare", p.start, p.end, list(p.repairs), None)
        c.score = 50.0
        cands.append(c)
        covered = p.end

    if xml:
        for f in _xml_candidates(masked, 0, lenient, require_children=True):
            if in_fence(f.start) or any(cd.start <= f.start < cd.end for cd in cands):
                continue
            f.score = 30.0
            cands.append(f)

    # drop candidates that sit inside another candidate with the same value (e.g. a tag and its wrapper)
    cands.sort(key=lambda c: (-c.score, len(c.repairs), -c.start))
    kept: List[Candidate] = []
    for c in cands:
        if any(k.value == c.value and k.start < c.end and c.start < k.end for k in kept):
            continue
        kept.append(c)
    cands = kept

    seen = set()
    uniq = []
    for c in cands:
        key = (c.start, c.end)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    uniq.sort(key=lambda c: (-c.score, len(c.repairs), -c.start))
    return uniq


def extract(text: str, schema: Optional[Dict[str, Any]] = None, lenient: bool = True, xml: bool = True,
            json_lines: bool = False) -> Candidate:
    """Return the best structured candidate in ``text``.

    If ``schema`` is given, only candidates that validate against it are
    considered. Raises :class:`ExtractionError` if nothing suitable is found.
    """
    everything = extract_all(text, lenient=lenient, xml=xml, json_lines=json_lines)
    cands = everything
    if schema is not None:
        from .schema import validate
        cands = [c for c in everything if not validate(c.value, schema)]
    if not cands:
        if schema is not None and everything:
            raise ExtractionError("structured data was found, but none of it matches the schema")
        raise ExtractionError("no JSON or XML data found in the text")
    return cands[0]


def extract_json(text: str, schema: Optional[Dict[str, Any]] = None, default: Any = _MISSING) -> Any:
    """Return the best candidate's value, or an explicit default if extraction fails.

    Candidate ranking and schema validation match :func:`extract`. Without a
    default, :class:`ExtractionError` propagates to the caller.
    """
    try:
        return extract(text, schema=schema).value
    except ExtractionError:
        if default is _MISSING:
            raise
        return default


def extract_tags(text: str, tag: str) -> List[str]:
    """Return the inner text of every ``<tag>...</tag>`` element, in order."""
    pat = re.compile(r"<" + re.escape(tag) + r"\b[^>]*>(.*?)(?:</" + re.escape(tag) + r"\s*>|\Z)", re.S | re.I)
    return [m.group(1).strip() for m in pat.finditer(text)]


def extract_tag(text: str, tag: str, last: bool = True) -> Optional[str]:
    """Return the inner text of a ``<tag>`` element (the last one by default), or None."""
    found = extract_tags(text, tag)
    if not found:
        return None
    return found[-1] if last else found[0]
