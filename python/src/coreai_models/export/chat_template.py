# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""Chat templates the Swift runtime can parse, rendering as the checkpoint's do."""

import logging
import re

import jinja2

logger = logging.getLogger(__name__)

# Words swift-jinja lexes as keywords wherever they appear, which Python Jinja reads as plain
# names outside a tag's first word. A template that binds one as a variable (Qwen4's
# `{%- for call in message.get('tool_calls') %}`) fails to load in Swift with "Expected
# identifier but found call".
SWIFT_JINJA_RESERVED_NAMES = frozenset(
    {
        "call",
        "endcall",
        "filter",
        "endfilter",
        "macro",
        "endmacro",
        "set",
        "endset",
        "generation",
        "endgeneration",
        "break",
        "continue",
    }
)

_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _rename_in_tag(body: str, names: dict[str, str], is_block: bool, attrs: frozenset[str]) -> str:
    """``body`` (a ``{% %}`` or ``{{ }}`` tag's inside) with the identifiers in ``names``
    renamed. String literals, attribute names (after ``.``, unless in ``attrs``: the reserved
    keyword arguments, whose attribute reads must follow their rename), filter and test names
    (after ``|`` and ``is``) and a block tag's first word stay as they are."""
    out: list[str] = []
    i, prev, first = 0, "", is_block
    while i < len(body):
        c = body[i]
        if c in "'\"":
            j = i + 1
            while j < len(body) and body[j] != c:
                j += 2 if body[j] == "\\" else 1
            out.append(body[i : j + 1])
            i, prev, first = j + 1, "string", False
            continue
        match = _IDENT.match(body, i)
        if match and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_")):
            word = match.group()
            keep = (
                first
                or (prev in (".", "|", "is") and not (prev == "." and word in attrs))
                or word not in names
            )
            out.append(word if keep else names[word])
            i, prev, first = match.end(), word, False
            continue
        out.append(c)
        if not c.isspace() and c != "-":
            prev, first = c, False
        i += 1
    return "".join(out)


def _rename(template: str, names: dict[str, str], attrs: frozenset[str]) -> str:
    out: list[str] = []
    i = 0
    while i < len(template):
        start = template.find("{", i)
        if start < 0 or start + 1 >= len(template):
            out.append(template[i:])
            break
        kind = template[start + 1]
        if kind not in "%{#":
            out.append(template[i : start + 1])
            i = start + 1
            continue
        out.append(template[i:start])
        close = {"%": "%}", "{": "}}", "#": "#}"}[kind]
        # Find the tag's end, skipping string literals (a `%}` inside one does not close it).
        j, quote = start + 2, None
        while j < len(template):
            c = template[j]
            if quote:
                if c == "\\":
                    j += 1
                elif c == quote:
                    quote = None
            elif kind != "#" and c in "'\"":
                quote = c
            elif template.startswith(close, j):
                break
            j += 1
        body = template[start + 2 : j]
        if kind != "#":
            body = _rename_in_tag(body, names, is_block=kind == "%", attrs=attrs)
        out.append(template[start : start + 2] + body + template[j : j + 2])
        i = j + 2
    return "".join(out)


def _keyword_argument_names(tokens: list[tuple[int, str, str]]) -> set[str]:
    """Names given as keyword arguments, as in ``namespace(filter='x')``."""
    names: set[str] = set()
    depth = 0
    prev_kind, prev_value = "", ""
    for _, kind, value in tokens:
        if kind == "operator" and value == "(":
            depth += 1
        elif kind == "operator" and value == ")":
            depth -= 1
        elif kind == "operator" and value == "=" and depth > 0 and prev_kind == "name":
            names.add(prev_value)
        if kind != "whitespace":
            prev_kind, prev_value = kind, value
    return names


def swift_jinja_safe_chat_template(template: str) -> str:
    """``template`` with every variable named by a swift-jinja keyword renamed (``call`` →
    ``call_``), so the Swift runtime can parse it. A reserved keyword argument is renamed
    together with its attribute reads (``namespace(filter=…)`` and ``ns.filter`` both become
    ``filter_``). Python Jinja renders the result exactly as the original: the check below
    compares the two token streams, which may differ only in the renamed names. A template
    that fails the check comes back unchanged, with a warning.
    """
    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    try:
        before = list(env.lex(template))
    except jinja2.TemplateSyntaxError:
        return template
    used = {value for _, kind, value in before if kind == "name"}
    names: dict[str, str] = {}
    prev: tuple[str, str] = ("", "")
    for _, kind, value in before:
        # A variable: not a tag's first word, an attribute, or a filter or test name.
        is_variable = prev[0] != "block_begin" and prev[1] not in (".", "|", "is")
        if kind == "name" and value in SWIFT_JINJA_RESERVED_NAMES and is_variable:
            new = value + "_"
            while new in used:
                new += "_"
            names.setdefault(value, new)
        if kind != "whitespace":
            prev = (kind, value)
    if not names:
        return template
    attrs = frozenset(_keyword_argument_names(before) & set(names))
    renamed = _rename(template, names, attrs)
    after = list(env.lex(renamed))
    expected: list[tuple[int, str, str]] = []
    prev = ("", "")
    for line, kind, value in before:
        is_variable = prev[0] != "block_begin" and prev[1] not in (".", "|", "is")
        attribute = prev[1] == "." and value in attrs
        new = (
            names[value]
            if kind == "name" and ((value in names and is_variable) or attribute)
            else value
        )
        expected.append((line, kind, new))
        if kind != "whitespace":
            prev = (kind, value)
    if after != expected:
        logger.warning(
            "The chat template binds %s, which the Swift runtime cannot parse, and renaming "
            "them failed a consistency check; it is saved unchanged.",
            sorted(names),
        )
        return template
    logger.info("Chat template: renamed %s for the Swift runtime.", names)
    return renamed


def make_chat_template_swift_safe(tokenizer) -> None:
    """Rewrite ``tokenizer.chat_template`` (a string, or named templates) in place with
    :func:`swift_jinja_safe_chat_template`, before ``save_pretrained``."""
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str):
        tokenizer.chat_template = swift_jinja_safe_chat_template(template)
    elif isinstance(template, dict):
        tokenizer.chat_template = {
            name: swift_jinja_safe_chat_template(t) if isinstance(t, str) else t
            for name, t in template.items()
        }
