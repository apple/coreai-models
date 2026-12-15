# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

"""The exported chat template: Swift-parsable names, the same render."""

import jinja2

from coreai_models.export.chat_template import (
    make_chat_template_swift_safe,
    swift_jinja_safe_chat_template,
)

# Qwen4's pattern (`for call in ...`), plus the places `call` must stay: strings, attributes,
# a dict key and a comment, and a name `call_` already taken.
_TEMPLATE = (
    "{#- call is a comment -#}"
    "{%- set call_ = 'taken' -%}"
    "{%- for call in tool_calls or [] -%}"
    "{%- if call is mapping and call.get('id') is not none -%}"
    "{{- 'call ' ~ call.id ~ \" %} call\" ~ call_ ~ obj.call ~ obj['call'] -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


def _render(template: str) -> str:
    env = jinja2.Environment()
    return env.from_string(template).render(
        tool_calls=[{"id": "a1"}, {"id": "b2"}, "skip"],
        obj={"call": "K"},
    )


def test_renames_reserved_loop_variable_only():
    out = swift_jinja_safe_chat_template(_TEMPLATE)
    assert "for call__ in" in out and "call__.get('id')" in out and "call__.id" in out
    # Strings, the attribute, the dict key, the comment and the taken name are untouched.
    kept = ("'call '", '" %} call"', "obj.call", "obj['call']", "call is a comment", "call_ ~")
    for text in kept:
        assert text in out, text
    assert _render(out) == _render(_TEMPLATE) == "call a1 %} calltakenKKcall b2 %} calltakenKK"


def test_template_without_reserved_names_is_unchanged():
    template = "{%- for message in messages -%}{{ message.content }}{%- endfor -%}"
    assert swift_jinja_safe_chat_template(template) is template


def test_tokenizer_named_templates():
    class Tok:
        chat_template = {"default": "{% for call in x %}{{ call }}{% endfor %}", "tool_use": None}

    tok = Tok()
    make_chat_template_swift_safe(tok)
    assert tok.chat_template == {
        "default": "{% for call_ in x %}{{ call_ }}{% endfor %}",
        "tool_use": None,
    }


def test_keyword_argument_and_its_attribute_are_renamed_together():
    """``namespace(filter=...)`` and ``ns.filter`` both follow the rename: same render."""
    template = "{%- set ns = namespace(filter='x') -%}{{ ns.filter }}{{ ns.filter ~ 'y' }}"
    out = swift_jinja_safe_chat_template(template)
    assert "namespace(filter_='x')" in out and "ns.filter_" in out and "ns.filter " not in out
    assert _render(out) == _render(template) == "xxy"


def test_reserved_name_bound_in_raw_block_falls_back_unchanged(caplog):
    """``_rename`` does not skip ``{% raw %}`` text, so the rename fails the consistency check: the
    template is saved as it is, and the warning says so."""
    template = "{% raw %}{% for call in x %}{% endraw %}{% for call in y %}{{ call }}{% endfor %}"
    with caplog.at_level("WARNING", logger="coreai_models.export.chat_template"):
        out = swift_jinja_safe_chat_template(template)
    assert out is template
    assert "consistency check" in caplog.text


def test_template_syntax_error_comes_back_unchanged():
    template = "{% for call in x %}{{ 'unterminated }}"
    assert swift_jinja_safe_chat_template(template) is template


def test_write_tokenizer_saves_the_renamed_template(tmp_path):
    """The bundle writer applies the rewrite before saving the tokenizer."""
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from coreai_models.export import bundle

    source = tmp_path / "source"
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]")
    fast.chat_template = "{% for call in x %}{{ call }}{% endfor %}"
    fast.save_pretrained(source)

    bundle.write_tokenizer(tmp_path / "bundle" / "tokenizer", str(source))

    saved = "".join(p.read_text() for p in (tmp_path / "bundle" / "tokenizer").glob("*.json*"))
    saved += "".join(p.read_text() for p in (tmp_path / "bundle" / "tokenizer").glob("*.jinja"))
    assert "for call_ in x" in saved and "{{ call_ }}" in saved
