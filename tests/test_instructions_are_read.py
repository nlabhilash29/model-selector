"""A step's instructions are read wherever the call puts them, so the test cases follow them."""

from __future__ import annotations

import ast

import pytest

from model_selector.scanners.scan import _extract_prompt, scan_repos


def _call(source):
    return ast.parse(source).body[0].value


@pytest.mark.parametrize(
    "source,said",
    [
        ('c.messages.create(model="m", system="Pick one: A, B.", messages=[{"role": "user", "content": text}])', "Pick one: A, B."),
        ('c.messages.create(model="m", system=[{"type": "text", "text": "Pick one."}], messages=[])', "Pick one."),
        ('c.messages.create(model="m", system="Be brief.", messages=[{"role": "user", "content": "Say hi."}])', "Be brief.\nSay hi."),
        ('c.responses.create(model="m", instructions="Sort it.", input=text)', "Sort it."),
        ('c.chat.completions.create(model="m", messages=[{"role": "system", "content": "Reply."}])', "Reply."),
        ('c.messages.create(model="m", system=rules, messages=[{"role": "user", "content": text}])', None),
    ],
)
def test_the_instructions_are_part_of_the_prompt(source, said):
    assert _extract_prompt(_call(source)) == said


def test_a_claude_repository_gives_the_writer_its_instructions(tmp_path):
    (tmp_path / "a.py").write_text(
        'from anthropic import Anthropic\nclient = Anthropic()\n\n\ndef sort(m):\n    return client.messages.create(\n'
        '        model="claude-sonnet-4-6",\n        max_tokens=10,\n        system="Pick one: Delivery, Refund.",\n'
        '        messages=[{"role": "user", "content": m}],\n    )\n',
        encoding="utf-8",
    )
    assert [site.prompt for site in scan_repos([tmp_path])] == ["Pick one: Delivery, Refund."]
