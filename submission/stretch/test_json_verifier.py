"""Unit tests for Bonus S3: strict JSON net_quantity verifier."""

import pytest

from submission.stretch.json_verifier import (
    json_format_reward,
    parse_net_quantity,
    verify_json_net_quantity,
)


@pytest.mark.parametrize(
    "text,answer,expected_int",
    [
        ('{"net_quantity": 135}', "135", 135),
        ('  {"net_quantity": -24}\n', "-24", -24),
        ('{"net_quantity": 0}', "0", 0),
        ('{\n  "net_quantity": 1000\n}', "1000", 1000),
    ],
)
def test_valid_json_net_quantity(text, answer, expected_int):
    assert parse_net_quantity(text) == expected_int
    assert verify_json_net_quantity(text, answer, truncated=False) == 1.0


def test_rejects_duplicate_keys():
    # Top-level duplicate key (standard json.loads would silently keep 12)
    dup_top = '{"net_quantity": 99, "net_quantity": 12}'
    assert parse_net_quantity(dup_top) is None
    assert verify_json_net_quantity(dup_top, "12") == 0.0

    # Duplicate key inside nested metadata even when allow_extra_keys=True
    dup_nested = '{"meta": {"a": 1, "a": 2}, "net_quantity": 12}'
    assert parse_net_quantity(dup_nested, allow_extra_keys=True) is None
    assert verify_json_net_quantity(dup_nested, "12", allow_extra_keys=True) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_rejects_boolean_values(text, answer):
    # In Python isinstance(True, int) is True and True == 1; verifier must reject bool.
    assert parse_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 13}', "12"),
        ('{"net_quantity": -12}', "12"),
        ('{"net_quantity": 0}', "1"),
    ],
)
def test_rejects_wrong_integer_value(text, answer):
    assert parse_net_quantity(text) is not None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "bad_text",
    [
        '{"net_quantity": 12.0}',
        '{"net_quantity": "12"}',
        '{"net_quantity": null}',
        '{"net_quantity": -0}',
        '{"net_quantity": NaN}',
        '{"net_quantity": Infinity}',
        '{"net_quantity": [12]}',
        '{}',
        '{"other": 12}',
        '{"net_quantity": 12, "note": "extra"}',
        '[12]',
        '12',
        '```json\n{"net_quantity": 12}\n```',
        '{"net_quantity": 12} trailing',
        '{"net_quantity": 012}',
        '{"net_quantity": +12}',
        '{"net_quantity": ' + "1" * 5000 + "}",
        "",
        None,
    ],
)
def test_rejects_malformed_or_non_contract_inputs(bad_text):
    assert parse_net_quantity(bad_text) is None
    assert verify_json_net_quantity(bad_text, "12") == 0.0


def test_truncated_and_invalid_arguments_score_zero():
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", truncated=0) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "012") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "+12") == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', 12) == 0.0


def test_allow_extra_keys_option_and_format_reward():
    text = '{"steps": "120 + 45 - 30 = 135", "net_quantity": 135}'
    assert verify_json_net_quantity(text, "135", allow_extra_keys=False) == 0.0
    assert verify_json_net_quantity(text, "135", allow_extra_keys=True) == 1.0

    completions = [
        [{"role": "assistant", "content": '{"net_quantity": -5}'}],
        [{"role": "assistant", "content": '{"net_quantity": true}'}],
        [{"role": "assistant", "content": '{"net_quantity": 1, "net_quantity": 2}'}],
    ]
    assert json_format_reward(completions) == [0.1, 0.0, 0.0]
