"""Bonus S3: strict JSON output verifier for the `net_quantity` field.

Rejects duplicate keys (at any nesting depth), boolean values (`true`/`false`),
floats, strings, `-0`, non-standard JSON constants (`NaN`/`Infinity`), trailing
text, and truncated completions.
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Khóa trùng lặp trong JSON: {key!r}")
        obj[key] = value
    return obj


def _strict_int(raw: str) -> int:
    if raw == "-0":
        raise ValueError("Không chấp nhận -0.")
    return int(raw)


def _reject_constant(token: str) -> object:
    raise ValueError(f"Hằng JSON không hợp lệ: {token!r}")


def parse_net_quantity(text: str, *, allow_extra_keys: bool = False) -> int | None:
    """Parse a JSON object containing strict integer field `net_quantity`.

    Returns the integer value when `text` is a single valid JSON object with
    no duplicate keys and a strict integer `net_quantity` (not bool, float,
    string, or `-0`); returns None otherwise.
    """
    if not isinstance(text, str) or type(allow_extra_keys) is not bool:
        return None
    raw = text.strip()
    if not raw or not raw.startswith("{"):
        return None
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_no_duplicate_keys,
            parse_int=_strict_int,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None

    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None
    if not allow_extra_keys and set(parsed.keys()) != {"net_quantity"}:
        return None

    value = parsed["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Return 1.0 iff `text` satisfies the strict JSON `net_quantity` contract and matches `answer`."""
    if (not isinstance(text, str) or type(truncated) is not bool
            or not isinstance(answer, str) or _CANONICAL_INT_RE.fullmatch(answer) is None):
        return 0.0
    if truncated:
        return 0.0
    value = parse_net_quantity(text, allow_extra_keys=allow_extra_keys)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0


def json_format_reward(completions, *, allow_extra_keys: bool = False, **kwargs) -> list[float]:
    """TRL-compatible conversational format reward returning 0.1 for valid `net_quantity` JSON."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list completion hội thoại.")
    scores: list[float] = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1 or not isinstance(item[0], dict):
            raise ValueError("Mỗi completion phải là list gồm một message dict.")
        content = item[0].get("content")
        if not isinstance(content, str):
            raise ValueError("content phải là str.")
        scores.append(0.1 if parse_net_quantity(content, allow_extra_keys=allow_extra_keys) is not None else 0.0)
    return scores
