"""Format validation of a quote request against the unofficial draft schema.

Validates against ``schema_build.build()``, which a test keeps identical to the committed
schemas/motor_quote_request.schema.json, so this also works from an installed package.
"""

from __future__ import annotations

import functools
from typing import Any

from jsonschema import Draft202012Validator

from .schema_build import build


@functools.cache
def _validator() -> Draft202012Validator:
    return Draft202012Validator(build())


def validate_request(doc: dict[str, Any], limit: int = 25) -> list[dict[str, str]]:
    """Return format errors as {"path", "message"}, deepest first, at most ``limit``."""
    found = []
    for e in _validator().iter_errors(doc):
        path = "/" + "/".join(str(p) for p in e.path)
        message = e.message if len(e.message) <= 160 else e.message[:157] + "..."
        found.append((-len(e.path), path, message))
    found.sort()
    return [{"path": p, "message": m} for _, p, m in found[:limit]]
