"""Small JSON / role / error helpers shared by the bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class ContractError(ValueError):
    """Schema error with the same machine-readable fields as the project error."""

    def __init__(self, code: str, message: str, *, path: str = "$", details: Any = None):
        super().__init__(message)
        self.code = code
        self.path = path
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {"code": self.code, "message": str(self), "path": self.path}
        if self.details is not None:
            value["details"] = self.details
        return value


def _reject_duplicate_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("duplicate_json_key", f"duplicate JSON key: {key}", path=f"$.{key}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_object_pairs)
    except json.JSONDecodeError as error:
        raise ContractError("invalid_json", str(error)) from error


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_ROLE6 = frozenset({
    "background block", "visual/hero block", "title/headline block",
    "content block", "support block", "decorative block",
})


def is_role6(value: object) -> bool:
    return isinstance(value, str) and value in _ROLE6
