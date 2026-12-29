"""Strict JSON serialization for the small, dependency-free reasoning contracts."""

import dataclasses
import hashlib
import json
import math
from pathlib import Path
import types
from typing import Literal, Self, Union, get_args, get_origin, get_type_hints


def _value(value, annotation, path):
    """Validate values and copy JSON arrays into immutable contract tuples."""
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (Union, types.UnionType):
        for alternative in args:
            try:
                return _value(value, alternative, path)
            except ValueError:
                pass
        raise ValueError(f"{path}: value does not match {annotation}")
    if origin is Literal:
        if any(type(value) is type(candidate) and value == candidate for candidate in args):
            return value
        raise ValueError(f"{path}: expected one of {args}")
    if origin is tuple:
        if not isinstance(value, list | tuple) or len(args) != 2 or args[1] is not Ellipsis:
            raise ValueError(f"{path}: expected an array")
        return tuple(_value(item, args[0], f"{path}[{index}]") for index, item in enumerate(value))
    if annotation is type(None):
        if value is not None:
            raise ValueError(f"{path}: expected null")
        return None
    if isinstance(annotation, type) and issubclass(annotation, Contract):
        if isinstance(value, annotation):
            return value
        return annotation.from_dict(value)
    if annotation is float:
        if type(value) not in (int, float):
            raise ValueError(f"{path}: expected a finite number")
        try:
            result = float(value)
        except OverflowError as error:
            raise ValueError(f"{path}: expected a finite number") from error
        if not math.isfinite(result):
            raise ValueError(f"{path}: expected a finite number")
        return result
    if annotation in (str, int, bool) and type(value) is annotation:
        return value
    raise ValueError(f"{path}: expected {annotation}")


def _json_value(value):
    if isinstance(value, Contract):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON field: {key}")
        result[key] = value
    return result


def _constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


class Contract:
    """Frozen dataclass mixin with strict loading and content fingerprints.

    Subclasses use JSON primitives, other contracts, Literal, unions and variable
    length tuples. Unknown fields, duplicate JSON keys and coercions such as
    ``True`` to an integer are rejected. Paths are serialized as supplied; this
    layer neither opens images nor verifies their declared content hashes.
    """

    def __post_init__(self):
        annotations = get_type_hints(type(self))
        for field in dataclasses.fields(self):
            value = _value(getattr(self, field.name), annotations[field.name], field.name)
            object.__setattr__(self, field.name, value)
        self._validate()

    def _validate(self) -> None:
        pass

    def to_dict(self) -> dict:
        return {field.name: _json_value(getattr(self, field.name)) for field in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, value: dict) -> Self:
        if not isinstance(value, dict):
            raise ValueError(f"{cls.__name__}: expected a JSON object")
        if any(type(key) is not str for key in value):
            raise ValueError(f"{cls.__name__}: JSON field names must be strings")
        fields = {field.name: field for field in dataclasses.fields(cls)}
        if unknown := value.keys() - fields.keys():
            raise ValueError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
        missing = {
            name
            for name, field in fields.items()
            if name not in value
            and (
                name == "schema_version"
                or (field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING)
            )
        }
        if missing:
            raise ValueError(f"{cls.__name__}: missing fields {sorted(missing)}")
        return cls(**value)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)

    @classmethod
    def from_json(cls, value: str) -> Self:
        return cls.from_dict(json.loads(value, object_pairs_hook=_object, parse_constant=_constant))

    def fingerprint(self) -> str:
        """SHA-256 of canonical JSON, independent of display formatting/key order."""
        value = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> None:
        """Write a single snapshot; concurrent/resumable writers belong to runners."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


@dataclasses.dataclass(frozen=True, kw_only=True)
class VersionedContract(Contract):
    schema_version: Literal[1] = 1
