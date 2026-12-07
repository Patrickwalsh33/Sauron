"""Turns frozen dataclasses into JSON-ready dicts and back, guided by their type hints."""

import base64
import dataclasses
import types
import typing
from enum import Enum
from typing import Any, Self

import numpy as np


class JsonRecord:
    """Base for dataclasses that are saved: adds as_dict() and from_dict()."""

    def as_dict(self) -> dict[str, Any]:
        """Return a dict of plain JSON types (str, int, float, bool, None, list, dict)."""
        return {
            field.name: to_plain_value(getattr(self, field.name))
            for field in dataclasses.fields(self)
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Self:
        """Rebuild the record from as_dict() output; unknown or missing fields raise TypeError."""
        field_types = typing.get_type_hints(cls)
        known_names = {field.name for field in dataclasses.fields(cls)}
        unknown_names = set(saved) - known_names
        if unknown_names:
            raise TypeError(f"{cls.__name__} has no fields {sorted(unknown_names)}")
        return cls(
            **{name: from_plain_value(value, field_types[name]) for name, value in saved.items()}
        )


def to_plain_value(value: Any) -> Any:
    """Return value converted to plain JSON types."""
    if isinstance(value, JsonRecord):
        return value.as_dict()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, tuple | list):
        return [to_plain_value(item) for item in value]
    if isinstance(value, dict):
        return {to_plain_value(key): to_plain_value(item) for key, item in value.items()}
    return value


def from_plain_value(value: Any, type_hint: Any) -> Any:
    """Return value converted from plain JSON types into type_hint."""
    if value is None:
        return None
    origin = typing.get_origin(type_hint)
    arguments = typing.get_args(type_hint)
    if origin in (typing.Union, types.UnionType):
        (inner_type,) = [argument for argument in arguments if argument is not type(None)]
        return from_plain_value(value, inner_type)
    if origin is tuple:
        return tuple(
            from_plain_value(item, item_type)
            for item, item_type in zip(value, arguments, strict=True)
        )
    if origin is list:
        return [from_plain_value(item, arguments[0]) for item in value]
    if origin is dict:
        key_type, item_type = arguments
        return {
            from_plain_value(key, key_type): from_plain_value(item, item_type)
            for key, item in value.items()
        }
    return from_plain_scalar(value, type_hint)


def from_plain_scalar(value: Any, type_hint: Any) -> Any:
    """Return a single non-container value converted into type_hint."""
    if type_hint is np.ndarray:
        return np.asarray(value, dtype=float)
    if type_hint is bytes:
        return base64.b64decode(value)
    if type_hint is float:
        return float(value)
    if isinstance(type_hint, type) and issubclass(type_hint, JsonRecord):
        return type_hint.from_dict(value)
    if isinstance(type_hint, type) and issubclass(type_hint, Enum):
        return type_hint(value)
    return value
