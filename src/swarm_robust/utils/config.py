"""Build argparse CLIs straight from dataclasses, so each config is defined exactly once.

Every dataclass field becomes ``--field-name``. Booleans get ``--flag/--no-flag``.
Use ``field(metadata={"help": ..., "choices": [...]})`` for help text and choices.
"""

from __future__ import annotations

import argparse
import dataclasses
import typing
from typing import Any


def _resolve(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


def add_dataclass_args(parser: argparse.ArgumentParser, cls: type) -> None:
    """Add one CLI option per field of dataclass ``cls`` (defaults taken from the class)."""
    hints = _resolve(cls)
    group = parser.add_argument_group(cls.__name__)
    for f in dataclasses.fields(cls):
        if not f.init:
            continue
        name = "--" + f.name.replace("_", "-")
        tp = hints[f.name]
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()  # type: ignore[misc]
        kw: dict[str, Any] = {"dest": f.name, "default": default, "help": f.metadata.get("help", "")}
        if "choices" in f.metadata:
            kw["choices"] = f.metadata["choices"]
        origin = typing.get_origin(tp)
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if tp is bool:
            group.add_argument(name, action=argparse.BooleanOptionalAction, **kw)
        elif origin is list:
            group.add_argument(name, nargs="+", type=args[0], **kw)
        elif origin in (typing.Union, getattr(__import__("types"), "UnionType", None)) and args:
            group.add_argument(name, type=args[0], **kw)  # Optional[X]: pass X, default may be None
        else:
            group.add_argument(name, type=tp, **kw)


def from_args[T](cls: type[T], ns: argparse.Namespace) -> T:
    """Instantiate dataclass ``cls`` from the matching attributes of an argparse namespace."""
    names = {f.name for f in dataclasses.fields(cls) if f.init}  # type: ignore[arg-type]
    return cls(**{k: v for k, v in vars(ns).items() if k in names})
