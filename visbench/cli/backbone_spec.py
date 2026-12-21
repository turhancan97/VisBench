"""``--backbone module:attr`` — a custom backbone from the command line (#188).

``--backbone`` names a registered backbone, and a string cannot carry an
``nn.Module``. A value containing ``:`` is read instead as ``module:attr`` or
``path/to/file.py:attr``, where ``attr`` is either a :class:`BaseBackbone`
instance or a factory returning one — usually a
:class:`~visbench.backbones.custom.CustomBackbone` wrapping your model. A
factory receives ``device=`` if its signature accepts it.

Two rules, both about keeping a number comparable:

- **It must be a backbone, not a bare module.** A ``CustomBackbone`` carries
  the preprocessing, and VisBench cannot guess a model's normalisation.
- **It must carry a distinct name.** ``latest_per_backbone`` keys on the name,
  so a custom model reporting ``dinov2_vits14`` would silently replace that
  column on a board, and one left at ``CustomBackbone``'s default ``"custom"``
  would collide with every other unnamed model.

**When it is constructed.** A registered name is built inside ``run()``,
*after* ``set_seed``; a custom backbone is built here, *before* it, exactly as
``examples/custom_backbone.py`` does in Python. That is the documented escape
hatch and it is the more reproducible of the two — construction cannot move
the RNG state the head is fitted from — so a custom model scores the same from
the CLI as from Python. It is not comparable to the last decimal with a
*registered* backbone's run, which is the same statement the example makes.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Any

import visbench
from visbench.backbones.base import BaseBackbone

__all__ = [
    "DEFAULT_CUSTOM_NAME",
    "construct_backbone",
    "is_custom_spec",
    "load_custom_backbone",
    "resolve_backbone",
]

#: ``CustomBackbone``'s default ``name``, refused because every unnamed model shares it.
DEFAULT_CUSTOM_NAME = "custom"


def is_custom_spec(value: str | None) -> bool:
    """Whether ``--backbone`` names an importable object rather than a registry entry."""
    return value is not None and ":" in value


def _import_target(spec: str) -> Any:
    target, _, attr = spec.rpartition(":")
    if not target or not attr:
        raise ValueError(f"--backbone {spec!r} is not 'module:attr' or 'path/to/file.py:attr'")
    if target.endswith(".py"):
        path = Path(target).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"--backbone {spec!r}: no file at {path}")
        module_name = f"_visbench_custom_{path.stem}"
        loader_spec = importlib.util.spec_from_file_location(module_name, path)
        if loader_spec is None or loader_spec.loader is None:
            raise ValueError(f"--backbone {spec!r}: cannot import {path}")
        module = importlib.util.module_from_spec(loader_spec)
        sys.modules[module_name] = module
        loader_spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(target)
        except ModuleNotFoundError as error:
            raise ValueError(
                f"--backbone {spec!r}: cannot import module {target!r} ({error}). "
                "Use a dotted module on your PYTHONPATH, or a path ending in .py"
            ) from error
    try:
        return getattr(module, attr)
    except AttributeError:
        raise ValueError(f"--backbone {spec!r}: {target!r} has no attribute {attr!r}") from None


def _accepts_device(factory: Any) -> bool:
    try:
        parameters = inspect.signature(factory).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "device" or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


def load_custom_backbone(spec: str, device: str | None = None) -> BaseBackbone:
    """Import ``spec`` and return the backbone it names, checked as the module says."""
    obj = _import_target(spec)
    if not isinstance(obj, BaseBackbone):
        if not callable(obj):
            raise TypeError(
                f"--backbone {spec!r} names a {type(obj).__name__}, not a backbone or a "
                "factory returning one"
            )
        obj = obj(device=device) if _accepts_device(obj) else obj()

    if not isinstance(obj, BaseBackbone):
        import torch.nn as nn

        hint = (
            " Wrap it: CustomBackbone(module, preprocess=..., name=...) — VisBench "
            "cannot guess a model's preprocessing."
            if isinstance(obj, nn.Module)
            else ""
        )
        raise TypeError(
            f"--backbone {spec!r} produced a {type(obj).__name__}, not a "
            f"visbench BaseBackbone.{hint}"
        )

    name = obj.name
    if name == DEFAULT_CUSTOM_NAME:
        raise ValueError(
            f"--backbone {spec!r} is named {name!r}, CustomBackbone's default. Pass a "
            "distinct name=, or its records collide with every other unnamed model's "
            "on a leaderboard."
        )
    if name in visbench.list_backbones():
        raise ValueError(
            f"--backbone {spec!r} is named {name!r}, which is a registered backbone. "
            "Pass a distinct name=, or its records would replace that column on a board."
        )
    return obj


def resolve_backbone(value: str, device: str | None = None) -> str | BaseBackbone:
    """What to hand ``run()``: the name itself, or the constructed custom backbone.

    A registry name is passed through unconstructed, so ``run()`` builds it after
    seeding, as it always has.
    """
    return load_custom_backbone(value, device) if is_custom_spec(value) else value


def construct_backbone(value: str, device: str | None = None) -> BaseBackbone:
    """A constructed backbone either way, for commands that need the object now."""
    resolved = resolve_backbone(value, device)
    return (
        resolved
        if isinstance(resolved, BaseBackbone)
        else visbench.get_backbone(resolved, device=device)
    )
