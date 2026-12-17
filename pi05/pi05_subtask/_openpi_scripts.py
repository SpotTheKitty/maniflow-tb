"""Helper to import openpi's ``scripts/`` modules so we can reuse their training
and norm-stat logic instead of duplicating it.

openpi ships ``scripts/`` as a package (it has an ``__init__.py``). We add the
openpi repo root to ``sys.path`` and import the modules under their *real*
package names (``scripts.train_pytorch`` / ``scripts.compute_norm_stats``).

Using the real names matters for multiprocessing: the dataloader spawns workers
that must unpickle transform objects defined in these modules (e.g.
``compute_norm_stats.RemoveStrings``). A synthetic, importlib-from-path module
name would not be importable in the workers and they would crash on unpickle.
``multiprocessing`` (spawn) propagates ``sys.path`` to children, so the workers
can import ``scripts.*`` too.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import pathlib
import sys
import types

import openpi


def openpi_repo_root() -> pathlib.Path:
    """The openpi source checkout: ``$OPENPI_ROOT``, else the repo an editable install points at."""
    env = os.environ.get("OPENPI_ROOT")
    # openpi/__init__.py lives at <repo>/src/openpi/__init__.py in an editable install.
    root = pathlib.Path(env) if env else pathlib.Path(openpi.__file__).resolve().parents[2]
    if not (root / "scripts" / "train_pytorch.py").is_file():
        raise FileNotFoundError(
            f"openpi's scripts/train_pytorch.py not found under {root}. Install openpi from a source "
            "checkout (pip install -e <openpi>) or set OPENPI_ROOT to that checkout."
        )
    return root


def _ensure_repo_on_path() -> None:
    root = str(openpi_repo_root())
    if root not in sys.path:
        sys.path.insert(0, root)


def load_train_pytorch() -> types.ModuleType:
    _ensure_repo_on_path()
    return importlib.import_module("scripts.train_pytorch")


def load_compute_norm_stats() -> types.ModuleType:
    _ensure_repo_on_path()
    return importlib.import_module("scripts.compute_norm_stats")


def load_convert_jax_to_pytorch() -> types.ModuleType:
    """Load openpi's ``examples/convert_jax_model_to_pytorch.py``.

    ``examples/`` is not a package, so we load it by path. This is only used for
    a single-process conversion (no multiprocessing), so a synthetic module name
    is fine here.
    """
    path = openpi_repo_root() / "examples" / "convert_jax_model_to_pytorch.py"
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}")
    spec = importlib.util.spec_from_file_location("openpi_convert_jax_to_pytorch", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module
