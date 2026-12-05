"""Load scikit-learn models from .joblib files without allowing arbitrary code execution.

A pickle can import and call any Python object while loading. Models trained elsewhere (e.g. in
Google Colab) only need scikit-learn / NumPy / SciPy classes, so everything else is refused.
"""
from __future__ import annotations

import pickle
import warnings
from pathlib import Path

from joblib import numpy_pickle

_ALLOWED_PREFIXES = ("sklearn.", "numpy", "scipy.", "joblib.")
_ALLOWED_BUILTINS = {"dict", "list", "tuple", "set", "frozenset", "int", "float", "str", "bool", "bytes",
                     "bytearray", "slice", "complex", "object"}


class UnsafeModelError(pickle.UnpicklingError):
    pass


class _RestrictedUnpickler(numpy_pickle.NumpyUnpickler):
    def find_class(self, module: str, name: str):
        if module.startswith(_ALLOWED_PREFIXES) or (module == "builtins" and name in _ALLOWED_BUILTINS):
            return super().find_class(module, name)
        raise UnsafeModelError(f"Model file tries to load '{module}.{name}', which is not allowed.")


def safe_load(path: str | Path):
    """joblib.load restricted to scikit-learn/NumPy/SciPy objects. Version-mismatch warnings are
    silenced; callers validate compatibility (see tests/test_pattern_model.py)."""
    path = str(path)
    with open(path, "rb") as f, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _RestrictedUnpickler(path, f, ensure_native_byte_order=True).load()
