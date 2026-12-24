"""Save pipelines so they load outside the script that built them.

cloudpickle saves the code of a function from `train.py` (run as `__main__`)
or from a module registered by value into the pickle. A helper wrapped in
`functools.lru_cache` or `functools.cache` is an exception: its wrapper is a C
object that pickles as a name, `__main__._normalize`, and that name only exists
while the script runs. The final model build, which loads the pipeline in the
session's own process, then fails. The pickler here saves such helpers by
value, and `loads_elsewhere` checks that a pickle loads without the script.
"""

from __future__ import annotations

import functools
import io
import sys
import types
from typing import IO

import cloudpickle


def _cached(func: types.FunctionType, maxsize: int | None, typed: bool) -> object:
    """A cached helper rebuilt on load: the same function in a new, empty cache.

    Saved pickles refer to this function by its name: do not rename or move it.
    """
    return functools.lru_cache(maxsize=maxsize, typed=typed)(func)


def _by_value(obj: object) -> bool:
    """Whether `obj` must be saved by value: its name would not find it on load.

    True for `__main__` and the modules saved by value, and for a name that does
    not lead back to `obj` here, as in the session's process for a helper module
    that only the experiment's train.py imported.
    """
    module = getattr(obj, "__module__", None)
    if module == "__main__" or module in cloudpickle.list_registry_pickle_by_value():
        return True
    target = sys.modules.get(module) if isinstance(module, str) else None
    for part in obj.__qualname__.split("."):
        target = getattr(target, part, None)
    return target is not obj


class _Pickler(cloudpickle.Pickler):
    def reducer_override(self, obj: object) -> object:
        if isinstance(obj, functools._lru_cache_wrapper) and _by_value(obj):
            params = obj.cache_parameters()
            return _cached, (obj.__wrapped__, params["maxsize"], params["typed"])
        return super().reducer_override(obj)


def dump(obj: object, file: IO[bytes]) -> None:
    """`cloudpickle.dump`, with cached helpers saved by value (module docstring)."""
    _Pickler(file, protocol=cloudpickle.DEFAULT_PROTOCOL).dump(obj)


def dumps(obj: object) -> bytes:
    """`cloudpickle.dumps`, with cached helpers saved by value (module docstring)."""
    buffer = io.BytesIO()
    dump(obj, buffer)
    return buffer.getvalue()


def loads_elsewhere(data: bytes) -> object:
    """Load `data` as a process without the saving script would, or raise.

    `__main__` and the modules saved by value are hidden while it loads, so a
    name that only resolves inside the script fails here, not in the session.
    """
    hidden = {"__main__", *cloudpickle.list_registry_pickle_by_value()}
    saved = {name: sys.modules[name] for name in hidden if name in sys.modules}
    sys.modules["__main__"] = types.ModuleType("__main__")
    for name in saved.keys() - {"__main__"}:
        del sys.modules[name]
    try:
        return cloudpickle.loads(data)  # noqa: S301 — the bytes this process just wrote
    finally:
        sys.modules.update(saved)
