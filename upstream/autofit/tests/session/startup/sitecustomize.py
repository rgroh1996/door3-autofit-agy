"""The test doubles in every Python process a test starts.

`session_helpers.fake_env` puts this directory and `tests/` on PYTHONPATH, so
Python imports this module at startup in the host processes of the tests. It
installs the local TabPFN of `fake_tabpfn` right after `autofit.core.models`
is imported, rather than importing it eagerly: processes that never touch Autofit
(the fake Claude Code) start fast.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
from types import ModuleType

# Module -> (test module, function that installs its double).
_INSTALL = {
    "autofit.core.models": ("fake_tabpfn", "install_fake_tabpfn"),
    "autofit.core.usage": ("fake_tabpfn", "install_fake_usage"),
}


class _InstallFakes(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self.pending = dict(_INSTALL)

    def find_spec(self, name: str, path: object, target: object = None) -> object:
        if name not in self.pending:
            return None
        # One shot per module; also stops the recursion below.
        module, function = self.pending.pop(name)
        if not self.pending:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_install(loaded: ModuleType) -> None:
            exec_module(loaded)
            getattr(importlib.import_module(module), function)()

        spec.loader.exec_module = exec_and_install  # type: ignore[method-assign]
        return spec


sys.meta_path.insert(0, _InstallFakes())
