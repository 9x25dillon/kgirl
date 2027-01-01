"""Hook-writing department: a model describes a hook as data, and a fixed template turns it into a script."""

from .core import HookError, check, install_snippet, render, save, validate, write_hook

__all__ = ["HookError", "check", "install_snippet", "render", "save", "validate", "write_hook"]
