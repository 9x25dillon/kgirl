"""FLoTENSUATION: the retro-RGB terminal front end for kgirl's dual-mind system.

ASCII-art wallpaper backgrounds, rainbow-shifting borders, beginner hover help, full mouse
text powers, and the enshittification capture tool. `textual` is optional and imported only
inside this package; without it the launcher prints how to install it and exits 2.
"""

from __future__ import annotations

import importlib.util

INSTALL_HINT = ("kgirl-flotensuation needs the optional `textual` package (a terminal UI library).\n"
                "  install it into the environment that runs kgirl:  python3 -m pip install textual pillow\n")


def available() -> bool:
    return importlib.util.find_spec("textual") is not None


__all__ = ["INSTALL_HINT", "available"]
