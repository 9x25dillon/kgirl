"""ASCII-art wallpaper engine: PIL image -> truecolor half-block cell grid, cached for instant cycling."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from PIL import Image
from rich.text import Text

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


@contextmanager
def _opened(src):
    if isinstance(src, Image.Image):
        yield src
    else:
        with Image.open(src) as im:
            yield im


def blend(c: tuple[int, int, int], dim: float) -> tuple[int, int, int]:
    return tuple(int(v * dim) for v in c)  # type: ignore[return-value]


def render_frame(path: str | Path, cols: int, rows: int, dim: float = 0.35) -> Text:
    """One wallpaper as `rows` lines of half-block cells: fg = top pixel, bg = bottom pixel,
    both blended toward black so panel text stays readable (RGB lighting aesthetic)."""
    with _opened(path) as im:
        im = im.convert("RGB").resize((max(cols, 1), max(rows, 1) * 2))
        px = im.load()
    out = Text()
    for y in range(rows):
        for x in range(cols):
            top = blend(px[x, y * 2], dim)
            bot = blend(px[x, y * 2 + 1], dim)
            out.append("▀", style=f"#{top[0]:02x}{top[1]:02x}{top[2]:02x} on #{bot[0]:02x}{bot[1]:02x}{bot[2]:02x}")
        if y < rows - 1:
            out.append("\n")
    return out


def render_ascii_lines(path: str | Path, cols: int, rows: int, dim: float = 0.5) -> Text:
    """Luminance-ramp ASCII variant (stylized glyphs, truecolor fg) for mind-motif headers."""
    ramp = " .:-=+*#%@"
    with _opened(path) as im:
        im = im.convert("RGB").resize((max(cols, 1), max(rows, 1)))
        px = im.load()
    out = Text()
    for y in range(rows):
        for x in range(cols):
            r, g, b = px[x, y]
            lum = (r * 299 + g * 587 + b * 114) // 1000
            ch = ramp[min(len(ramp) - 1, lum * len(ramp) // 256)]
            c = blend((r, g, b), dim)
            out.append(ch, style=f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}")
        if y < rows - 1:
            out.append("\n")
    return out


class BackgroundCache:
    """Pre-rendered frames keyed by (path, cols, rows); cycling is a dict lookup."""

    def __init__(self, wallpapers: Path | None = None, dim: float = 0.35):
        self.wallpapers = Path(wallpapers) if wallpapers else None
        self.dim = dim
        self.frames: dict[tuple[str, int, int], Text] = {}
        self.paths: list[Path] = []
        if self.wallpapers and self.wallpapers.is_dir():
            self.paths = sorted(p for p in self.wallpapers.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    def preload(self, cols: int, rows: int) -> None:
        for p in self.paths:
            self.frame(p, cols, rows)

    def frame(self, path: Path, cols: int, rows: int) -> Text:
        key = (str(path), cols, rows)
        if key not in self.frames:
            self.frames[key] = render_frame(path, cols, rows, self.dim)
        return self.frames[key]
