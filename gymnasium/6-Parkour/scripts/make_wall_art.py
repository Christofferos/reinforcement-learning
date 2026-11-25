"""Draw the wall run's wall art (2026-11-19, the user: "a cool parkour theme"): a brick texture that
tiles every metre and a graffiti piece on a plaster panel (and its right wall's), written to assets/ for ``scene.VISUAL_ASSETS``.
Decoration only: drawn when rendering, never in training.

    python scripts/make_wall_art.py
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ASSETS = Path(__file__).resolve().parents[1] / "assets"
FONT = "/System/Library/Fonts/Supplemental/Impact.ttf"  # macOS; the PNGs are committed
BRICK_PX = 512
"""Pixels per metre of the brick tile (one tile = 1 m x 1 m)."""
ART_SIZE = (1800, 900)
"""The graffiti piece in pixels: ``parkour.WALL_ART_SIZE`` (1.8 m x 0.9 m) at 1000 px/m."""


def brick(rng: np.random.Generator) -> Image.Image:
    """A metre of running-bond brick (0.25 m x 0.0625 m), seamless both ways, weathered."""
    size, rows, per_row, mortar = BRICK_PX, 16, 4, 5
    h, w = size // rows, size // per_row
    img = Image.new("RGB", (size, size), (120, 116, 108))
    draw = ImageDraw.Draw(img)
    for r in range(rows):
        shift = (w // 2) * (r % 2)
        for k in range(per_row + 1):
            x0 = k * w - shift
            base = np.array([150, 62, 42]) * rng.uniform(0.75, 1.15) + rng.normal(0, 8, 3)
            colour = tuple(int(c) for c in np.clip(base, 0, 255))
            for dx in (0, size, -size):  # wrap round the tile's edge
                draw.rectangle((x0 + dx + mortar // 2, r * h + mortar // 2,
                                x0 + dx + w - mortar // 2 - 1, (r + 1) * h - mortar // 2 - 1), fill=colour)
    pixels = np.asarray(img).astype(float)
    pixels *= rng.normal(1.0, 0.06, pixels.shape[:2])[..., None]  # grain
    grime = Image.fromarray((rng.random((size // 32, size // 32)) * 255).astype(np.uint8))
    grime = np.asarray(grime.resize((size, size), Image.BICUBIC)).astype(float) / 255.0
    pixels *= (0.82 + 0.18 * grime)[..., None]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _spray_dots(draw: ImageDraw.ImageDraw, rng, centre, radius, colour, n):
    for _ in range(n):
        r = abs(rng.normal(0, radius))
        a = rng.uniform(0, 2 * math.pi)
        x, y = centre[0] + r * math.cos(a), centre[1] + r * math.sin(a)
        s = rng.uniform(1.5, 5.0)
        draw.ellipse((x - s, y - s, x + s, y + s), fill=colour)


def _drips(draw: ImageDraw.ImageDraw, rng, mask: Image.Image, colour, n):
    """Paint running down from the bottom of ``mask``'s strokes."""
    m = np.asarray(mask) > 128
    cols = np.where(m.any(axis=0))[0]
    for x in rng.choice(cols, size=n, replace=False):
        y = int(np.where(m[:, x])[0].max())
        length, width = rng.uniform(25, 110), rng.uniform(5, 10)
        draw.rounded_rectangle((x - width / 2, y - 4, x + width / 2, y + length), radius=width / 2, fill=colour)
        draw.ellipse((x - width * 0.8, y + length - width, x + width * 0.8, y + length + width * 0.6), fill=colour)


def graffiti(rng: np.random.Generator, flip: bool = False) -> Image.Image:
    """"WALL RUN" in a slanted, outlined piece over a sprayed cloud, with chevrons and a runner
    pointing the way (+x, the image's right), on a dark plaster panel: opaque, as MuJoCo (3.3)
    draws a texture's transparent pixels in their colour, not see-through."""
    W, H = ART_SIZE
    plaster = np.full((H, W, 3), (46, 44, 52), float) * rng.normal(1.0, 0.07, (H, W))[..., None]
    edge = np.minimum.reduce([np.arange(W)[None, :].repeat(H, 0), np.arange(W)[::-1][None, :].repeat(H, 0),
                              np.arange(H)[:, None].repeat(W, 1), np.arange(H)[::-1][:, None].repeat(W, 1)])
    plaster *= (0.75 + 0.25 * np.clip(edge / 40.0, 0, 1))[..., None]  # darker toward the panel's edge
    art = Image.fromarray(np.dstack([np.clip(plaster, 0, 255).astype(np.uint8), np.full((H, W), 255, np.uint8)]), "RGBA")

    # The backdrop: a ragged cloud of dark spray behind the letters.
    cloud = Image.new("L", (W, H), 0)
    cd = ImageDraw.Draw(cloud)
    for _ in range(70):
        x, y = rng.uniform(170, W - 170), rng.uniform(170, H - 190)
        r = rng.uniform(70, 150)
        cd.ellipse((x - r, y - r * 0.8, x + r, y + r * 0.8), fill=255)
    cloud = cloud.filter(ImageFilter.GaussianBlur(14)).point(lambda v: 235 if v > 110 else int(v * 1.6))
    art.paste((70, 34, 110, 255), (0, 0), cloud)

    # The letters: drawn upright on their own layer, then slanted forward.
    font = ImageFont.truetype(FONT, 300)
    text = "WALL RUN"
    layer = Image.new("L", (W, H), 0)
    ld = ImageDraw.Draw(layer)
    box = ld.textbbox((0, 0), text, font=font)
    origin = ((W - (box[2] - box[0])) / 2 - box[0] + 30, (H - (box[3] - box[1])) / 2 - box[1] - 60)
    ld.text(origin, text, font=font, fill=255)
    shear = 0.22
    slant = lambda im: im.transform((W, H), Image.AFFINE, (1, shear, -shear * H / 2, 0, 1, 0), Image.BICUBIC)  # noqa: E731
    letters = slant(layer)
    outline = letters.filter(ImageFilter.MaxFilter(25))
    shadow = Image.new("L", (W, H), 0)
    for k in range(1, 22):  # a 3D block extruded down-right
        shadow.paste(255, (0, 0), outline.transform((W, H), Image.AFFINE, (1, 0, -k, 0, 1, -k)))
    art.paste((10, 10, 14, 255), (0, 0), shadow)
    art.paste((250, 250, 245, 255), (0, 0), outline)  # white outline
    inner = letters.filter(ImageFilter.MaxFilter(9))
    art.paste((15, 12, 20, 255), (0, 0), inner)  # black keyline

    # The fill: a hot gradient, magenta at the top to orange to yellow.
    ys = np.linspace(0, 1, H)[:, None]
    top, mid, bottom = np.array([235, 30, 140]), np.array([255, 120, 20]), np.array([255, 225, 40])
    grad = np.where(ys[..., None] < 0.5, top + (mid - top) * (ys[..., None] / 0.5),
                    mid + (bottom - mid) * ((ys[..., None] - 0.5) / 0.5))
    grad = np.broadcast_to(grad, (H, W, 3)).astype(np.uint8)
    fill = Image.fromarray(np.dstack([grad, np.full((H, W), 255, np.uint8)]), "RGBA")
    art.paste(fill, (0, 0), letters)
    # Highlights: a white stripe across the upper letters, as a writer's shine.
    shine = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shine).polygon([(0, 250), (W, 205), (W, 228), (0, 273)], fill=255)
    art.paste((255, 255, 255, 255), (0, 0), Image.fromarray(np.minimum(np.asarray(shine), np.asarray(letters))))

    draw = ImageDraw.Draw(art)
    _drips(draw, rng, letters, (255, 200, 40, 255), 9)

    # The runner and chevrons on their own layer, mirrored with ``flip`` for a right wall (seen
    # from the course, its run goes right to left), the letters left readable.
    signs = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(signs)
    # Chevrons under the letters, pointing along the run.
    for i in range(5):
        x, y = 560 + i * 130, 740
        for colour, grow in (((15, 12, 20, 255), 10), ((40, 230, 255, 255), 0)):
            draw.line([(x - grow, y - 55 - grow), (x + 55 + grow, y), (x - grow, y + 55 + grow)],
                      fill=colour, width=26 + 2 * grow, joint="curve")

    # A runner on the wall, left of the chevrons: one foot planted on a wall line, leaning away.
    def limb(points, colour, width):
        draw.line(points, fill=colour, width=width, joint="curve")
        for p in (points[0], points[-1]):
            draw.ellipse((p[0] - width / 2, p[1] - width / 2, p[0] + width / 2, p[1] + width / 2), fill=colour)

    for colour, width in (((15, 12, 20, 255), 34), ((40, 230, 255, 255), 18)):
        hip, neck = (330, 690), (380, 585)
        limb([hip, neck], colour, width)
        limb([hip, (420, 700), (455, 770)], colour, width)  # front leg, foot planted
        limb([hip, (285, 745), (220, 735)], colour, width)  # back leg trailing
        limb([neck, (440, 570), (500, 545)], colour, width)  # arm thrown forward
        limb([neck, (330, 630), (280, 600)], colour, width)  # arm back
        r = width * 1.4
        draw.ellipse((395 - r, 540 - r, 395 + r, 540 + r), fill=colour)
    for colour, width in (((15, 12, 20, 255), 22), ((250, 250, 245, 255), 10)):  # speed lines
        for k, y in enumerate((610, 650, 690)):
            draw.line([(110 + 25 * k, y), (230 + 15 * k, y)], fill=colour, width=width)
    art.alpha_composite(signs.transpose(Image.FLIP_LEFT_RIGHT) if flip else signs)

    draw = ImageDraw.Draw(art)
    for colour in ((235, 30, 140, 230), (40, 230, 255, 230), (255, 225, 40, 230)):  # overspray
        _spray_dots(draw, rng, (rng.uniform(250, W - 250), rng.uniform(150, H - 150)), 120, colour, 80)
    return art.convert("RGB")


def main() -> None:
    rng = np.random.default_rng(7)
    ASSETS.mkdir(exist_ok=True)
    brick(rng).save(ASSETS / "wall_run_brick.png")
    # The same piece for both walls, its runner and chevrons pointing the run's way on each.
    graffiti(copy.deepcopy(rng)).save(ASSETS / "wall_run_graffiti.png")
    graffiti(copy.deepcopy(rng), flip=True).save(ASSETS / "wall_run_graffiti_right.png")
    print("wrote", ", ".join(str(ASSETS / name) for name in
                             ("wall_run_brick.png", "wall_run_graffiti.png", "wall_run_graffiti_right.png")))


if __name__ == "__main__":
    main()
