"""Decorative frames for stained glass. All coordinates are relative."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

STYLES = ("siena", "gothic", "venezia", "geometric", "simple")
TRADITIONAL = ((246, 182, 52), (15, 46, 106), (155, 22, 14), (248, 229, 167))


def extract(img):
    """Pick four roles from a median-cut palette, adjusting contrast for the frame."""
    sample = img.convert("RGB")
    sample.thumbnail((192, 192))
    q = sample.quantize(12)
    swatches = np.array(q.getpalette()).reshape(-1, 3)
    colors = swatches[[i for n, i in sorted(q.getcolors(), reverse=True)]]
    lum = colors @ [0.299, 0.587, 0.114]
    dark = colors[np.argmin(abs(lum - 42))]
    light = colors[lum.argmax()]
    accent = colors[
        np.argmax(
            np.linalg.norm(colors - dark, axis=1)
            * np.linalg.norm(colors - light, axis=1)
        )
    ]
    bright = colors[np.argmax((colors.max(1) - colors.min(1)) * lum)]
    return tuple(
        tuple(map(int, c))
        for c in (
            bright * 0.78 + 255 * 0.22,
            dark * 0.77,
            accent,
            light * 0.46 + 255 * 0.54,
        )
    )


def add_frame(panel, style, colors):
    """Extend the canvas, preserving all pixels of the original panel."""
    w, h = panel.size
    b = max(1, round(min(w, h) * (0.023 if style == "simple" else 0.072)))
    W, H = w + 2 * b, h + 2 * b
    y, x = np.indices((H, W), dtype=np.float32)
    u, v = np.minimum(x, W - 1 - x), np.minimum(y, H - 1 - y)
    depth = np.minimum(u, v) / b
    edge = depth < 1
    d = depth[edge]
    # Sample near pixel centers on narrow borders so a 2px band still shows color.
    if b < 4:
        d = (d * b + 0.5) / b
    horizontal = (v <= u)[edge]
    t = np.where(horizontal, x[edge], y[edge])
    length = np.where(horizontal, W - 1 - b, H - 1 - b)
    count = np.maximum(2, 2 * np.rint(length / (b * 1.63)))
    units = (t - b / 2) * count / length
    k = np.rint(units).astype(int)
    p, q = units - k, d - 0.5
    r, theta = np.hypot(p, q), np.arctan2(q, p)
    gold, blue, red, white = colors
    lead = (10, 8, 12)
    a = np.full((len(p), 3), lead, dtype=np.float32)
    band = abs(q) < 0.35
    a[band] = blue
    a[(abs(q) > 0.386) & (abs(q) < 0.438)] = gold

    def paint(mask, c):
        a[mask & band] = c

    def layers(field, rings, mask=True):
        for limit, c in rings:
            paint((field < limit) & mask, c)

    corner = (u[edge] < b) & (v[edge] < b)
    if style == "simple":
        a[:] = lead
        a[(abs(q) > 0.095) & (abs(q) < 0.31)] = gold
        a[(abs(q) > 0.14) & (abs(q) < 0.205)] = white
        if b == 1:
            a[:] = gold
    elif style == "siena":
        paint(abs(q) < 0.036, gold)
        odd = k % 2 == 1
        layers(
            abs(p) * 0.82 + abs(q),
            [
                (0.37, lead),
                (0.335, gold),
                (0.251, lead),
                (0.218, red),
                (0.10, lead),
                (0.068, white),
            ],
            odd,
        )
        layers(r, [(0.34, lead), (0.31, white), (0.265, lead), (0.24, red)], ~odd)
        layers(r - 0.055 * np.cos(6 * theta), [(0.17, lead), (0.136, gold)], ~odd)
        layers(r, [(0.085, lead), (0.05, white)], ~odd)
    elif style == "gothic":
        # Two circular arcs meeting at a pointed apex, enclosing a quatrefoil.
        arch = np.hypot(abs(p) + 0.30, np.minimum(q - 0.21, 0))
        layers(
            arch,
            [(0.82, lead), (0.785, white), (0.732, gold), (0.696, lead), (0.655, red)],
        )
        quatrefoil = np.hypot(
            np.maximum(abs(p), abs(q - 0.04)) - 0.118, np.minimum(abs(p), abs(q - 0.04))
        )
        layers(quatrefoil, [(0.149, lead), (0.12, white), (0.079, blue)])
        layers(np.hypot(p, q - 0.04), [(0.083, lead), (0.052, gold)])
    elif style == "venezia":
        phase = np.pi * units
        stem = 0.15 * np.sin(phase)
        layers(abs(q - stem), [(0.062, lead), (0.038, gold), (0.012, white)])
        for sign in (-1, 1):
            side = np.where(k % 2, -1, 1) * sign
            dx, dy = p - 0.218 * sign, q * side - 0.183
            blade = ((dx + 0.49 * dy) / 0.205) ** 2 + ((dy - 0.49 * dx) / 0.103) ** 2
            layers(blade, [(1.42, lead), (1, gold), (0.44, white)])
            paint((blade < 1) & (abs(dy - 0.49 * dx) < 0.016), red)
        # Paired scrolls curl back from the leaf tips.
        dx = abs(p) - 0.36
        dy = q * np.sign(p) * np.where(k % 2, -1, 1) + 0.082
        angle = (np.arctan2(dy, dx) + np.pi) % (2 * np.pi)
        scroll = abs(np.hypot(dx, dy) - (0.175 - 0.019 * angle))
        layers(scroll, [(0.045, lead), (0.023, gold)])
        layers(r, [(0.126, lead), (0.101, gold), (0.072, red), (0.033, white)])
    elif style == "geometric":
        tile = np.maximum(abs(p), abs(q))
        star = np.minimum(tile, (abs(p) + abs(q)) * 0.707)
        paint(abs(p) > 0.36, red)
        paint(abs(abs(p) - 0.36) < 0.022, lead)
        layers(
            star,
            [(0.27, lead), (0.232, gold), (0.177, lead), (0.139, red), (0.078, white)],
        )
        paint(abs(p) > 0.48, lead)
    if style not in ("simple", "siena"):
        # A separate jewel hides the mitre where the orientation changes.
        paint(corner, blue)
        layers(r, [(0.35, lead), (0.32, gold), (0.28, lead), (0.245, red)], corner)
        layers(
            abs(p) + abs(q),
            [(0.216, lead), (0.173, white), (0.106, gold), (0.069, blue)],
            corner,
        )
    rng = np.random.default_rng(33)
    field = gaussian_filter(
        rng.standard_normal((H, W), dtype=np.float32), max(0.6, b * 0.065)
    )
    a *= (1 + 0.027 * b * field[edge] + rng.normal(0, 0.032, len(d)))[:, None]
    rgb = np.zeros((H, W, 3), np.uint8)
    rgb[edge] = np.clip(a, 0, 255)
    rgb = gaussian_filter(rgb, (0.49, 0.49, 0))
    result = Image.fromarray(rgb)
    result.paste(panel, (b, b))
    return result
