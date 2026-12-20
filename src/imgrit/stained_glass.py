"""Transmitted light and painted contours inspired by Siena's cathedral window."""

import numpy as np
from PIL import Image
from scipy import ndimage

from . import _frames
from .imgrit import _line_width_px, _place_sites, _render_input, _smoothstep


def _noise(rng, shape, scale):
    """Unit-variance ripples with a resolution-dependent grain size."""
    field = rng.standard_normal(shape, dtype=np.float32)
    field = ndimage.gaussian_filter(field, max(0.5, scale))
    field -= field.mean()
    return field / max(float(field.std()), 1e-6)


def _enamel(rgb):
    """Map warm hues to ruby and amber, cool hues to cobalt and turquoise."""
    r, g, b = np.moveaxis(rgb, -1, 0)
    warm = np.clip((r - b) * 5 + 0.5, 0, 1)
    value = np.maximum.reduce([r, g, b])
    # Keep the lightest areas ivory and the deepest shadows almost opaque.
    tone = 0.65 * value + 0.35 * (r + g + b) / 3
    stops = [0, 0.13, 0.32, 0.50, 0.64, 0.76, 0.87, 1]
    ruby = [
        [6, 4, 8],
        [26, 9, 14],
        [98, 13, 14],
        [182, 21, 14],
        [220, 51, 20],
        [227, 89, 21],
        [255, 182, 53],
        [255, 250, 218],
    ]
    blue = [
        [4, 4, 8],
        [9, 13, 42],
        [10, 28, 116],
        [13, 60, 164],
        [32, 157, 196],
        [107, 201, 208],
        [198, 228, 212],
        [255, 251, 220],
    ]
    result = np.empty_like(rgb)
    for c in range(3):
        a = np.interp(tone, stops, np.asarray(ruby)[:, c])
        b = np.interp(tone, stops, np.asarray(blue)[:, c])
        result[..., c] = (a * warm + b * (1 - warm)) / 255
    return result


def stained_glass(
    img,
    num_regions=250,
    *,
    mode="L",
    random=False,
    line_width=0.072,
    line_unit="region",
    texture=0.55,
    backlight=0.8,
    seed=0,
    painted=False,
    preserve=0.8,
    frame=None,
    frame_colors="auto",
):
    """Place sites as in voronoi_mosaic and render a stained-glass panel.

    See render_stained_glass for rendering options. The seed controls
    texture only. Reuse a VoronoiLayout to reproduce site placement.
    """
    img, sites = _place_sites(img, num_regions, mode, random)
    return render_stained_glass(
        img,
        sites,
        line_width=line_width,
        line_unit=line_unit,
        texture=texture,
        backlight=backlight,
        seed=seed,
        painted=painted,
        preserve=preserve,
        frame=frame,
        frame_colors=frame_colors,
    )


def render_stained_glass(
    img,
    layout,
    *,
    line_width=0.072,
    line_unit="region",
    texture=0.55,
    backlight=0.8,
    seed=0,
    painted=False,
    preserve=0.8,
    frame=None,
    frame_colors="auto",
):
    """Render a PIL image or file path with a VoronoiLayout or (row, col) sites.

    preserve (0 to 1) mixes original RGB into the Siena palette before lighting.
    Each pane uses its site's color unless painted=True adds image contours.
    line_width is relative to region size by default. Use line_unit="px" for
    pixels. Set it to zero to remove the lead. texture and backlight range
    from 0 to 1. seed controls the random texture.
    frame is None, "siena", "gothic", "venezia", "geometric" or "simple".
    Frames expand the canvas. frame_colors is "auto" (from the input image)
    or "traditional" (gold, blue, red and ivory).
    """
    if isinstance(frame, str):
        frame = frame.lower()
        if frame == "none":
            frame = None
    if frame is not None and frame not in _frames.STYLES:
        raise ValueError(f"frame must be None or one of {_frames.STYLES}")
    if frame_colors not in ("auto", "traditional"):
        raise ValueError("frame_colors must be 'auto' or 'traditional'")
    if not 0 <= preserve <= 1:
        raise ValueError("preserve must be in [0, 1]")

    array, layout = _render_input(img, layout)
    radius = _line_width_px(line_width, line_unit, layout) / 2
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("line_width must be finite and nonnegative")
    if not 0 <= texture <= 1 or not 0 <= backlight <= 1:
        raise ValueError("texture and backlight must be in [0, 1]")
    panel = _render_panel(
        array, layout, radius, texture, backlight, seed, painted, preserve
    )
    if frame is None:
        return panel
    colors = (
        _frames.extract(Image.fromarray(array))
        if frame_colors == "auto"
        else _frames.TRADITIONAL
    )
    return _frames.add_frame(panel, frame, colors)


def _render_panel(array, layout, radius, texture, backlight, seed, painted, preserve):
    def colorize(colors):
        if preserve == 1:
            return colors
        return (1 - preserve) * _enamel(colors) + preserve * colors

    rng = np.random.default_rng(seed)
    size = layout.region_size
    labels = layout.labels
    dist = layout.distances.astype(np.float32) if radius else None
    y, x = layout.sites.T
    if painted:
        rgb = array.astype(np.float32) / 255
        gray = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
        # Keep the silhouette and painted details across the boundaries of panes.
        smooth = ndimage.gaussian_filter(rgb, (max(0.6, size * 0.025),) * 2 + (0,))
        tone = colorize(smooth)
        glass = 0.65 * tone + 0.35 * tone[y, x][labels]
        sigma = max(0.7, size * 0.034)
        stroke = ndimage.gaussian_gradient_magnitude(gray, sigma) * sigma
        ink = _smoothstep(0.016, 0.115, stroke)
    else:
        colors = array[y, x].astype(np.float32) / 255
        glass = colorize(colors)[labels]
        ink = 0

    # Slow variation in optical density, without surface specular highlights.
    waves = _noise(rng, layout.shape, 0.29 * size)
    grain = _noise(rng, layout.shape, size * 0.035)
    tint = rng.uniform(-0.27, 0.27, len(y)).astype(np.float32)[labels]
    density = 1 + texture * (tint + 0.13 * waves + 0.035 * grain)
    glass **= np.clip(density, 0.55, 1.55)[..., None]
    h, w = layout.shape
    yy, xx = np.ogrid[:h, :w]
    sky = np.exp(-3 * ((xx / w - 0.46) ** 2 + (yy / h - 0.36) ** 2))
    light = 0.72 + backlight * (0.13 + 0.36 * sky)
    light *= 1 + texture * (0.17 * waves + 0.083 * grain + tint * 0.36)
    light *= 1 - 0.86 * ink
    if dist is not None:
        gap = dist - radius * (1 + texture * (0.16 * grain + 0.14 * waves))
        light *= 1 - 0.46 * np.exp(-np.maximum(gap, 0) / max(0.6, size * 0.05))
        light *= _smoothstep(-0.65, 0.65, gap)
    glass *= light[..., None]
    # Weak scatter from bright panes across nearly opaque lead.
    if backlight:
        halo = ndimage.gaussian_filter(glass**2, (size * 0.08, size * 0.08, 0))
        glass += 0.07 * backlight * halo + 0.016
    else:
        glass += 0.016
    return Image.fromarray(np.rint(np.clip(glass, 0, 1) * 255).astype(np.uint8))
