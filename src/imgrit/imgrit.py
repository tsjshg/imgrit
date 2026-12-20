import functools
import logging
import warnings
from dataclasses import dataclass
from random import sample

from PIL import Image, ImageDraw
import numpy as np
from scipy import ndimage

from .layout import VoronoiLayout, boundary_distance, find_edge_point  # noqa: F401

# kmeans is the bottleneck of this library.
# For Voronoi sites it is fitted on subsampled pixels (see subsample_for_kmeans).
try:
    from sklearn.cluster import KMeans

    # I have scikit-learn
    HAVE_SKL = True
except ImportError:
    from scipy.cluster.vq import kmeans2

    HAVE_SKL = False

# k-means for Voronoi sites is fitted on randomly subsampled pixels.
# The fitting quality depends on the number of samples per cluster, not on
# the image size, so the sample size grows with the number of sites:
#   min(number of pixels, max(MIN_KMEANS_SAMPLES, KMEANS_SAMPLES_PER_SITE * sites))
# 200 samples per site keeps the k-means objective within about 2-3% of the
# full-pixel fit.
MIN_KMEANS_SAMPLES = 10_000
KMEANS_SAMPLES_PER_SITE = 200

logger = logging.getLogger(__name__)


def kmeans_sample_size(num_pixels, num_sites):
    """number of pixels used to fit k-means for the given number of sites"""
    return min(
        num_pixels, max(MIN_KMEANS_SAMPLES, KMEANS_SAMPLES_PER_SITE * num_sites)
    )


def subsample_for_kmeans(data, num_sites):
    """randomly pick rows of data (pixels) to fit k-means faster"""
    n = kmeans_sample_size(len(data), num_sites)
    if n >= len(data):
        return data
    idx = np.random.default_rng().choice(len(data), n, replace=False)
    return data[idx]


@dataclass
class Pixel:
    """A pixel with coordinate and the distance to the Voronoi site"""

    x: int
    y: int
    distance: float

    def to_array(self):
        return np.array([self.x, self.y], np.int64)


def _convert_boundaries(boundaries, width_dict):
    """Map adjacent color differences to line widths."""
    data = np.array([v[1] for v in boundaries]).reshape(-1, 1)
    k = len(width_dict)
    # A single boundary cannot be split into multiple width classes.
    levels, ranks = np.unique(data.ravel(), return_inverse=True)
    if len(levels) <= k:
        return [
            [edge, width_dict[rank]]
            for (edge, _), rank in zip(boundaries, ranks)
        ]
    data = data.astype(np.float64)
    if HAVE_SKL:
        kmeans = KMeans(n_clusters=k).fit(data)
        pred = kmeans.labels_
        centroid = kmeans.cluster_centers_
    else:
        centroid, pred = kmeans2(data, k, minit="++")
    # クラスターの中心の並びを調べる
    class_to_width = {v: i for i, v in enumerate(np.argsort(centroid.flatten()))}
    for i in range(len(boundaries)):
        # boundaries[i][1] = class_to_width[pred[i]] + 1
        boundaries[i][1] = width_dict[class_to_width[pred[i]]]
    return boundaries


LINE_UNITS = ("px", "region")


def _line_width_px(width, unit, layout):
    """line width in pixels; `unit` is "px" or "region" (relative to the
    typical region size of the layout)"""
    if unit not in LINE_UNITS:
        raise ValueError(f"line_unit must be one of {LINE_UNITS}, got {unit!r}")
    return width * layout.region_size if unit == "region" else width


def _draw_width(width_px):
    """Pillow line width: a positive width draws at least one pixel"""
    return max(1, int(round(width_px))) if width_px > 0 else 0


def _render_mosaic(array, layout, line_width, line_unit, verbose, boundary, with_sites):
    sites = layout.sites
    colors = array[sites[:, 0], sites[:, 1]]
    pixels = colors[layout.labels]
    if verbose:
        # Preserve the original error metric, measured before drawing lines.
        error = np.abs(pixels.astype(np.int16) - array).sum() / layout.labels.size
    img = Image.fromarray(pixels)
    if boundary:
        draw = ImageDraw.Draw(img)
        if isinstance(line_width, dict):
            widths = {
                k: _draw_width(_line_width_px(v, line_unit, layout))
                for k, v in line_width.items()
            }
            colors = colors.astype(np.int16)
            edges = [
                [segment, np.abs(colors[i] - colors[j]).sum()]
                for i, j, segment in layout.segments
            ]
            boundaries = _convert_boundaries(edges, widths) if edges else []
        else:
            width = _draw_width(_line_width_px(line_width, line_unit, layout))
            boundaries = [(segment, width) for _, _, segment in layout.segments]
        for segment, width in boundaries:
            if width == 0:
                continue
            try:
                draw.line(segment, fill=(0, 0, 0), width=width)
            except (TypeError, ValueError):
                logger.warning("failed to draw a boundary line: %r", segment)
        if with_sites:
            for row, col in sites:
                draw.text((col, row), "x")
    return (img, error) if verbose else img


class VoronoiRegion:
    """A Voronoi region"""

    def __init__(self, site, color):
        """
        site: 2D array-like
            coordinate of the site
        color:
        """
        self.site = site
        # the color of this region
        self.color = color
        # Pixels that belong to this region
        self.followers = []

    def append(self, pixel):
        if not isinstance(pixel, Pixel):
            raise ValueError("pixel must be Pixel object.")
        self.followers.append(pixel)

    def size(self):
        # number of pixels in this region
        return len(self.followers) + 1

    def __sub__(self, obj):
        """color difference"""
        return np.abs(
            np.array(self.color, dtype=np.int32) - np.array(obj.color, dtype=np.int32)
        ).sum()


class VoronoiImage:
    """元画像とボロノイ制御点を保持してボロノイ画像としての最低限の機能を有する
    制御点の最適化などはこのクラスのインスタンスを受け取って、制御点の位置を最適化する設計が良いかと
    """

    def __init__(self, img, sites):
        """
        img: PIL image file
        sites: int or array-like. specify the number of Voronoi sites or concrete positions
        """
        # normalize to RGB: drops the alpha channel and expands
        # grayscale / palette images to 3 channels
        if img.mode != "RGB":
            img = img.convert("RGB")
        self.img = img
        # to NumPy array
        self.img_array = np.array(self.img)
        # axis0: height of the image
        # axis1: width of the image
        self.axis0, self.axis1, self.color_channels = self.img_array.shape
        # coordinate of all the pixel
        self.grid_array = [
            (x, y) for x in np.arange(self.axis0) for y in np.arange(self.axis1)
        ]
        if isinstance(sites, int):
            # sites are given by number
            self.sites_num = sites
            self.sites = self.init_sites()
        elif isinstance(sites, (list, tuple, np.ndarray)):
            # sites are given by specific values
            self.sites_num = len(sites)
            # to tuple
            temp = [tuple(v) for v in sites]
            if not all([self._is_in_frame(v) for v in temp]):
                raise ValueError("all sites must be within the image.")
            self.sites = tuple(temp)
        else:
            raise TypeError("sites must be int or 2D array-list object")
        # the followings are set after calling create_Voronoi_image method
        # Voronoi mosaic art
        self.voronoi_img = None
        # difference between the input pixel values and their Voronoi site pixel values
        self.error = None
        # each voronoi region
        self.regions = None

    def get_error(self):
        if self.error is None:
            return np.inf
        return self.error.sum()

    def init_sites(self):
        """determine Voronoi sites randomly"""
        return sample(self.grid_array, self.sites_num)

    def _is_in_frame(self, p):
        """within the frame?"""
        return 0 <= p[0] < self.axis0 and 0 <= p[1] < self.axis1

    def create_Voronoi_image(self, boundary=True, with_sites=False, line_width=1):
        """Voronoi image

        boundary: boolean
            with boundary lines or not
        with_sites: boolean
            if true, put 'x' on control points
        line_width: int or dict
            if dict is given like {0:1, 1:5, 2:10} line width are changed based on the color differences between neighbor Voronoit regions
        Returns: None
        """
        layout = VoronoiLayout((self.axis0, self.axis1), self.sites)
        self.voronoi_img, self.error = _render_mosaic(
            self.img_array, layout, line_width, "px", True, boundary, with_sites
        )
        # Only the legacy class exposes per-pixel followers.
        self.regions = [VoronoiRegion(s, self.img_array[tuple(s)]) for s in self.sites]
        for (row, col), index in zip(self.grid_array, layout.labels.flat):
            y, x = layout.sites[index]
            if row != y or col != x:
                self.regions[index].append(Pixel(row, col, np.hypot(row - y, col - x)))


class KMeansImage:
    def __init__(self, img_file):
        if isinstance(img_file, str):
            self.img = Image.open(img_file)
        else:
            self.img = img_file
        # normalize to RGB: drops the alpha channel and expands
        # grayscale / palette images to 3 channels
        if self.img.mode != "RGB":
            self.img = self.img.convert("RGB")
        self.img_array = np.array(self.img)
        self.h, self.w, self.channel = self.img_array.shape
        # X, Y
        data = np.array([[x, y] for x in np.arange(self.h) for y in np.arange(self.w)])
        # R G B L
        data = np.concatenate(
            [
                data,
                np.array([self.img_array[:, :, 0].flatten()]).T,  # R
                np.array([self.img_array[:, :, 1].flatten()]).T,  # G
                np.array([self.img_array[:, :, 2].flatten()]).T,  # B
                np.array([np.array(self.img.convert("L")).flatten()]).T,
            ],
            axis=1,
        )
        # all values are positive so dividing by the max gives values in [0, 1]
        # keep the scale to map centroids back to pixel coordinates / colors
        self.scale = data.max(axis=0)
        # avoid zero division for constant columns (e.g. an all-black channel)
        self.scale[self.scale == 0] = 1
        self.img_minmax = data / self.scale
        self.voronoi_img_instance = None

    def voronoi_img(
        self,
        num_sites,
        with_sites=False,
        line_width=1,
        boundary=True,
        mode="color",
        random=False,
    ):
        """Deprecated: use imgrit.find_sites and imgrit.render_mosaic."""
        warnings.warn(
            "KMeansImage.voronoi_img is deprecated and will be removed in a future "
            "version; use imgrit.find_sites and imgrit.render_mosaic instead",
            DeprecationWarning,
            stacklevel=2,
        )
        sites = self.find_sites(num_sites, mode=mode, random=random)
        self.voronoi_img_instance = VoronoiImage(self.img, sites)
        self.voronoi_img_instance.create_Voronoi_image(
            with_sites=with_sites, line_width=line_width, boundary=boundary
        )
        return self.voronoi_img_instance.voronoi_img, self.voronoi_img_instance.error

    def find_sites(self, num_sites, mode="color", random=False):
        """Voronoi sites as a list of (row, col) placed by k-means or randomly"""
        if mode == "color":
            # X, Y, R, G, B
            temp = self.img_minmax[:, [0, 1, 2, 3, 4]]
        elif mode == "L":  # black and white
            temp = self.img_minmax[:, [0, 1, 5]]
        else:
            raise ValueError("mode must be 'L' or 'color'.")
        if not random:
            # only the centroids are needed, so fitting on a subsample is enough
            temp = subsample_for_kmeans(temp, num_sites)
            if HAVE_SKL:
                kmeans = KMeans(n_clusters=num_sites).fit(temp)
                centroid = kmeans.cluster_centers_
            else:
                centroid, _ = kmeans2(temp, num_sites, minit="++")
        else:
            idx = sample(range(temp.shape[0]), num_sites)
            centroid = temp[idx, :]
        # scale the first two columns back to pixel coordinates with the
        # same factors used in __init__ (h - 1 and w - 1), so the results
        # always stay within the image frame
        sites = [
            tuple(v)
            for v in (centroid[:, [0, 1]] * self.scale[[0, 1]])
            .round()
            .astype(np.int32)
        ]
        # rounding can produce duplicated sites; drop them keeping the order
        return list(dict.fromkeys(sites))

    def clustered_img(self, num_sites):
        # X, Y, R, G, B
        input_data = self.img_minmax[:, [0, 1, 2, 3, 4]]
        if HAVE_SKL:
            kmeans = KMeans(n_clusters=num_sites).fit(input_data)
            labels = kmeans.labels_
            centroid = kmeans.cluster_centers_
        else:
            centroid, labels = kmeans2(input_data, num_sites, minit="++")
        # assign color to each cluster center, scaling the RGB columns back
        # with the same factors used in __init__
        cluster_centers = [
            v for v in (centroid[:, 2:] * self.scale[2:5]).round().astype(np.int32)
        ]
        # make image data based on pixel's cluster label
        temp = []
        for c in range(3):
            temp.append(
                np.array([cluster_centers[i][c] for i in labels])
                .astype(np.uint8)
                .reshape(self.h, self.w)
            )
        res_img_array = np.dstack(temp)
        return Image.fromarray(res_img_array)


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def _blur(a, sigma):
    """Gaussian-like blur whose cost does not grow with sigma"""
    if sigma < 2:
        return ndimage.gaussian_filter(a, sigma)
    # three passes of a box filter approximate a Gaussian:
    # the variance of a box of width n is (n**2 - 1) / 12
    size = max(3, int(round(2 * sigma)) | 1)
    for _ in range(3):
        a = ndimage.uniform_filter(a, size)
    return a


def _shade(z, light=(-1.0, -1.0, 1.3), ambient=0.35, shininess=18):
    """diffuse shading (1.0 on a flat surface) and specular highlight of a
    height map lit from the given direction (x right, y down, z to viewer)"""
    # A one-pixel axis has no slope and cannot be differenced.
    gy = np.gradient(z, axis=0) if z.shape[0] > 1 else np.zeros_like(z)
    gx = np.gradient(z, axis=1) if z.shape[1] > 1 else np.zeros_like(z)
    normal = np.dstack([-gx, -gy, np.ones_like(z)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    light = np.asarray(light, dtype=np.float64)
    light /= np.linalg.norm(light)
    half = light + np.array([0.0, 0.0, 1.0])
    half /= np.linalg.norm(half)
    diffuse = np.clip(normal @ light, 0, 1)
    specular = np.clip(normal @ half, 0, 1) ** shininess
    flat = ambient + (1 - ambient) * light[2]
    return (ambient + (1 - ambient) * diffuse) / flat, specular


def relief_image(
    img_array,
    sites,
    line_width=0.11,
    line_color=(115, 115, 115),
    height=0.04,
    groove=0.04,
    gloss=0.12,
):
    """render Voronoi regions as smooth, slightly raised paint separated by
    recessed lines. Sizes are relative to the typical region size
    sqrt(number of pixels / number of regions).

    img_array: RGB image as a NumPy array (height, width, 3)
    sites: list of (row, col)
    """
    layout = VoronoiLayout(img_array.shape[:2], sites)
    return _render_relief(
        img_array, layout, line_width, "region", line_color, height, groove, gloss
    )


def _render_relief(
    img_array, layout, line_width, line_unit, line_color, height, groove, gloss
):
    sites = layout.sites
    label, dist = layout.labels, layout.distances
    size = layout.region_size
    half_line = 0.5 * _line_width_px(line_width, line_unit, layout)
    colors = img_array[sites[:, 0], sites[:, 1]].astype(np.float32) / 255
    base = colors[label]

    # each region: a mound rising from the line and flat on the top
    t = np.clip((dist - half_line) / (0.3 * size), 0, 1)
    z = _blur(height * size * np.sin(t * np.pi / 2), 0.09 * size)
    if half_line > 0 and groove > 0:
        # U-shaped groove under the line, blurred slightly to keep its walls
        u = np.clip(dist / half_line, 0, 1)
        z = z + ndimage.gaussian_filter(
            np.where(dist < half_line, -groove * size * np.cos(u * np.pi / 2), 0.0), 0.8
        )
    shading, specular = _shade(z)
    # the foot of each mound gets less ambient light
    occlusion = 1 - min(3.5 * height, 0.3) * np.exp(
        -np.maximum(dist - half_line, 0) / (0.07 * size)
    )
    out = base * (shading * occlusion)[..., None] + gloss * specular[..., None]
    if half_line > 0:
        # matte line shaded by the groove
        line_rgb = np.broadcast_to(np.asarray(line_color, np.float32) / 255, (3,))
        line = line_rgb * shading[..., None] + gloss / 3 * specular[..., None]
        alpha = (1 - _smoothstep(0.7 * half_line, 1.1 * half_line, dist))[..., None]
        out = out * (1 - alpha) + line * alpha
    return Image.fromarray((np.clip(out, 0, 1) * 255).round().astype(np.uint8))


def _accept_positional_options(*names):
    """Keep old positional calls working: options after num_regions are
    keyword-only, but passing them positionally only emits a DeprecationWarning."""

    def decorate(func):
        @functools.wraps(func)
        def wrapper(img, num_regions=20, *args, **kwargs):
            if len(args) > len(names):
                raise TypeError(
                    f"{func.__name__}() takes at most {len(names) + 2} "
                    f"positional arguments ({len(args) + 2} given)"
                )
            if args:
                passed = names[: len(args)]
                warnings.warn(
                    f"passing {', '.join(passed)} to {func.__name__}() positionally "
                    "is deprecated; use keyword arguments",
                    DeprecationWarning,
                    stacklevel=2,
                )
                for name, value in zip(passed, args):
                    if name in kwargs:
                        raise TypeError(
                            f"{func.__name__}() got multiple values for argument {name!r}"
                        )
                    kwargs[name] = value
            return func(img, num_regions, **kwargs)

        return wrapper

    return decorate


def find_sites(img, num_regions=20, *, mode="L", random=False):
    """Return a list of (row, column) sites placed like voronoi_mosaic does.

    img: str (file path) or PIL.Image instance
    num_regions: int (default=20)
    mode: 'L' or 'color' (see voronoi_mosaic)
    random: boolean. if true, pick random pixels instead of k-means
    """
    return _place_sites(img, num_regions, mode, random)[1]


def _place_sites(img, num_regions, mode, random):
    # Keep the normalized image but release the feature matrix before rendering.
    km = KMeansImage(img)
    return km.img, km.find_sites(num_regions, mode=mode, random=random)


def _render_input(img, layout):
    if isinstance(img, str):
        with Image.open(img) as opened:
            return _render_input(opened, layout)
    shape = (img.height, img.width)
    if not isinstance(layout, VoronoiLayout):
        layout = VoronoiLayout(shape, layout)
    if layout.shape != shape:
        raise ValueError("layout shape must match the image height and width")
    return np.asarray(img.convert("RGB") if img.mode != "RGB" else img), layout


def render_mosaic(
    img,
    layout,
    *,
    line_width=1,
    line_unit="px",
    boundary=True,
    with_sites=False,
    verbose=False,
):
    """Render a Voronoi mosaic from a layout without placing the sites again.

    img: str (file path) or PIL.Image instance
    layout: VoronoiLayout, or a list of distinct integer (row, column) sites
    line_width: number or dict (default=1)
        width of the boundary lines. a dict like {0: 1, 1: 3, 2: 6} changes
        the width with the color difference between neighboring regions.
    line_unit: 'px' (default) or 'region'
        'px' gives line_width in pixels. 'region' gives it relative to the
        typical region size sqrt(number of pixels / number of regions).
    boundary: boolean (default=True). draw the boundary lines
    with_sites: boolean (default=False). put 'x' on the sites
    verbose: boolean (default=False)
        if true, also return the mean per-pixel sum of absolute RGB
        differences from the input, measured before drawing the lines
    """
    array, layout = _render_input(img, layout)
    return _render_mosaic(
        array, layout, line_width, line_unit, verbose, boundary, with_sites
    )


def render_relief(
    img,
    layout,
    *,
    line_width=0.11,
    line_unit="region",
    line_color=(115, 115, 115),
    height=0.04,
    groove=0.04,
    gloss=0.12,
):
    """Render a Voronoi relief from a layout without placing the sites again.

    img: str (file path) or PIL.Image instance
    layout: VoronoiLayout, or a list of distinct integer (row, column) sites
    The other arguments are the same as voronoi_relief.
    """
    array, layout = _render_input(img, layout)
    return _render_relief(
        array, layout, line_width, line_unit, line_color, height, groove, gloss
    )


@_accept_positional_options(
    "mode", "random", "line_width", "line_color", "height", "groove", "gloss"
)
def voronoi_relief(
    img,
    num_regions=20,
    *,
    mode="L",
    random=False,
    line_width=0.11,
    line_unit="region",
    line_color=(115, 115, 115),
    height=0.04,
    groove=0.04,
    gloss=0.12,
):
    """create Voronoi mosaic art that looks like glossy, slightly raised paint
    separated by recessed lines, lit from the upper left.

    img: str (file path) or PIL.Image instance
    num_regions: int (default=20)
        number of regions.
    The other arguments are keyword-only.
    mode: 'L' or 'color'
        features used by k-means to place the Voronoi sites (see voronoi_mosaic).
    random: boolean
        if true, use randomly selected sites instead of k-means (default False)
    line_width: float (default=0.11)
        width of the boundary lines. 0 removes the lines.
    line_unit: 'region' (default) or 'px'
        'region' gives line_width relative to the typical region size
        sqrt(number of pixels / num_regions). 'px' gives it in pixels.
    line_color: int or (R, G, B) (default=(115, 115, 115))
        color of the boundary lines. an int gives a gray level.
    height: float (default=0.04)
        height of the raised regions relative to the typical region size.
        0 makes them flat.
    groove: float (default=0.04)
        depth of the groove under the lines relative to the typical region size.
    gloss: float (default=0.12)
        strength of the specular highlights.
    """
    img, sites = _place_sites(img, num_regions, mode, random)
    return render_relief(
        img,
        sites,
        line_width=line_width,
        line_unit=line_unit,
        line_color=line_color,
        height=height,
        groove=groove,
        gloss=gloss,
    )


@_accept_positional_options("line_width", "mode", "random", "verbose")
def voronoi_mosaic(
    img,
    num_regions=20,
    *,
    line_width=1,
    line_unit="px",
    mode="L",
    random=False,
    verbose=False,
):
    """create Voronoi mosaic art from your input image.

    img: str (file path) or PIL.Image instance
    num_regions: int (default=20)
        number of regions. larger value may take few minutes to convert the images.
    The other arguments are keyword-only.
    line_width: number or dict (default=1)
        line width for Voronoi boundaries. a dict like {0: 1, 1: 3, 2: 6}
        changes the width with the color difference between neighboring regions.
    line_unit: 'px' (default) or 'region'
        'px' gives line_width in pixels. 'region' gives it relative to the
        typical region size sqrt(number of pixels / num_regions).
    mode: 'L' or 'color'
        features used by k-means to place the Voronoi sites. 'L' (default)
        uses the gray scale intensity, 'color' uses the RGB values.
        the output image is colored in both cases.
    random: boolean
        if true, return not using k-means to make voronoi sites but randomly selected sites (default False)
    verbose: boolean
        if true, return error values difference between original image and voronoi image (for research purpose, default False)
    """
    img, sites = _place_sites(img, num_regions, mode, random)
    return render_mosaic(
        img, sites, line_width=line_width, line_unit=line_unit, verbose=verbose
    )


def warhol_effect(img, n_clusters=5):
    """create Warhol effect art from your input image.

    img: str (file path) or PIL.Image instance
    n_clusters: int (default=5)
        number of colors to use
    """
    img = KMeansImage(img)
    return img.clustered_img(n_clusters)
