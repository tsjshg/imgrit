"""Image-independent Voronoi layouts. Site coordinates are (row, column)."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.spatial import Delaunay, KDTree, QhullError, Voronoi


@dataclass(frozen=True, eq=False)
class VoronoiLayout:
    """Reusable partition for images of shape (height, width).

    Sites are distinct integer (row, column) pairs. Computed arrays are
    read-only and cached for the lifetime of this object.
    """

    shape: tuple[int, int]
    sites: np.ndarray

    def __post_init__(self):
        shape = tuple(self.shape)
        if len(shape) != 2 or not all(
            isinstance(n, (int, np.integer)) and n > 0 for n in shape
        ):
            raise ValueError("shape must be a positive (height, width) pair")
        sites = np.asarray(self.sites)
        if (sites.ndim != 2 or sites.shape[1] != 2 or not len(sites)
                or not np.issubdtype(sites.dtype, np.integer)):
            raise ValueError("expected one or more integer (row, column) sites")
        if np.any(sites < 0) or np.any(sites >= shape):
            raise ValueError("all sites must be within the image")
        if len(np.unique(sites, axis=0)) != len(sites):
            raise ValueError("sites must be distinct")
        sites = sites.astype(np.intp, copy=True)
        sites.setflags(write=False)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "sites", sites)

    @property
    def region_size(self):
        """Typical region size in pixels: sqrt(number of pixels / number of sites)."""
        h, w = self.shape
        return float(np.sqrt(h * w / len(self.sites)))

    @cached_property
    def labels(self):
        """Index of the closest site at each pixel."""
        if len(self.sites) == 1:
            labels = np.zeros(self.shape, np.intp)
        else:
            pixels = np.indices(self.shape, dtype=float).reshape(2, -1).T
            labels = KDTree(self.sites).query(pixels)[1].reshape(self.shape)
        labels.setflags(write=False)
        return labels

    @cached_property
    def distances(self):
        """Distance in pixels to the closest cell edge."""
        dist = _boundary_distances(self.labels, self.sites)
        dist.setflags(write=False)
        return dist

    @cached_property
    def segments(self):
        """Tuples of (site index, site index, endpoints in Pillow x/y order)."""
        h, w = self.shape
        return tuple(_boundary_segments(self.sites, w - 1, h - 1))


def _clip_line(origin, direction, x_max, y_max, start=-np.inf):
    """Clip origin + t * direction (t >= start) to the image in (x, y)."""
    end = np.inf
    for pos, step, limit in zip(origin, direction, (x_max, y_max)):
        if step == 0:
            if not 0 <= pos <= limit:
                return None
            continue
        lo, hi = sorted((-pos / step, (limit - pos) / step))
        start = max(start, lo)
        end = min(end, hi)
        if start > end:
            return None
    return tuple(origin + end * direction), tuple(origin + start * direction)


def find_edge_point(ridge_point_pair, regions, vor, x_max=600, y_max=400, center=None):
    """Return the visible part of an infinite Voronoi ridge in (x, y)."""
    vertex = vor.vertices[max(ridge_point_pair)][::-1]
    a, b = vor.points[list(regions), ::-1]
    dx, dy = b - a
    direction = np.array([-dy, dx])
    # The sites' mean is inside the convex hull. The ray points away
    # from it across the hull edge joining a and b.
    if center is None:
        center = vor.points.mean(axis=0)[::-1]
    if (center - a) @ direction > 0:
        direction = -direction
    return _clip_line(vertex, direction, x_max, y_max, start=0)


def _boundary_segments(sites, x_max, y_max):
    """Yield adjacent site indices and their visible boundary in (x, y)."""
    points = np.asarray(sites, dtype=np.float64)
    # Lexicographic order follows the line for any collinear set.
    unique, indices = np.unique(points, axis=0, return_index=True)
    if len(unique) < 2:
        return
    dy, dx = unique[-1] - unique[0]
    if np.all((unique - unique[0]) @ [dx, -dy] == 0):
        direction = np.array([-dy, dx])
        for i, j in zip(indices, indices[1:]):
            midpoint = (points[i] + points[j])[::-1] / 2
            yield i, j, _clip_line(midpoint, direction, x_max, y_max)
        return

    vor = Voronoi(points)
    center = points.mean(axis=0)[::-1]
    for (i, j), ridge in vor.ridge_dict.items():
        if -1 in ridge:
            segment = find_edge_point(ridge, (i, j), vor, x_max, y_max, center)
            if segment is None:
                continue
        else:
            # Pillow clips finite segments to the image.
            segment = tuple(map(tuple, vor.vertices[ridge, ::-1]))
        yield i, j, segment


def _voronoi_neighbors(sites):
    """indices of the neighboring sites of each site as an (n, max degree)
    array padded with -1. Extra (non-neighboring) sites are harmless."""
    n = len(sites)
    if n > 16:
        try:
            # Delaunay neighbors are exactly the Voronoi neighbors
            indptr, indices = Delaunay(sites).vertex_neighbor_vertices
            degree = np.diff(indptr)
            neighbors = np.full((n, degree.max()), -1, dtype=np.intp)
            for i in range(n):
                neighbors[i, : degree[i]] = indices[indptr[i] : indptr[i + 1]]
            return neighbors
        except QhullError:  # e.g. all sites on a line
            pass
    # few or degenerate sites: every other site is a candidate
    return np.array([[j for j in range(n) if j != i] for i in range(n)], np.intp)


def boundary_distance(shape, sites):
    layout = VoronoiLayout(shape, sites)
    return layout.labels, layout.distances


def _boundary_distances(labels, sites):
    """Distance to the Voronoi boundary for every pixel.

    The boundary between the sites s1 and sj is their perpendicular bisector,
    and the distance from a pixel p in the region of s1 to it is
    (|p - sj|**2 - |p - s1|**2) / (2 |sj - s1|). A Voronoi region is convex
    and its edges lie on the bisectors with the neighboring sites, so the
    distance to the boundary is the minimum over the neighbors.
    """
    h, w = labels.shape
    sites = np.asarray(sites, dtype=np.float64)
    if len(sites) < 2:
        return np.full((h, w), np.inf)
    pixels = np.indices(labels.shape, dtype=float).reshape(2, -1).T
    nearest = labels.ravel()
    s1 = sites[nearest]
    d0_squared = ((pixels - s1) ** 2).sum(axis=1)
    neighbors = _voronoi_neighbors(sites)
    dist = np.full(len(pixels), np.inf)
    for j in range(neighbors.shape[1]):
        nb = neighbors[nearest, j]
        ok = nb >= 0
        sj = sites[nb[ok]]
        to_bisector = (((pixels[ok] - sj) ** 2).sum(axis=1) - d0_squared[ok]) / (
            2 * np.linalg.norm(sj - s1[ok], axis=1)
        )
        dist[ok] = np.minimum(dist[ok], to_bisector)
    return dist.reshape(h, w)
