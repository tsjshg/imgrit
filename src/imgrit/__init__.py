from importlib.metadata import PackageNotFoundError, version

from .geometry import VoronoiGeometry
from .imgrit import find_sites, render_mosaic, render_relief
from .imgrit import voronoi_mosaic
from .imgrit import voronoi_relief
from .imgrit import warhol_effect

try:
    __version__ = version(__package__)
except PackageNotFoundError:
    # running from a source tree without installation
    __version__ = "0+unknown"
