from importlib.metadata import PackageNotFoundError, version

from .layout import VoronoiLayout
from .imgrit import find_sites, render_mosaic, render_relief
from .imgrit import voronoi_mosaic
from .imgrit import voronoi_relief
from .imgrit import warhol_effect
from .stained_glass import render_stained_glass, stained_glass

try:
    __version__ = version(__package__)
except PackageNotFoundError:
    # running from a source tree without installation
    __version__ = "0+unknown"
