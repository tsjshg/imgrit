"""Regression tests for Voronoi boundaries and single-pixel axes."""

import pytest
from PIL import Image

from imgrit import voronoi_mosaic, voronoi_relief
from imgrit.imgrit import VoronoiImage


@pytest.mark.parametrize("count", [1, 2])
def test_small_region_count(count):
    img = Image.new("RGB", (80, 80), "white")
    result = voronoi_mosaic(img, count)
    assert result.size == img.size
    assert result.getextrema()[0] == ((255, 255) if count == 1 else (0, 255))


def render(sites):
    vi = VoronoiImage(Image.new("RGB", (81, 81), "white"), sites)
    vi.create_Voronoi_image()
    return vi.voronoi_img


def test_ray_points_away_from_third_site():
    img = render([(43, 10), (43, 70), (78, 40)])
    assert img.getpixel((40, 10)) == (0, 0, 0)
    assert img.getpixel((40, 70)) == (255, 255, 255)


def test_rays_cross_frame_from_outside():
    img = render([(40, 10), (40, 70), (41, 40)])
    row = [img.getpixel((x, 40)) for x in range(81)]
    for x in (25, 55):
        assert (0, 0, 0) in row[x - 1 : x + 2]


@pytest.mark.parametrize("effect", [voronoi_mosaic, voronoi_relief])
@pytest.mark.parametrize("size", [(80, 1), (1, 80)])
def test_single_pixel_axis(effect, size):
    img = Image.new("RGB", size, "white")
    assert effect(img, 20).size == img.size


def test_collinear_sites_in_arbitrary_order():
    img = render([(70, 70), (10, 10), (40, 40)])
    for point in [(25, 25), (55, 55), (50, 0), (80, 30)]:
        assert img.getpixel(point) == (0, 0, 0)
    assert img.getpixel((40, 40)) == (255, 255, 255)


@pytest.mark.parametrize("count", [1, 2])
def test_adaptive_width_with_few_sites(count):
    img = Image.new("RGB", (81, 81), "white")
    vi = VoronoiImage(img, [(40, 10), (40, 70)][:count])
    vi.create_Voronoi_image(line_width={0: 1, 1: 3})
    expected = (255, 255, 255) if count == 1 else (0, 0, 0)
    assert vi.voronoi_img.getpixel((40, 40)) == expected
