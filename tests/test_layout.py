"""Public placement and rendering APIs."""

import numpy as np
import pytest
from PIL import Image

import imgrit
from imgrit.imgrit import KMeansImage


@pytest.fixture
def img():
    return Image.fromarray(np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3))


def test_reuse_without_refitting(img, monkeypatch):
    sites = imgrit.find_sites(img, 5, mode="color")
    layout = imgrit.VoronoiLayout((8, 12), sites)

    def unexpected(*args, **kwargs):
        pytest.fail("rendering should not fit sites or recompute labels")

    monkeypatch.setattr(KMeansImage, "find_sites", unexpected)
    flat = imgrit.render_mosaic(img, layout, boundary=False)
    assert "distances" not in vars(layout)
    assert "segments" not in vars(layout)
    monkeypatch.setattr(imgrit.layout, "KDTree", unexpected)
    relief = imgrit.render_relief(img, layout, line_width=0, height=0, gloss=0)
    assert flat.tobytes() == relief.tobytes()
    assert "segments" not in vars(layout)
    imgrit.render_mosaic(img, layout)
    assert layout.segments is layout.segments
    assert layout.distances is layout.distances


def test_manual_layout_uses_new_image_colors(img, tmp_path):
    sites = np.array([[2, 1], [2, 9]])
    layout = imgrit.VoronoiLayout((8, 12), sites)
    sites[:] = 0
    assert not layout.sites.flags.writeable
    assert not layout.labels.flags.writeable
    flat = imgrit.render_mosaic(img, layout, boundary=False)
    assert flat.getpixel((0, 7)) == img.getpixel((1, 2))
    assert flat.getpixel((11, 0)) == img.getpixel((9, 2))
    path = str(tmp_path / "gray.png")
    Image.new("L", img.size, 70).save(path)
    assert imgrit.render_mosaic(path, layout, boundary=False).getpixel((0, 0)) == (70,) * 3


def test_legacy_calls_and_explicit_sites(img, monkeypatch):
    sites = [(1, 2), (7, 9), (3, 6)]

    def fixed(self, num_sites, mode, random):
        assert (num_sites, mode, random) == (3, "color", True)
        return sites

    monkeypatch.setattr(KMeansImage, "find_sites", fixed)
    # positional options still work for the original functions, with a warning
    with pytest.warns(DeprecationWarning, match="positionally"):
        mosaic, error = imgrit.voronoi_mosaic(img, 3, 2, "color", True, True)
    assert mosaic.tobytes() == imgrit.render_mosaic(img, sites, line_width=2).tobytes()
    flat = imgrit.render_mosaic(img, sites, boundary=False)
    diff = np.asarray(img, dtype=int) - np.asarray(flat)
    assert error == np.abs(diff).sum() / 96
    with pytest.warns(DeprecationWarning, match="positionally"):
        relief = imgrit.voronoi_relief(img, 3, "color", True, 0.3, 70, 0.1, 0.2, 0.4)
    expected = imgrit.render_relief(
        img, sites, line_width=0.3, line_color=70, height=0.1, groove=0.2, gloss=0.4
    )
    assert relief.tobytes() == expected.tobytes()


def test_keyword_calls_do_not_warn(img, recwarn):
    imgrit.voronoi_mosaic(img, 3, line_width=2, mode="color", random=True)
    imgrit.voronoi_relief(img, 3, mode="color", random=True, gloss=0.2)
    assert not [w for w in recwarn if w.category is DeprecationWarning]


def test_positional_errors(img):
    with pytest.raises(TypeError, match="positional"):
        imgrit.voronoi_mosaic(img, 3, 1, "L", False, False, "extra")
    with pytest.raises(TypeError, match="multiple values"), pytest.warns(DeprecationWarning):
        imgrit.voronoi_mosaic(img, 3, 1, line_width=2)
    with pytest.raises(TypeError):
        imgrit.render_mosaic(img, [(1, 1)], 2)
    with pytest.raises(TypeError):
        imgrit.render_relief(img, [(1, 1)], 0.1)


def test_line_unit(img):
    layout = imgrit.VoronoiLayout((8, 12), [(2, 1), (2, 9), (6, 5)])
    assert layout.region_size == pytest.approx(np.sqrt(8 * 12 / 3))
    # 0.5 x region size (about 2.8 px) is drawn as 3 px
    by_region = imgrit.render_mosaic(img, layout, line_width=0.5, line_unit="region")
    assert by_region.tobytes() == imgrit.render_mosaic(img, layout, line_width=3).tobytes()
    widths = {0: 0.2, 1: 0.5}
    by_region = imgrit.render_mosaic(img, layout, line_width=widths, line_unit="region")
    expected = imgrit.render_mosaic(img, layout, line_width={0: 1, 1: 3})
    assert by_region.tobytes() == expected.tobytes()
    # the relief accepts pixels as well
    px = 0.3 * layout.region_size
    a = imgrit.render_relief(img, layout, line_width=px, line_unit="px")
    b = imgrit.render_relief(img, layout, line_width=0.3)
    assert a.tobytes() == b.tobytes()
    with pytest.raises(ValueError, match="line_unit"):
        imgrit.render_mosaic(img, layout, line_unit="pt")


def test_zero_line_width_draws_nothing(img):
    layout = imgrit.VoronoiLayout((8, 12), [(2, 1), (2, 9)])
    flat = imgrit.render_mosaic(img, layout, boundary=False)
    for unit in ("px", "region"):
        out = imgrit.render_mosaic(img, layout, line_width=0, line_unit=unit)
        assert out.tobytes() == flat.tobytes()


@pytest.mark.parametrize("sites", [[], [(0, 0)] * 2, [(8, 0)], [(1.5, 2)], [1, 2]])
def test_invalid_sites(sites):
    with pytest.raises(ValueError):
        imgrit.VoronoiLayout((8, 12), sites)


@pytest.mark.parametrize("render", [imgrit.render_mosaic, imgrit.render_relief])
def test_shape_mismatch(img, render):
    with pytest.raises(ValueError, match="shape"):
        render(img, imgrit.VoronoiLayout((12, 8), [(1, 1)]))
