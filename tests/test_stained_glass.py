import numpy as np
import pytest
from PIL import Image

import imgrit


@pytest.fixture
def image():
    arr = np.random.default_rng(42).integers(256, size=(100, 140, 3), dtype=np.uint8)
    return Image.fromarray(arr)


SITES = [(12, 10), (20, 100), (85, 60)]


def test_defaults_and_source_mix(image):
    layout = imgrit.VoronoiLayout((100, 140), SITES)

    def render(**options):
        return imgrit.render_stained_glass(image, layout, **options).tobytes()

    assert render() == render(preserve=0.8, painted=False, frame=None)
    assert len({render(), render(preserve=0), render(preserve=1)}) == 3
    assert render(seed=7) == render(seed=7) != render()


def test_site_color_and_painted_detail():
    img = Image.new("RGB", (41, 21), "red")
    changed = img.copy()
    changed.paste("blue", (8, 0, 23, 21))

    def render(source, **options):
        return imgrit.render_stained_glass(
            source, [(10, 4), (10, 26)], preserve=1, **options
        )

    assert render(img).tobytes() == render(changed).tobytes()
    assert (
        render(img, painted=True).tobytes() != render(changed, painted=True).tobytes()
    )
    pixel = render(img, texture=0, backlight=0, line_width=0).getpixel((4, 10))
    assert pixel == (188, 4, 4)


@pytest.mark.parametrize("style", ["siena", "gothic", "venezia", "geometric", "simple"])
def test_frames_leave_panel_intact(image, style):
    panel = imgrit.render_stained_glass(image, SITES)
    assert panel.size == image.size
    border = 2 if style == "simple" else 7
    results = []
    for palette in ["auto", "traditional"]:
        result = imgrit.render_stained_glass(
            image, SITES, frame=style, frame_colors=palette
        )
        assert result.size == (140 + 2 * border, 100 + 2 * border)
        center = result.crop((border, border, border + 140, border + 100))
        assert center.tobytes() == panel.tobytes()
        results.append(result.tobytes())
    assert results[0] != results[1]


def test_auto_colors_follow_input_not_just_sites():
    a = Image.new("RGB", (120, 160), "blue")
    b = Image.new("RGB", a.size, "red")
    for img in [a, b]:
        img.putpixel((0, 0), (255, 255, 255))

    def render(img, **kwargs):
        return imgrit.render_stained_glass(
            img, [(0, 0)], frame="Venezia", **kwargs
        ).tobytes()

    assert render(a) != render(b)
    assert render(a, frame_colors="traditional") == render(
        b, frame_colors="traditional"
    )


def test_lead_and_units():
    img = Image.new("RGB", (41, 21), "white")
    layout = imgrit.VoronoiLayout((21, 41), [(10, 5), (10, 35)])
    glass = imgrit.render_stained_glass(img, layout, line_width=4, line_unit="px")
    assert max(glass.getpixel((20, 10))) < 50
    assert min(glass.getpixel((5, 10))) > 150
    relative = imgrit.render_stained_glass(
        img, layout, line_width=4 / layout.region_size
    )
    assert relative.tobytes() == glass.tobytes()


@pytest.mark.parametrize("size", [(1, 1), (1, 21), (32, 1), (50, 36)])
def test_placement_from_file(size, tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", size, 110).save(path)
    glass = imgrit.stained_glass(str(path), min(3, size[0] * size[1]), mode="color")
    assert glass.size == size
    assert glass.mode == "RGB"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"line_width": -1},
        {"line_unit": "m"},
        {"texture": 2},
        {"backlight": -1},
        {"preserve": -0.1},
        {"preserve": 1.1},
        {"preserve": np.nan},
        {"frame": "missing"},
        {"frame_colors": "bad"},
    ],
)
def test_options(image, kwargs):
    with pytest.raises(ValueError):
        imgrit.render_stained_glass(image, SITES, **kwargs)
