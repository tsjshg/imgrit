# README

This is a tiny image processing library to convert your images to Voronoi mosaic, Voronoi relief, stained glass, or Warhol effect images. We used k-means clustering algorithms to determine the position of Voronoi sites and pixel groups of Warhol effect.

# How to use

`pip install imgrit`

The library depends on [Pillow](https://pypi.org/project/pillow/), [NumPy](https://pypi.org/project/numpy/), and [SciPy](https://pypi.org/project/scipy/).

If you have [scikit-learn](https://scikit-learn.org/stable/), the library uses the faster k-means. You can install it together with `pip install "imgrit[sklearn]"`.

The following is the input image.

<img width="50%" src="https://github.com/tsjshg/imgrit/blob/main/images/original.jpg?raw=true">

```python
from PIL import Image
import imgrit

my_image = Image.open("../images/original.jpg")
voronoi_mosaic = imgrit.voronoi_mosaic(my_image, 250)
voronoi_mosaic.save("voronoi-mosaic.png")
```

<img width="50%" src="https://github.com/tsjshg/imgrit/blob/main/images/voronoi-mosaic.png?raw=true">

Options after the number of regions are keyword-only, for example `imgrit.voronoi_mosaic(my_image, 250, line_width=2, mode="color")`. Passing them positionally still works but emits a `DeprecationWarning`.

| Argument | Default | Description |
|---|---|---|
| `line_width` | `1` | Width of the boundary lines. A dict like `{0: 1, 1: 3, 2: 6}` changes the width with the color difference between neighboring regions. |
| `line_unit` | `"px"` | Unit of `line_width`: `"px"` for pixels, or `"region"` for a ratio of the typical region size (see below). |
| `mode` | `"L"` | Features used by k-means to place the sites: `"L"` uses the gray scale intensity, `"color"` uses the RGB values. The output is colored in both cases. |
| `random` | `False` | Use randomly selected sites instead of k-means. |
| `verbose` | `False` | Also return the mean per-pixel sum of absolute RGB differences from the input, measured before drawing the lines. |

```
warhol_effect = imgrit.warhol_effect(my_image, 10)
warhol_effect.save("warhol-effect.png")
```

<img width="50%" src="https://github.com/tsjshg/imgrit/blob/main/images/warhol-effect.png?raw=true">

## Voronoi relief

`voronoi_relief` renders each Voronoi region as smooth, slightly raised paint. The regions are separated by recessed gray lines, and the whole image is lit from the upper left.

```python
voronoi_relief = imgrit.voronoi_relief(my_image, 250)
voronoi_relief.save("voronoi-relief.jpg")
```

<img width="50%" src="https://github.com/tsjshg/imgrit/blob/main/images/voronoi-relief.jpg?raw=true">

You can adjust the look with the following keyword arguments. Sizes are relative to the typical region size, which is the square root of the number of pixels divided by the number of regions. So the look stays similar for any number of regions. `mode` and `random` are the same as `voronoi_mosaic`.

| Argument | Default | Description |
|---|---|---|
| `line_width` | `0.11` | Width of the boundary lines. `0` removes the lines. |
| `line_unit` | `"region"` | Unit of `line_width`: `"region"` for a ratio of the typical region size, or `"px"` for pixels. |
| `line_color` | `(115, 115, 115)` | Color of the lines as `(R, G, B)`. An `int` gives a gray level. |
| `height` | `0.04` | Height of the raised regions. `0` makes them flat. |
| `groove` | `0.04` | Depth of the grooves under the lines. |
| `gloss` | `0.12` | Strength of the specular highlights. |

For example, the following makes darker lines and flatter regions.

```python
imgrit.voronoi_relief(my_image, 250, line_color=40, height=0.02)
```

The relief is computed as a height map. For each pixel, the library computes the exact distance to the boundary of its Voronoi region. The height rises from the boundary and becomes flat inside the region, and the lines sit in U-shaped grooves. The image is then shaded with diffuse and specular lighting based on the slope of the height map.

## Stained glass

Each pane takes its base color from one Voronoi site. The renderer adds
variations in glass thickness, transmitted light and dark lead lines.

```python
from PIL import Image
import imgrit

img = Image.open("images/original.jpg")
glass = imgrit.stained_glass(
    img, 350, mode="color", preserve=0.8, frame="venezia", frame_colors="auto"
)
glass.save("stained-glass.png")
```

<img width="50%" alt="Stained glass with a Venezia frame" src="https://github.com/tsjshg/imgrit/blob/main/images/stained-glass.jpg?raw=true">

Run this example from the repository root. Site placement can vary between
runs. To reuse sites, call `imgrit.render_stained_glass(img, layout, ...)`
with a layout or a list of `(row, column)` pairs.

| Option | Default | Description |
|---|---|---|
| `num_regions` | `250` | Number of sites for `stained_glass`. Placement accepts the same `mode` and `random` options as `voronoi_mosaic`. |
| `preserve` | `0.8` | Fraction of source RGB mixed into the Siena palette before lighting. Use 0 for Siena colors or 1 for source colors. |
| `frame` | `None` | Optional `"siena"`, `"gothic"`, `"venezia"`, `"geometric"` or `"simple"` border. Frames extend the canvas without covering the panel. |
| `frame_colors` | `"auto"` | Extract colors from the input image or use `"traditional"` for gold, blue, red and ivory. |
| `line_width`, `line_unit` | `0.072`, `"region"` | Lead width relative to typical region size, or use `"px"` for pixels. Zero removes the lead. |
| `texture`, `backlight` | `0.55`, `0.8` | Texture and transmitted light strengths, each from 0 to 1. |
| `painted` | `False` | Set to `True` to blend in image detail and draw contours within panes. |
| `seed` | `0` | Controls glass texture only. |

## Reuse a Voronoi layout

Placing the sites with k-means takes most of the time. You can place them once and render several styles with identical region boundaries.

```python
sites = imgrit.find_sites(my_image, 250)
layout = imgrit.VoronoiLayout((my_image.height, my_image.width), sites)

mosaic = imgrit.render_mosaic(my_image, layout, line_width=2)
relief = imgrit.render_relief(my_image, layout, gloss=0.2)
flat = imgrit.render_mosaic(my_image, layout, boundary=False)
```

- `find_sites(img, num_regions=20, *, mode="L", random=False)` returns a list of `(row, column)` sites placed in the same way as `voronoi_mosaic`.
- `VoronoiLayout((height, width), sites)` keeps the region of each pixel, the boundary lines and the distance to the boundary. Each is computed when first needed and kept while the object is in use.
- `render_mosaic(img, layout, *, line_width=1, line_unit="px", boundary=True, with_sites=False, verbose=False)` and `render_relief(img, layout, *, line_width=0.11, line_unit="region", ...)` take the same options as `voronoi_mosaic` and `voronoi_relief`. All options are keyword-only.

The colors come from the image passed to each renderer, so a layout can be reused with another image of the same size. The renderers also accept a list of distinct integer `(row, column)` sites in place of a layout, for example `imgrit.render_mosaic(my_image, sites)`.

To use the same line width for both styles, give the same unit. For example, `line_width=0.05, line_unit="region"` draws lines at 5% of the typical region size, and `line_width=3, line_unit="px"` draws 3-pixel lines.

`KMeansImage.voronoi_img` in `imgrit.imgrit` is deprecated. Use `find_sites` and `render_mosaic` instead.

## Performance

Rough execution times by image size. `voronoi_mosaic` fits k-means on a random subsample of pixels (200 pixels per region, at least 10,000 pixels), so the number of regions has little effect on the time up to a few hundred regions. For large images, most of the time is spent on pixel-wise processing, which grows with the number of pixels.

With scikit-learn (`pip install "imgrit[sklearn]"`):

| Image size | `voronoi_mosaic`<br>20 regions (default) | `voronoi_mosaic`<br>250 regions | `voronoi_mosaic`<br>1000 regions | `warhol_effect`<br>5 colors (default) | `warhol_effect`<br>10 colors |
|---|---|---|---|---|---|
| 0.5 MP (800×600) | 0.2 s | 0.6 s | 5.3 s | 0.4 s | 0.3 s |
| 1.9 MP (1600×1200) | 1.0 s | 1.4 s | 5.2 s | 1.6 s | 1.5 s |
| 7.7 MP (3200×2400) | 4.0 s | 4.6 s | 9.3 s | 5.5 s | 5.8 s |
| 12.2 MP (4032×3024) | 6.2 s | 7.2 s | 12 s | 9.0 s | 10 s |

Without scikit-learn (SciPy's k-means is used):

| Image size | `voronoi_mosaic`<br>20 regions (default) | `voronoi_mosaic`<br>250 regions | `voronoi_mosaic`<br>1000 regions | `warhol_effect`<br>5 colors (default) | `warhol_effect`<br>10 colors |
|---|---|---|---|---|---|
| 0.5 MP (800×600) | 0.2 s | 2.5 s | 146 s | 0.4 s | 0.5 s |
| 1.9 MP (1600×1200) | 0.9 s | 3.3 s | 146 s | 1.6 s | 1.9 s |
| 7.7 MP (3200×2400) | 3.6 s | 6.5 s | 151 s | 6.7 s | 8.2 s |
| 12.2 MP (4032×3024) | 6.0 s | 9.3 s | 158 s | 11 s | 13 s |

SciPy's k-means becomes very slow with many regions, so installing scikit-learn is recommended if you use more than a few hundred regions.

`voronoi_relief` places the regions in the same way as `voronoi_mosaic`:

| Image size | 20 regions (default)<br>with scikit-learn | 250 regions<br>with scikit-learn | 1000 regions<br>with scikit-learn | 20 regions (default)<br>without scikit-learn | 250 regions<br>without scikit-learn | 1000 regions<br>without scikit-learn |
|---|---|---|---|---|---|---|
| 0.5 MP (800×600) | 0.5 s | 0.8 s | 5.1 s | 0.4 s | 2.7 s | 144 s |
| 1.9 MP (1600×1200) | 1.8 s | 2.2 s | 7.0 s | 1.6 s | 4.2 s | 149 s |
| 7.7 MP (3200×2400) | 7.2 s | 8.2 s | 13 s | 6.5 s | 9.8 s | 155 s |
| 12.2 MP (4032×3024) | 12 s | 13 s | 19 s | 12 s | 15 s | 166 s |

Peak memory usage for a 12 MP image was 2 to 2.7 GB for any of the functions.

To make both a mosaic and a relief from the same image, [reusing the layout](#reuse-a-voronoi-layout) places the sites only once. For a 12 MP image with 250 regions, it took 12 s instead of 19 s for calling `voronoi_mosaic` and `voronoi_relief` separately (peak memory about 3.2 GB in both cases).

Measurement environment: Mac mini (Apple M4, 10 cores, 24 GB memory), macOS 15.8, Python 3.14.7, NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0, scikit-learn 1.10.0. Each value is a single run on `images/original.jpg` resized to the given size. Times vary with your machine and the input image, so please use them as a rough guide.


## OpenSea

If you'd like to see more images, please visit [Asakura Gallery Digital](https://opensea.io/collection/asakura) at OpenSea.

## Citations

[A novel method for Voronoi mosaic effect using k-means clustering](https://jxiv.jst.go.jp/index.php/jxiv/preprint/view/5152/) 
