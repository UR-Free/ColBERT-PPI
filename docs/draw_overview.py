"""Draw the README overview with PyMOL, Pillow and CairoSVG.

    curl -fsSLo 3k1i.pdb https://files.rcsb.org/download/3K1I.pdb
    python docs/draw_overview.py 3k1i.pdb docs/multi-vector.png

The ribbon shows PDB 3K1I chains D and A in their deposited coordinate frame.
Both vector diagrams are conceptual. Arrow geometry and tile colors illustrate
the comparison, not model outputs or observed contacts for this structure.
"""

import argparse
import base64
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from cairosvg import svg2png
from PIL import Image, ImageColor
from pymol2 import PyMOL


# Orthographic view of the complex. Both chains share the same camera.
VIEW = (
    -0.761538, -0.620908, -0.185832, -0.644195, 0.693634, 0.322312,
    -0.071227, 0.365165, -0.928214, 0, 0, -234.26741,
    -13.415144, 19.379341, 25.830992, 184.698212, 283.836609, 20,
)

# Illustrative comparisons. Row i and column j meet at one score tile.
GLOBAL = [[7]]
LOCAL = [
    [2, 3, 5, 7, 3],
    [2, 9, 5, 2, 4],
    [7, 6, 3, 2, 6],
    [2, 2, 4, 5, 9],
    [3, 4, 8, 6, 4],
]
HEAT = ("#729bd1", "#98b9dd", "#bbd1e9", "#d5e1ee", "#e9ebef",
        "#f6e3df", "#ffc1a5", "#fa8966", "#eb5443", "#ca2948")

# The two upright planes and the heatmap share the same projected axes.
SLOPE = 0.61
WIDTH = 120
TOP = 148


def render_pair(cmd, pdb, output):
    cmd.load(str(pdb), "pair", state=1)
    cmd.remove("not (polymer.protein and chain A+D and alt ''+A)")
    if set(cmd.get_chains()) != {"A", "D"}:
        raise ValueError("Expected chains A and D of PDB 3K1I")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.cartoon("oval", "ss H")
    cmd.set_color("ribbon_edge", [0.125, 0.224, 0.337])
    cmd.set_color("protein_teal", [0.271, 0.733, 0.737])
    cmd.set_color("partner_orange", [0.961, 0.627, 0.361])
    cmd.color("protein_teal", "chain D")
    cmd.color("partner_orange", "chain A")
    for name, value in {
        "orthoscopic": 1, "ray_opaque_background": 0, "max_threads": 4,
        "cartoon_round_helices": 1, "cartoon_loop_radius": 0.50,
        "cartoon_oval_width": 0.39, "cartoon_oval_length": 1.52,
        "cartoon_sampling": 20, "cartoon_oval_quality": 24,
        "cartoon_flat_sheets": 1, "two_sided_lighting": 1,
        "cartoon_smooth_loops": 1, "antialias": 1, "ray_shadows": 1,
        "ray_trace_color": "ribbon_edge", "ray_trace_mode": 1,
        "ray_trace_gain": 0.05, "ray_trace_slope_factor": 0.5,
        "ambient": 0.48, "direct": 0.43, "reflect": 0.44,
        "light_count": 3, "specular": 0.11, "shininess": 20,
        "ambient_occlusion_mode": 1, "ambient_occlusion_scale": 9,
        "fog_start": 0.37, "ray_trace_fog": 0.28,
    }.items():
        cmd.set(name, value)
    cmd.bg_color("white")
    size = 940
    cmd.viewport(size, size)
    cmd.set_view(VIEW)
    cmd.png(str(output), size, size, ray=1, quiet=1)
    with Image.open(output) as image:
        left, top, right, bottom = image.getbbox()
        if min(left, top, size - right, size - bottom) < 2:
            raise ValueError("Complex clipped by the camera")
        buffer = BytesIO()
        image.crop((left, top, right, bottom)).save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")


def tint(color, amount):
    target = 255 if amount > 0 else 0
    rgb = ImageColor.getrgb(color)
    return "#" + "".join(f"{round(v + (target - v) * abs(amount)):02x}" for v in rgb)


def gradient(name, stops):
    body = "".join(
        f'<stop offset="{offset}" stop-color="{color}" stop-opacity="{opacity}"/>'
        for offset, color, opacity in stops
    )
    return f'<linearGradient id="{name}" x2="0" y2="1">{body}</linearGradient>'


def vector_plane(side, count):
    """Place a vector at the midpoint of each heatmap row or column."""
    if side < 0:
        color, edge = "#078c90", "#63c4c5"
        lengths, angles = (82, 67, 90, 76, 86), (-2, 3, -2, -1, 3)
    else:
        color, edge = "#ee742c", "#f6b27e"
        lengths, angles = (73, 91, 81, 65, 88), (3, -1, 2, -2, 3)
    if count == 1:
        lengths, angles = (86,), (-5 * side,)
    step = WIDTH / count
    half, tip, stem = (14, 26, 5) if count == 1 else (8.3, 18.5, 3.2)
    transform = f"matrix({side} {SLOPE} {-side * .21} 1 {side * 6} -8)"
    parts = [
        f'<g transform="{transform}">',
        f'<rect y="-110" width="{WIDTH}" height="110" rx="5" stroke="{edge}" '
        f'stroke-opacity=".67" stroke-width="1.12" fill="url(#plane{side})"/>',
    ]
    for i in range(1, count):
        parts.append(f'<path d="M{i * step} -106V-4" stroke="{tint(edge, .39)}" stroke-width=".88"/>')
    for i, (length, angle) in enumerate(zip(lengths, angles)):
        neck = tip - length - 2.3
        parts.append(f"""
          <g transform="translate({(i + .5) * step} -12) rotate({angle})">
            <path d="M0 {-length} l{half} {tip} L{stem} {neck} V0 H{-stem}
                     V{neck} l{stem - half} 2.3 Z" fill="url(#shaft{side})"/>
            <circle r="{stem + 1.45}" fill="{tint(color, .28)}"/>
          </g>""")
    return "".join(parts) + "</g>"


def comparison(cx, values):
    n = len(values)
    pitch = WIDTH / n
    gap = 0 if n == 1 else .95
    r = pitch - gap
    h = r * SLOPE
    parts = [f'<g transform="translate({cx} {TOP})">', vector_plane(-1, n), vector_plane(1, n)]
    for i in range(10):
        w = WIDTH + i * .63
        parts.append(f'<path d="M0 {7 + i * .6} l{w} {w * SLOPE} l{-w} {w * SLOPE} '
                     f'l{-w} {-w * SLOPE}Z" fill="#1b2b4c" opacity=".012"/>')
    # Paint tiles from back to front, with a shallow bevel on each visible edge.
    for i, row in enumerate(values):
        for j, level in enumerate(row):
            x = (j - i) * pitch
            y = ((j + i) * pitch + gap) * SLOPE
            color = HEAT[level]
            parts.append(f"""
              <g transform="translate({x} {y})">
                <path d="M{-r} {h} l{r} {h} v8.5 l{-r} {-h}Z" fill="{tint(color, -.13)}"/>
                <path d="M{r} {h} l{-r} {h} v8.5 l{r} {-h}Z" fill="{tint(color, -.23)}"/>
                <path d="M0 0 L{r} {h} L0 {2*h} L{-r} {h}Z" fill="url(#heat{level})"
                      stroke="white" stroke-linejoin="round"/>
              </g>""")
    return "".join(parts) + "</g>"


def diagram(pair):
    gradients = []
    for side, color in [(-1, "#078c90"), (1, "#ee742c")]:
        gradients.append(gradient(f"plane{side}", [
            (0, tint(color, .19), .12), (.7, color, .05), (1, color, .15)]))
        gradients.append(gradient(f"shaft{side}", [
            (0, tint(color, -.22), 1), (.46, color, 1), (1, tint(color, .32), 1)]))
    for i, color in enumerate(HEAT):
        gradients.append(gradient(f"heat{i}", [(0, tint(color, .12), 1), (1, color, 1)]))
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="1200" height="450" viewBox="0 0 1200 450" role="img" aria-labelledby="title desc">
  <title id="title">Single-vector and multi-vector partner matching</title>
  <desc id="desc">A protein and its partner shown with one vector each or with five
    illustrative vectors each. Each heatmap cell compares two vectors.</desc>
  <defs>{''.join(gradients)}</defs>
  <rect width="1200" height="450" rx="26" fill="#fbfcfe"/>
  {comparison(194, GLOBAL)}
  <image x="422" y="47" width="356" height="260" xlink:href="data:image/png;base64,{pair}"/>
  {comparison(1006, LOCAL)}
  <g font-family="Arial, Helvetica, sans-serif" text-anchor="middle">
    <g fill="#122942" font-size="36" font-weight="bold">
      <text x="194" y="371">Single-vector</text>
      <text x="600" y="371">Interacting pair</text>
      <text x="1006" y="371">Multi-vector</text>
    </g>
    <g fill="#495d78" font-size="26">
      <text x="194" y="414">One global score</text>
      <text x="1006" y="414">Residue-pair scores</text>
      <circle cx="482" cy="405" r="8" fill="#007e82"/>
      <text x="501" y="414" fill="#007e82" font-weight="bold" text-anchor="start">Protein</text>
      <circle cx="613" cy="405" r="8" fill="#ef8338"/>
      <text x="633" y="414" fill="#ca5815" font-weight="bold" text-anchor="start">Partner</text>
    </g>
  </g>
</svg>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", type=Path, help="Local copy of PDB 3K1I")
    parser.add_argument("output", type=Path, help="Destination PNG or SVG file")
    args = parser.parse_args()
    if args.output.suffix not in {".png", ".svg"}:
        parser.error("Choose a .png or .svg output")
    with TemporaryDirectory() as tmp, PyMOL() as session:
        pair = render_pair(session.cmd, args.pdb, Path(tmp) / "ribbon.png")
    svg = diagram(pair)
    if args.output.suffix == ".svg":
        args.output.write_text(svg, encoding="utf-8")
    else:
        svg2png(bytestring=svg.encode("utf-8"), write_to=str(args.output), scale=2)


if __name__ == "__main__":
    main()
