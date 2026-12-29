"""Draw the README comparison using PyMOL, Pillow, CairoSVG and fontTools.

Run from the repository root. Both README figures use the same font files.
If you already have them, skip the download loop and pass --font-dir.

    curl -fsSLo 1enh.pdb https://files.rcsb.org/download/1ENH.pdb
    for style in BoldItalic Regular; do
        font=BalsamiqSans-$style.ttf
        curl -fsSLO "https://raw.githubusercontent.com/google/fonts/main/ofl/balsamiqsans/$font"
    done
    python docs/draw_overview.py 1enh.pdb docs/multi-vector.png

The ribbon and marker positions come from 1ENH chain A. Arrow directions and
heatmap colors are schematic. They do not encode measurements for 1ENH.
Lettering uses Balsamiq Sans (SIL Open Font License, Google Fonts).
"""

import argparse
import base64
from io import BytesIO
from math import atan2, degrees, hypot, radians, tan
from pathlib import Path
from tempfile import TemporaryDirectory

from cairosvg import svg2png
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from PIL import Image
from pymol2 import PyMOL

from figure_style import HEADING, HEADING_FONT, LABEL, NAVY, NOTE, PNG_WIDTH, SLATE, TEXT_FONT


SVG_WIDTH = 1600
# Each example has a PDB residue number, a shared marker/arrow color and a tip.
VECTORS = (
    (12, "#f24450", (49, -173)),
    (35, "#ffa20a", (148, -154)),
    (48, "#00b89b", (194, -96)),
    (30, "#096bea", (211, -31)),
    (54, "#8b36db", (183, 52)),
)
VIEW = (
    0.601371, 0.525850, 0.601527, -0.619931, 0.782051, -0.063891,
    -0.504022, -0.334483, 0.796293, 0, 0, -100.878029,
    -2.463482, 36.899185, 40.844894, 79.533005, 122.223053, 20,
)


def render_ribbon(cmd, pdb, output):
    cmd.load(str(pdb), "fold", state=1)
    cmd.remove("not (polymer.protein and chain A and alt ''+A)")
    if cmd.count_atoms("name CA") != 54:
        raise ValueError("Expected PDB 1ENH, chain A")
    cmd.bg_color("white")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.cartoon("oval", "ss H")
    cmd.set_color("ribbon_blue", [0.65, 0.802, 0.96])
    cmd.set_color("ink", [0.16, 0.303, 0.49])
    cmd.color("ribbon_blue")
    for name, value in {
        "orthoscopic": 1, "ray_opaque_background": 0, "max_threads": 4,
        "cartoon_round_helices": 1, "cartoon_loop_radius": 0.45,
        "cartoon_oval_width": 0.27, "cartoon_oval_length": 1.36,
        "cartoon_sampling": 23, "cartoon_oval_quality": 24,
        "cartoon_loop_quality": 20, "cartoon_smooth_loops": 1,
        "ray_trace_color": "ink", "ray_trace_mode": 1, "antialias": 1,
        "ray_trace_gain": 0.1, "ray_trace_slope_factor": 0.55,
        "ambient": 0.46, "direct": 0.45, "reflect": 0.41,
        "light_count": 3, "specular": 0.16, "shininess": 17,
        "ambient_occlusion_mode": 1, "ambient_occlusion_scale": 16,
        "fog_start": 0.42, "ray_trace_fog": 0.2, "ray_shadows": 1,
    }.items():
        cmd.set(name, value)
    size = 900
    cmd.viewport(size, size)
    cmd.set_view(VIEW)
    cmd.png(str(output), size, size, ray=1, quiet=1)
    with Image.open(output) as image:
        left, top, right, bottom = image.getbbox()
        if min(left, top, size - right, size - bottom) < 2:
            raise ValueError("Ribbon clipped by the camera")
        buffer = BytesIO()
        image.crop((left, top, right, bottom)).save(buffer, format="PNG")
        png = base64.b64encode(buffer.getvalue()).decode("ascii")

    # Project the five alpha carbons in the same orthographic view as the ribbon.
    width = 245
    scale = width / (right - left)
    height = (bottom - top) * scale
    x0, y0 = 146 - width / 2, 237 - height / 2
    pixels = size / (-2 * VIEW[11] * tan(radians(VIEW[17] / 2)))
    marks = []
    for resi, color, _ in VECTORS:
        xyz = cmd.get_atom_coords(f"name CA and resi {resi}")
        delta = [xyz[i] - VIEW[12 + i] for i in range(3)]
        x, y = [sum(delta[i] * VIEW[3 * i + j] for i in range(3)) for j in (0, 1)]
        cx = x0 + (size / 2 + pixels * x - left) * scale
        cy = y0 + (size / 2 - pixels * y - top) * scale
        marks.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="12.7" fill="{color}"/>')
    ribbon = (f'<image id="fold" x="{x0}" y="{y0}" width="{width}" height="{height}" '
              f'xlink:href="data:image/png;base64,{png}"/>')
    return ribbon, '<g stroke="#142742" stroke-width="2">' + "".join(marks) + "</g>"


def label(font, x, y, message, size, color=NAVY):
    """Outline labels so PNG and SVG keep the same handwriting on any device."""
    glyphs = font.getGlyphSet()
    cmap = font.getBestCmap()
    # Convert the shared PNG font size to this illustration's SVG coordinates.
    scale = (size * SVG_WIDTH / PNG_WIDTH) / font["head"].unitsPerEm
    width = 0
    paths = []
    for char in message:
        glyph = glyphs[cmap[ord(char)]]
        if not char.isspace():
            pen = SVGPathPen(glyphs)
            glyph.draw(pen)
            paths.append(f'<path transform="translate({width} 0)" d="{pen.getCommands()}"/>')
        width += glyph.width
    transform = f"translate({x - width * scale / 2:.2f} {y}) scale({scale} {-scale})"
    return f'<g transform="{transform}" fill="{color}"><title>{message}</title>{"".join(paths)}</g>'


def arrow(color, tip):
    dx, dy = tip
    angle = degrees(atan2(dy, dx))
    length = hypot(dx, dy)
    return f"""<path transform="rotate({angle:.2f})" fill="{color}" stroke="{color}"
        stroke-width="1.5" stroke-linejoin="round"
        d="M0 -5.4 L{length-30} -5.5 L{length-33} -15 L{length} 0
           L{length-33} 15 L{length-30} 5.5 L0 5.4Z"/>"""


def scores(multi):
    """Compare one global score with a small example of an m-by-n score map."""
    palette = ("#e8eef7", "#bed6ee", "#85b5e4", "#ffdbc6", "#ff9f76", "#ed5d51", "#c13248")
    levels = (
        (1, 0, 3, 5, 2),
        (3, 6, 4, 0, 1),
        (4, 3, 1, 2, 0),
        (2, 0, 1, 4, 6),
        (1, 3, 5, 3, 1),
    ) if multi else ((5,),)
    width = 126 if multi else 60
    pitch = width / len(levels)
    side = pitch - 2.6
    cells = []
    for i, row in enumerate(levels):
        for j, level in enumerate(row):
            x = (j + 0.5) * pitch - width / 2
            y = (i + 0.5) * pitch - width / 2
            cells.append(f'<rect x="{x-side/2:.1f}" y="{y-side/2:.1f}" width="{side}" '
                         f'height="{side}" rx="2.6" fill="{palette[level]}"/>')
    r = 68 if multi else 38
    return f"""<g transform="translate(695 233)">
        {''.join(cells)}
        <path d="M{-r+7} {-r} h-7 v{2*r} h7 M{r-7} {-r} h7 v{2*r} h-7"
              fill="none" stroke="#61728c" stroke-width="2.5" stroke-linejoin="round"/>
      </g>"""


def panel(multi, marks, bold, regular):
    if multi:
        title, caption, shape = "ColBERT-PPI", "One vector per residue", "m × n"
        underline = '<path d="M292 73 Q380 71 510 73" stroke="#00b899" stroke-width="4"/>'
        arrows = "".join(arrow(color, tip) for _, color, tip in VECTORS)
    else:
        title, caption, shape = "Single-vector", "One vector per protein", "1 × 1"
        underline = marks = ""
        arrows = arrow(NAVY, (171, -164))
    return f"""<g transform="translate({800 if multi else 0} 0)">
      {label(bold, 400, 56, title, HEADING)}
      {underline}
      <use xlink:href="#fold"/>
      {marks}
      <path d="M286 221 l15 16 -15 16 M589 221 l15 16 -15 16" stroke="#8d98a5"
            stroke-width="6.5" stroke-linejoin="round" fill="none"/>
      <g transform="translate(352 292)">
        <path d="M-32 0 Q87 -1 215 .5 M0 60 Q1 -70 0 -178" fill="none"
              stroke="#83919e" stroke-width="3"/>
        {arrows}
        <circle r="8" fill="#0c1729"/>
      </g>
      {scores(multi)}
      {label(regular, 695, 335, shape, NOTE, SLATE)}
      {label(regular, 400, 410, caption, LABEL)}
    </g>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", type=Path, help="Local copy of PDB 1ENH")
    parser.add_argument("output", type=Path, help="Destination PNG or SVG file")
    parser.add_argument("--font-dir", type=Path, default=Path("."), help="Balsamiq Sans TTF directory")
    args = parser.parse_args()
    if args.output.suffix not in {".png", ".svg"}:
        parser.error("Choose a .png or .svg output")
    bold = TTFont(args.font_dir / HEADING_FONT)
    regular = TTFont(args.font_dir / TEXT_FONT)
    with TemporaryDirectory() as tmp, PyMOL() as session:
        ribbon, marks = render_ribbon(session.cmd, args.pdb, Path(tmp) / "ribbon.png")
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
        width="{SVG_WIDTH}" height="464" viewBox="0 0 {SVG_WIDTH} 464" role="img" aria-labelledby="title desc">
      <title id="title">Single-vector retrieval and ColBERT-PPI</title>
      <desc id="desc">One vector per protein gives one comparison. ColBERT-PPI compares
        residue vectors in an m by n matrix. Five example vectors are shown.</desc>
      <defs>{ribbon}</defs>
      <rect width="{SVG_WIDTH}" height="464" fill="white"/>
      <g stroke-linecap="round">
        <path d="M800 24 Q798 155 800 442" stroke="#b5c1cc" stroke-width="3"
              stroke-dasharray="8 12" fill="none"/>
        {panel(False, marks, bold, regular)}
        {panel(True, marks, bold, regular)}
      </g>
    </svg>"""
    if args.output.suffix == ".svg":
        args.output.write_text(svg, encoding="utf-8")
    else:
        svg2png(bytestring=svg.encode("utf-8"), write_to=str(args.output), output_width=PNG_WIDTH)


if __name__ == "__main__":
    main()
