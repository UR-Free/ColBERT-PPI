"""Draw the README illustration with PyMOL 2.5, Pillow and CairoSVG.

    curl -fsSLo 1mbn.pdb https://files.rcsb.org/download/1MBN.pdb
    python docs/draw_overview.py 1mbn.pdb docs/multi-vector.png

The projected residue positions come from chain A. Arrow angles are schematic.
"""

import argparse
import base64
from io import BytesIO
from math import radians, tan
from pathlib import Path
from tempfile import TemporaryDirectory

from cairosvg import svg2png
from PIL import Image
from pymol2 import PyMOL


# One color per example residue, shared by its marker and its vector.
RESIDUES = [
    (35, "#e25154", -101, 0.84),
    (102, "#e79409", -62, 0.94),
    (136, "#009886", -32, 1.00),
    (125, "#1675d0", -6, 1.05),
    (117, "#8557ce", 22, 0.89),
]
# PyMOL orthographic camera for the 1MBN coordinate frame.
VIEW = (
    -0.771267, -0.561963, 0.298906, -0.337453, -0.037168, -0.940608,
    0.539697, -0.826327, -0.160970, 0, 0, -143,
    13.715683, 20.475811, 8.250330, 115.2, 170.8, 20,
)


def render_protein(cmd, pdb, output):
    cmd.load(str(pdb), "myoglobin", state=1)
    cmd.remove("not (polymer.protein and chain A and alt ''+A)")
    if cmd.count_atoms("name CA") != 153:
        raise ValueError("Expected 153 residues in PDB 1MBN chain A")
    cmd.hide("everything")
    cmd.show("cartoon")
    cmd.cartoon("oval", "ss H")
    cmd.set_color("ribbon_blue", [0.59, 0.74, 0.89])
    cmd.set_color("outline", [0.16, 0.29, 0.43])
    cmd.color("ribbon_blue")
    for name, value in {
        "orthoscopic": 1, "ray_opaque_background": 0, "max_threads": 4,
        "cartoon_round_helices": 1, "cartoon_loop_radius": 0.46,
        "cartoon_oval_width": 0.34, "cartoon_oval_length": 1.49,
        "cartoon_sampling": 20, "cartoon_oval_quality": 24,
        "cartoon_smooth_loops": 1, "antialias": 1, "ray_shadows": 1,
        "ray_trace_color": "outline", "ray_trace_mode": 1,
        "ray_trace_gain": 0.05, "ray_trace_slope_factor": 0.5,
        "ambient": 0.46, "direct": 0.45, "reflect": 0.45,
        "light_count": 3, "specular": 0.11, "shininess": 20,
        "ambient_occlusion_mode": 1, "ambient_occlusion_scale": 10,
        "fog_start": 0.37, "ray_trace_fog": 0.28,
    }.items():
        cmd.set(name, value)
    cmd.bg_color("white")
    size = 960
    cmd.viewport(size, size)
    cmd.set_view(VIEW)
    cmd.png(str(output), size, size, ray=1, quiet=1)
    with Image.open(output) as image:
        left, top, right, bottom = image.getbbox()
        if min(left, top, size - right, size - bottom) < 2:
            raise ValueError("Protein clipped by the camera")
        buffer = BytesIO()
        image.crop((left, top, right, bottom)).save(buffer, format="PNG")
        png = base64.b64encode(buffer.getvalue()).decode("ascii")

    # Orthographic projection, accounting for the crop and the SVG's y direction.
    scale = min(319 / (right - left), 261 / (bottom - top))
    width, height = (right - left) * scale, (bottom - top) * scale
    x0, y0 = 600 - width / 2, 152 - height / 2
    pixels = size / (-2 * VIEW[11] * tan(radians(VIEW[17] / 2)))
    marks = []
    for resi, color, _, _ in RESIDUES:
        point = cmd.get_atom_coords(f"name CA and resi {resi}")
        delta = [point[i] - VIEW[12 + i] for i in range(3)]
        x, y = [sum(delta[i] * VIEW[3 * i + j] for i in range(3)) for j in (0, 1)]
        cx = x0 + (size / 2 + pixels * x - left) * scale
        cy = y0 + (size / 2 - pixels * y - top) * scale
        marks.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="13.5" fill="{color}"/>')
    return f"""<image x="{x0:.2f}" y="{y0:.2f}" width="{width:.2f}" height="{height:.2f}"
      xlink:href="data:image/png;base64,{png}"/>
    <g stroke="white" stroke-width="3.5">{''.join(marks)}</g>"""


def diagram(protein):
    vectors = "".join(
        f'<use xlink:href="#vector" fill="{color}" transform="rotate({angle}) scale({length} 1)"/>'
        for _, color, angle, length in RESIDUES
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
     width="1200" height="408" viewBox="0 0 1200 408" role="img" aria-labelledby="title desc">
  <title id="title">Single-vector and multi-vector representations of myoglobin</title>
  <desc id="desc">ColBERT-PPI keeps a vector for each of 153 residues. Five are shown in color.</desc>
  <defs>
    <path id="axes" d="M-64 0H211 M0 74V-169" stroke="#c3d0de" stroke-width="3.2" stroke-linecap="round"/>
    <path id="vector" d="M0 -5H162L158 -16L197 0L158 16L162 5H0Z"/>
    <path id="connector" d="M0 0H58M45 -13L59 0L45 13" fill="none" stroke="#8195aa"
          stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
  </defs>
  <rect width="1200" height="408" rx="26" fill="#fbfcfe"/>
  <g transform="translate(118 201)">
    <use xlink:href="#axes"/>
    <use xlink:href="#vector" fill="#324d70" transform="rotate(-38) scale(1.08 1)"/>
    <circle r="9.5" fill="#162a43"/>
  </g>
  <use xlink:href="#connector" transform="translate(411 148) scale(-1 1)"/>
  {protein}
  <use xlink:href="#connector" transform="translate(789 148)"/>
  <g transform="translate(950 201)">
    <use xlink:href="#axes"/>
    {vectors}
    <circle r="9.5" fill="#162a43"/>
  </g>
  <g font-family="Arial, Helvetica, sans-serif" text-anchor="middle">
    <g fill="#182d47" font-size="38" font-weight="bold">
      <text x="184" y="333">1 vector</text>
      <text x="600" y="333">153 residues</text>
      <text x="1022" y="333" fill="#007969">153 vectors</text>
    </g>
    <g fill="#455d76" font-size="27">
      <text x="184" y="374">Single-vector model</text>
      <text x="600" y="374">Myoglobin (1MBN)</text>
      <text x="1022" y="374">ColBERT-PPI</text>
    </g>
  </g>
</svg>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", type=Path, help="Local copy of PDB 1MBN")
    parser.add_argument("output", type=Path, help="Destination PNG or SVG file")
    args = parser.parse_args()
    if args.output.suffix not in {".png", ".svg"}:
        parser.error("Choose a .png or .svg output")
    with TemporaryDirectory() as tmp, PyMOL() as session:
        protein = render_protein(session.cmd, args.pdb, Path(tmp) / "ribbon.png")
    svg = diagram(protein)
    if args.output.suffix == ".svg":
        args.output.write_text(svg, encoding="utf-8")
    else:
        svg2png(bytestring=svg.encode("utf-8"), write_to=str(args.output), scale=2)


if __name__ == "__main__":
    main()
