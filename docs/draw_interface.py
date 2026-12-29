"""Render the README interface example with PyMOL, Pillow and Liberation Sans.

    curl -fsSLo 8JWJ.pdb https://files.rcsb.org/download/8JWJ.pdb
    python docs/draw_interface.py 8JWJ.pdb docs/interface.png

8jwj-chain-b.csv contains the 8jwj rows (pair_index 105) from the released
benchmark file source_data/Fig3_panel_c_P62837_residue_tracks.csv. Positions
1–147 map directly to P62837 in 8JWJ chain B. The reference labels are those
of the benchmark. Both surfaces use the same coordinates, camera and scale.
"""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageColor, ImageDraw, ImageFont
from pymol2 import PyMOL


COMPLEX_VIEW = (
    -0.498802, 0.809633, -0.309340, 0.857486, 0.409038, -0.312099,
    -0.126154, -0.420931, -0.898278, 0, 0, -257.376282,
    47.207008, 4.379383, 46.837017, 202.917419, 311.835144, 20,
)
SURFACE_VIEW = (
    -0.045054, 0.090518, 0.994875, -0.043116, 0.994782, -0.092462,
    -0.998054, -0.047061, -0.040916, 0, 0, -168.752594,
    36.215469, 14.788870, 56.402363, 133.045837, 204.459351, 20,
)
PHF7, UBE2D2 = "#239a98", "#83a8db"
CONTACT, NEUTRAL = "#058883", "#d6e2ed"
STOPS = (
    (0, "#4d7fae"), (0.32, "#96bfdf"), (0.60, "#d8e5f1"),
    (0.72, "#f6f2e9"), (0.81, "#ffc783"), (0.92, "#f66540"), (1, "#b81833"),
)


def score_color(rank):
    """Use one percentile scale for the surface, legend and sequence track."""
    for (lo, start), (hi, end) in zip(STOPS, STOPS[1:]):
        if lo <= rank <= hi:
            t = (rank - lo) / (hi - lo)
            colors = zip(ImageColor.getrgb(start), ImageColor.getrgb(end))
            return "#%02x%02x%02x" % tuple(round(a + t * (b - a)) for a, b in colors)
    raise ValueError(f"Invalid fractional rank: {rank}")


def read_track():
    with Path(__file__).with_name("8jwj-chain-b.csv").open() as source:
        rows = list(csv.DictReader(source))
    if [int(r["residue_index"]) for r in rows] != list(range(1, 148)):
        raise ValueError("Expected one row per UBE2D2 residue in sequence order")
    return [(score_color(float(r["score_percentile"])), r["native_interface"] == "True")
            for r in rows]


def render(cmd, pdb, track, tmp):
    def color(selection, name, hex_color):
        cmd.set_color(name, [v / 255 for v in ImageColor.getrgb(hex_color)])
        cmd.color(name, selection)

    def snapshot(view, name):
        path = tmp / (name + ".png")
        size = 1000
        cmd.viewport(size, size)
        cmd.set_view(view)
        cmd.png(str(path), size, size, ray=1, quiet=1)
        with Image.open(path) as image:
            box = image.getbbox()
            if not box or min(box[0], box[1], size - box[2], size - box[3]) < 2:
                raise ValueError(f"Missing or clipped structure in {name}")
            return image.crop(box)

    cmd.load(str(pdb), "complex", state=1)
    cmd.remove("not (polymer.protein and alt ''+A and "
               "((chain B and resi 1-147) or (chain A and resi 28-307)))")
    positions = [a.resi for a in cmd.get_model("chain B and name CA").atom]
    if positions != [str(i) for i in range(1, 148)] or cmd.count_atoms("chain A and name CA") != 265:
        raise ValueError("Expected chains A and B of PDB 8JWJ")
    cmd.hide("everything")
    cmd.bg_color("white")
    for name, value in {
        "ray_opaque_background": 0, "max_threads": 4, "orthoscopic": 1,
        "antialias": 1, "cartoon_round_helices": 1, "cartoon_sampling": 16,
        "cartoon_smooth_loops": 1, "cartoon_loop_radius": 0.59,
        "cartoon_oval_width": 0.34, "cartoon_oval_length": 1.68,
        "two_sided_lighting": 1, "specular": 0.12, "shininess": 15,
        "ambient": 0.49, "direct": 0.45, "reflect": 0.34, "depth_cue": 0,
        "ray_shadows": 1, "light_count": 3, "ambient_occlusion_mode": 1,
        "ambient_occlusion_scale": 13, "surface_quality": 1,
    }.items():
        cmd.set(name, value)
    color("chain A", "phf7", PHF7)
    color("chain B", "ube2d2", UBE2D2)
    cmd.cartoon("oval", "ss H")
    cmd.show("cartoon")
    cmd.show("surface", "chain B")
    cmd.set("transparency", 0.68)
    bound = snapshot(COMPLEX_VIEW, "bound")

    # Expose the partner-facing surface without changing the chain's coordinates.
    cmd.remove("chain A")
    cmd.hide("cartoon")
    cmd.set("transparency", 0)
    for i, (shade, _) in enumerate(track, 1):
        color(f"chain B and resi {i}", f"rank_{i}", shade)
    predicted = snapshot(SURFACE_VIEW, "predicted")
    sites = "+".join(str(i) for i, (_, hit) in enumerate(track, 1) if hit)
    color("chain B", "other", NEUTRAL)
    color(f"chain B and resi {sites}", "interface_site", CONTACT)
    reference = snapshot(SURFACE_VIEW, "reference")
    if predicted.size != reference.size:
        raise ValueError("Mismatched surface crops")
    return bound, predicted, reference


def compose(views, track):
    # Lay out a 1200 x 562 canvas at double resolution for the README.
    image = Image.new("RGB", (2400, 1124), "white")
    draw = ImageDraw.Draw(image)
    navy, gray, light = "#10284e", "#415a78", "#e4eaf2"

    def label(x, y, text, size=24, bold=False, anchor="mm", ink=gray):
        style = "Bold" if bold else "Regular"
        font = ImageFont.truetype(f"LiberationSans-{style}.ttf", size * 2)
        draw.text((x * 2, y * 2), text, fill=ink, font=font, anchor=anchor)

    def rect(x, y, width, height, shade):
        draw.rectangle((x * 2, y * 2, (x + width) * 2 - 1, (y + height) * 2 - 1), fill=shade)

    def key(x, text, shade):
        draw.ellipse((2 * x - 16, 710, 2 * x + 16, 742), fill=shade)
        label(x + 18, 363, text, bold=True, anchor="lm")

    for x, title, picture in zip((200, 600, 1000),
                                 ("PDB 8JWJ", "Score percentile", "Reference interface"), views):
        label(x, 30, title, 32, True, ink=navy)
        picture.thumbnail((704, 516), Image.Resampling.LANCZOS)
        image.paste(picture, (2 * x - picture.width // 2, 388 - picture.height // 2), picture)
    for x in (400, 800):
        rect(x, 70, 1, 241, light)
    key(80, "PHF7", PHF7)
    key(210, "UBE2D2", UBE2D2)
    for j in range(200):
        rect(500 + j, 354, 1, 18, score_color(j / 199))
    label(478, 363, "0", anchor="rm")
    label(722, 363, "100", anchor="lm")
    key(869, f"{sum(hit for _, hit in track)} of {len(track)} residues", CONTACT)

    rect(20, 406, 1160, 1, light)
    left, step = 148, 7
    for i, (shade, hit) in enumerate(track):
        rect(left + i * step, 434, step, 24, shade)
        rect(left + i * step, 465, step, 17, CONTACT if hit else light)
    label(126, 445, "Score", 22, True, "rm")
    label(126, 473, "Reference", 22, True, "rm")
    for pos in (1, 25, 50, 75, 100, 125, 147):
        x = left + (pos - 0.5) * step
        rect(x, 483, 1, 7, gray)
        label(x, 506, str(pos), 21)
    label(left + len(track) * step / 2, 540, "UBE2D2 residue position", ink=navy)
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    track = read_track()
    with TemporaryDirectory() as tmp, PyMOL() as session:
        views = render(session.cmd, args.pdb, track, Path(tmp))
    compose(views, track).save(args.output)
