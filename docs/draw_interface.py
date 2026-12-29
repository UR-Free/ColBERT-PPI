"""Draw the 8JWJ example with PyMOL, NumPy, Pillow and Balsamiq Sans.

Run from the repository root. To reuse existing files, pass --source-dir
for the benchmark CSVs and --font-dir for the fonts used by draw_overview.py.

    python src/download.py benchmarks
    curl -fsSLo 8JWJ.pdb https://files.rcsb.org/download/8JWJ.pdb
    for style in BoldItalic Regular; do
        font=BalsamiqSans-$style.ttf
        curl -fsSLO "https://raw.githubusercontent.com/google/fonts/main/ofl/balsamiqsans/$font"
    done
    python docs/draw_interface.py 8JWJ.pdb docs/interface.png

The arrows illustrate residue vectors. The residue-pair complementarity matrix
shows the mean of the two aligned cosine matrices. Its row maxima give the UBE2D2
profile. The PPI readout calibrates and pools each direction separately
before averaging, so we read that score from the released retrieval table.
"""

import argparse
import csv
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from pymol2 import PyMOL

from figure_style import HEADING, HEADING_FONT, LABEL, NAVY, NOTE, PNG_WIDTH, SLATE, TEXT_FONT


PHF7_VIEW = (
    -0.634562, -0.189581, -0.749259, -0.511016, -0.624379, 0.590773,
    -0.579822, 0.757766, 0.299328, 0, 0, -262.755127,
    53.586746, -1.422813, 41.202984, 207.158142, 318.352112, 20,
)
UBE2D2_VIEW = (
    0.007135, -0.877091, 0.480272, 0.644098, -0.363352, -0.673137,
    0.764910, 0.314145, 0.562340, 0, 0, -161.395416,
    35.943932, 14.775470, 56.240631, 127.245377, 195.545456, 20,
)
SURFACE_VIEW = (
    -0.045054, 0.090518, 0.994875, -0.043116, 0.994782, -0.092462,
    -0.998054, -0.047061, -0.040916, 0, 0, -168.752594,
    36.215469, 14.788870, 56.402363, 133.045837, 204.459351, 20,
)
LINE = "#91a4bb"
TEAL, BLUE = "#058e88", "#336cc5"
PERCENTILE = (
    (0, "#4d7fae"), (0.32, "#96bfdf"), (0.60, "#d8e5f1"),
    (0.72, "#f6f2e9"), (0.81, "#ffc783"), (0.92, "#f66540"), (1, "#b81833"),
)
COSINE = (
    (-0.25, "#244b90"), (0, "#5694db"), (0.2, "#b3d6f1"), (0.32, "#edf4fa"),
    (0.38, "#ffeedc"), (0.53, "#ff9976"), (0.65, "#e34247"), (0.75, "#a31838"),
)


def colors(values, scale):
    stops, shades = zip(*scale)
    rgb = np.array([ImageColor.getrgb(shade) for shade in shades])
    channels = [np.interp(values, stops, channel) for channel in rgb.T]
    return np.stack(channels, axis=-1).round().astype(np.uint8)


def read_example(source):
    matrix = np.full((147, 307), np.nan)
    with (source / "Fig3_panel_c_P62837_residue_pair_scores.csv").open() as table:
        for row in csv.DictReader(table):
            if row["pdb_id"] == "8jwj":
                i = int(row["shared_residue_index"]) - 1
                j = int(row["partner_residue_index"]) - 1
                matrix[i, j] = float(row["score"])
    # The bundled track is the 8jwj subset of Fig3_panel_c_P62837_residue_tracks.csv.
    with Path(__file__).with_name("8jwj-chain-b.csv").open() as track:
        rows = list(csv.DictReader(track))
    if [int(r["residue_index"]) for r in rows] != list(range(1, 148)):
        raise ValueError("Expected one row per UBE2D2 residue in sequence order")
    if not np.array_equal(matrix.max(axis=1), [float(r["score"]) for r in rows]):
        raise ValueError("Matrix row maxima disagree with the released UBE2D2 scores")
    shades = colors([float(r["score_percentile"]) for r in rows], PERCENTILE)
    contacts = [r["native_interface"] == "True" for r in rows]

    # Rank and observed range refer to the same PHF7 candidates.
    with (source / "Fig2_PPI_Retrieval_fixed_1to100_scores.csv").open() as table:
        candidates = {
            r["candidate_uniprot"]: float(r["score"]) for r in csv.DictReader(table)
            if r["method"] == "ColBERT-PPI" and r["query_uniprot"] == "Q9DAG9"
        }
    score = candidates["P62837"]
    rank = 1 + sum(other > score for other in candidates.values())
    score_range = min(candidates.values()), max(candidates.values())
    return matrix, shades, contacts, score, f"{rank}/{len(candidates)}", score_range


def render(cmd, pdb, shades, tmp):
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

    def ribbon(chain, view, name, fill, outline, radius):
        cmd.hide("everything")
        cmd.set_color(name, [v / 255 for v in ImageColor.getrgb(fill)])
        cmd.set_color("ink", [v / 255 for v in ImageColor.getrgb(outline)])
        cmd.set("ray_trace_color", "ink")
        cmd.set("cartoon_loop_radius", radius)
        cmd.color(name, "chain " + chain)
        cmd.show("cartoon", "chain " + chain)
        return snapshot(view, name)

    cmd.load(str(pdb), "complex", state=1)
    cmd.remove("not (polymer.protein and alt ''+A and "
               "((chain B and resi 1-147) or (chain A and resi 28-307)))")
    positions = [a.resi for a in cmd.get_model("chain B and name CA").atom]
    if positions != [str(i) for i in range(1, 148)] or cmd.count_atoms("chain A and name CA") != 265:
        raise ValueError("Expected chains A and B of PDB 8JWJ")
    cmd.bg_color("white")
    for name, value in {
        "ray_opaque_background": 0, "max_threads": 4, "orthoscopic": 1,
        "antialias": 1, "cartoon_round_helices": 1, "cartoon_sampling": 16,
        "cartoon_smooth_loops": 1, "cartoon_oval_width": 0.34, "cartoon_oval_length": 1.62,
        "two_sided_lighting": 1, "specular": 0.09, "shininess": 15,
        "ambient": 0.54, "direct": 0.37, "reflect": 0.45, "depth_cue": 0,
        "ray_shadows": 1, "light_count": 3, "ambient_occlusion_mode": 0,
        "ray_trace_mode": 1, "ray_trace_gain": 0.02, "ray_trace_slope_factor": 0.5,
    }.items():
        cmd.set(name, value)
    cmd.cartoon("oval", "ss H")
    phf7 = ribbon("A", PHF7_VIEW, "phf7", "#60d8c1", "#458995", 0.66)
    ube2d2 = ribbon("B", UBE2D2_VIEW, "ube2d2", "#91bcff", "#476e9b", 0.45)

    # Show the partner-facing surface of UBE2D2 in the profile's colors.
    cmd.remove("chain A")
    cmd.hide("cartoon")
    for name, value in {
        "ray_trace_mode": 0, "ambient_occlusion_mode": 1, "ambient_occlusion_scale": 13,
        "ambient": 0.49, "direct": 0.45, "reflect": 0.34, "specular": 0.12, "surface_quality": 1,
    }.items():
        cmd.set(name, value)
    for i, shade in enumerate(shades, 1):
        cmd.set_color(f"rank_{i}", (shade / 255).tolist())
        cmd.color(f"rank_{i}", f"chain B and resi {i}")
    cmd.show("surface", "chain B")
    return phf7, ube2d2, snapshot(SURFACE_VIEW, "predicted")


def compose(views, matrix, shades, contacts, score, rank, score_range, font_dir):
    # The layout uses 1720 x 636 logical units. Render at twice that resolution.
    image = Image.new("RGB", (PNG_WIDTH, 1272), "white")
    draw = ImageDraw.Draw(image)
    fonts = {
        HEADING: ImageFont.truetype(str(font_dir / HEADING_FONT), HEADING),
        LABEL: ImageFont.truetype(str(font_dir / TEXT_FONT), LABEL),
        NOTE: ImageFont.truetype(str(font_dir / TEXT_FONT), NOTE),
    }

    def points(*coords):
        return [(round(2 * x), round(2 * y)) for x, y in coords]

    def line(*coords, color=LINE, width=3):
        draw.line(points(*coords), fill=color, width=round(2 * width), joint="curve")

    def box(x, y, width, height, color):
        draw.rectangle((round(2 * x), round(2 * y), round(2 * (x + width)) - 1,
                        round(2 * (y + height)) - 1), fill=color)

    def label(x, y, text, size=NOTE, color=SLATE, anchor="mm", vertical=False):
        font = fonts[size]
        if vertical:
            tile = Image.new("RGBA", (400, 96))
            ImageDraw.Draw(tile).text((200, 48), text, fill=color, font=font, anchor="mm")
            tile = tile.transpose(Image.Transpose.ROTATE_90)
            image.paste(tile, (2 * x - 48, 2 * y - 200), tile)
        else:
            draw.text((2 * x, 2 * y), text, fill=color, font=font, anchor=anchor)

    def picture(view, x, y, width, height):
        view.thumbnail((2 * width, 2 * height), Image.Resampling.LANCZOS)
        image.paste(view, (2 * x - view.width // 2, 2 * y - view.height // 2), view)

    def gradient(x, y, width, scale):
        values = np.linspace(scale[0][0], scale[-1][0], width * 2)
        strip = Image.fromarray(colors(values[None, :], scale))
        image.paste(strip.resize((width * 2, 30)), (2 * x, 2 * y))

    def arrow(x, y, end_x, end_y, color=LINE, width=4, head=18):
        length = hypot(end_x - x, end_y - y)
        dx, dy = (end_x - x) / length, (end_y - y) / length
        neck, wing = length - head * 0.86, length - head
        shape = [(0, width / 2), (neck, width / 2), (wing, head * 0.47), (length, 0),
                 (wing, -head * 0.47), (neck, -width / 2), (0, -width / 2)]
        draw.polygon(points(*[(x + u * dx - v * dy, y + u * dy + v * dx)
                              for u, v in shape]), fill=color)

    def curve(start, control1, control2, end, samples=55):
        t = np.linspace(0, 1, samples)[:, None]
        path = ((1 - t)**3 * start + 3 * (1 - t)**2 * t * control1
                + 3 * (1 - t) * t**2 * control2 + t**3 * end)
        line(*path, width=3.5)

    def curved_arrow(x1, y1, x2, y2):
        mid = (x1 + x2) / 2
        curve((x1, y1), (mid, y1), (mid, y2), (x2 - 9, y2))
        arrow(x2 - 14, y2, x2, y2, width=3.5, head=14)

    def encoder(x, y):
        # One shared encoder symbol, with a separate vector set for each input.
        for i, shade in enumerate(("#84d6c6", "#46bfbd", "#369ac0", "#345fb4")):
            left = x - 54 + 29 * i
            right = left + 21
            h = 91 - 14 * i
            draw.polygon(points((left, y - h), (right, y - h + 10),
                                (right, y + h - 10), (left, y + h)), fill=shade)
        label(x, y + 130, "ColBERT-PPI", LABEL, NAVY)

    def vectors(x, y, hues):
        line((x - 8, y), (x + 116, y), color="#bfccd9", width=2.5)
        line((x, y - 100), (x, y + 39), color="#bfccd9", width=2.5)
        tips = [(31, -122), (99, -112), (132, -68), (150, -23), (133, 36)]
        for hue, (u, v) in zip(hues, tips):
            arrow(x, y, x + 0.77 * u, y + 0.77 * v, hue, 6.5, 18)
        draw.ellipse(points((x - 6, y - 6), (x + 6, y + 6)), fill=NAVY)

    for x, title in [
        (98, "Inputs"), (418, "Inference"),
        (965, "Residue-pair complementarity matrix"), (1502, "Residue scores"),
    ]:
        label(x, 44, title, HEADING, NAVY)

    phf7, ube2d2, surface = views
    encoder_x, encoder_y = 340, 302
    encoder(encoder_x, encoder_y)
    for view, y, side, name, color, hues in [
        (phf7, 192, -1, "PHF7", TEAL, ("#08736f", "#069f96", "#15b894", "#77cebb", "#26869f")),
        (ube2d2, 469, 1, "UBE2D2", BLUE, ("#3b509f", "#416cdd", "#2895ec", "#7fb4f6", "#7966d7")),
    ]:
        picture(view, 98, y, 172, 174)
        label(98, y + 101, name, LABEL, color)
        curved_arrow(194, y, encoder_x - 64, encoder_y + side * 43)
        curved_arrow(encoder_x + 68, encoder_y + side * 23, 472, y)
        vectors(489, y + 33, hues)
        curve((618, y), (658, y), (621, 286), (654, 286), samples=51)
    arrow(652, 286, 692, 286, head=15)

    # Preserve individual cells and place each tick at its residue's center.
    x, y, w, h = 770, 165, 440, 242
    label(990, 107, "PHF7", LABEL, TEAL)
    label(713, 286, "UBE2D2", LABEL, BLUE, vertical=True)
    heatmap = Image.fromarray(colors(matrix, COSINE))
    image.paste(heatmap.resize((2 * w, 2 * h), Image.Resampling.NEAREST), (2 * x, 2 * y))
    for j in (1, 100, 200, 307):
        label(x + (j - 0.5) * w / matrix.shape[1], y - 21, str(j))
    for i in (1, 75, 147):
        label(x - 9, y + (i - 0.5) * h / matrix.shape[0], str(i), anchor="rm")
    label(761, 440, "Cosine similarity", anchor="lm")
    label(1018, 440, "−0.25", anchor="rm")
    gradient(1030, 432, 132, COSINE)
    label(1174, 440, "0.75", anchor="lm")

    # Pair-level readout below the matrix, residue-level readout to its right.
    arrow(990, 466, 990, 517)
    label(967, 488, "Calibrate & pool", anchor="rm")
    label(1013, 488, "each direction", anchor="lm")
    label(761, 550, "PPI score", LABEL, anchor="lm")
    label(905, 550, f"{score:.4f}", LABEL, NAVY, "lm")
    line((1030, 533), (1030, 566), color="#bccdde", width=2)
    label(1060, 550, "Rank", LABEL, anchor="lm")
    label(1145, 550, rank, LABEL, NAVY, "lm")
    low, high = score_range
    interval = f"{low:.4f} to {high:.4f}".replace("-", "−")
    label(990, 598, f"PHF7 candidate range   {interval}")

    arrow(1230, 286, 1320, 286)
    label(1275, 260, "Row max")
    label(1502, 107, "UBE2D2", LABEL, BLUE)
    picture(surface, 1502, 223, 265, 177)
    label(1336, 341, "Percentile", anchor="lm")
    label(1478, 341, "0", anchor="rm")
    gradient(1489, 333, 150, PERCENTILE)
    label(1648, 341, "100", anchor="lm")

    # Heights encode raw maxima. Surface and bar colors encode within-chain rank.
    profile = matrix.max(axis=1)
    left, bottom, width = 1353, 505, 330
    step = width / len(profile)

    def height(value):
        return (value - 0.3) / (0.8 - 0.3) * 120

    for value in (0.4, 0.6, 0.8):
        y = bottom - height(value)
        line((left, y), (left + width, y), color="#e0e6ef", width=1.5)
        label(left - 14, y, str(value), anchor="rm")
    peaks = []
    for i, (value, shade, contact) in enumerate(zip(profile, shades, contacts)):
        x, y = left + i * step, bottom - height(value)
        box(x, y, step, bottom - y, tuple(shade))
        peaks.append((x + step / 2, y))
        box(x, bottom + 8, step, 14, TEAL if contact else "#e2edf5")
    line(*peaks, color="#37577f", width=1.5)
    for pos in (1, 50, 100, 147):
        label(left + (pos - 0.5) * step, bottom + 46, str(pos))
    box(1365, 584, 16, 16, TEAL)
    label(1392, 593, "Reference interface", anchor="lm")
    return image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdb", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-dir", type=Path, default=Path("data/benchmarks/source_data"))
    parser.add_argument("--font-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    matrix, shades, contacts, score, rank, score_range = read_example(args.source_dir)
    with TemporaryDirectory() as tmp, PyMOL() as session:
        views = render(session.cmd, args.pdb, shades, Path(tmp))
    compose(views, matrix, shades, contacts, score, rank, score_range, args.font_dir).save(args.output)
