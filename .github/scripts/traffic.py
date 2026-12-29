"""Merge GitHub's rolling page views by UTC date and draw the README chart."""

import argparse
import calendar
import csv
import json
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from itertools import accumulate
from math import ceil
from pathlib import Path


def merge(path, payload, today):
    days = {}
    if path.exists():
        with path.open(encoding="utf-8") as source:
            for row in csv.DictReader(source):
                days[date.fromisoformat(row["date"])] = int(row["views"]), int(row["daily_uniques"])

    # GitHub can revise recent dates. Replace overlapping rows instead of adding them.
    if not payload["views"]:
        raise ValueError("No traffic data returned")
    for row in payload["views"]:
        day = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")).astimezone(timezone.utc).date()
        count, unique = row["count"], row["uniques"]
        if not 0 <= unique <= count:
            raise ValueError(f"Invalid traffic counts for {day}")
        if day < today:
            days[day] = count, unique
    if not days:
        raise ValueError("No complete UTC days available")
    return dict(sorted(days.items()))


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def chart(months):
    month = max(months)
    rows = months[month]
    first, last = rows[0][0], rows[-1][0]
    totals = list(accumulate(count for _, count in rows))
    step = max(1, ceil(totals[-1] / 4))
    period = f"{calendar.month_name[month.month]} {month.year}"
    navy, slate, teal = "#071857", "#3d587c", "#008e87"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="258" viewBox="0 0 1000 258" role="img" aria-labelledby="title desc">',
        f'<title id="title">{period} · {totals[-1]:,} repository views</title>',
        f'<desc id="desc">Cumulative page views for {first} to {last} UTC. Only recorded days are included.</desc>',
        '<rect width="1000" height="258" rx="12" fill="white"/>',
    ]

    # SVGs embedded in GitHub cannot load web fonts. Use the same Balsamiq
    # Sans outlines as the README diagrams (1000 units/em, see fonts/OFL.txt).
    lettering = json.loads((Path(__file__).parent / "fonts/lettering.json").read_text())

    def label(x, y, value, size=17, color=slate, anchor="middle", bold=False):
        font = lettering["bold" if bold else "regular"]
        scale = size / 1000
        width = sum(font[c][0] for c in value) * scale
        x -= {"start": 0, "middle": width / 2, "end": width}[anchor]
        svg.append(f'<g transform="translate({x:.2f} {y:.2f}) scale({scale} {-scale})" fill="{color}"><title>{value}</title>')
        offset = 0
        for char in value:
            advance, path = font[char]
            if path:
                svg.append(f'<path transform="translate({offset})" d="{path}"/>')
            offset += advance
        svg.append("</g>")

    def stroke(path, color, width, dash=""):
        pattern = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"{pattern}/>')

    left, right, bottom = 74, 912, 209
    label(left, 32, "Cumulative views", 25, navy, "start", True)
    stroke(f"M{left} 42 Q169 39 277 42", "#00b899", 3)
    label(956, 32, period, 20, slate, "end")
    for tick in range(5):
        y = bottom - 36 * tick
        if tick:
            stroke(f"M{left} {y} Q485 {y + (-1)**tick} {right} {y}", "#ccd9e7", 1.4, "6 8")
        label(left - 15, y + 5, f"{tick * step:,}", 16, slate, "end")
    stroke(f"M{left} 61 Q72 136 {left} {bottom} Q508 210 {right+10} {bottom}", "#8b9eb6", 2)

    span = (last - first).days

    def xpos(day):
        if not span:
            return (left + right) / 2
        return left + (right - left) * (day - first).days / span

    # Keep measured positions exact and give only the stroke a slight curve.
    previous = None
    dots = []
    for i, ((day, _), total) in enumerate(zip(rows, totals)):
        x, y = xpos(day), bottom - 36 * total / step
        if previous and day - previous == timedelta(days=1):
            mid_x, mid_y = (px + x) / 2, (py + y) / 2
            stroke(f"M{px:.2f} {py:.2f} Q{mid_x:.2f} {mid_y + (-1)**i * 1.4:.2f} {x:.2f} {y:.2f}", teal, 4)
        dots.append((x, y))
        previous, px, py = day, x, y
    for x, y in dots[:-1]:
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.5" fill="white" stroke="{teal}" stroke-width="2.6"/>')
    x, y = dots[-1]
    svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" fill="{teal}"/>')
    label(x + 16, y + 7, f"{totals[-1]:,}", 21 if totals[-1] < 10000 else 16, teal, "start", True)
    ticks = min(6, span + 1)
    for i in range(ticks):
        day = first + timedelta(days=round(i * span / max(1, ticks - 1)))
        x = xpos(day)
        stroke(f"M{x:.2f} 214 v4", "#8b9eb6", 2)
        label(x, 241, f"{day.day} {calendar.month_abbr[day.month]}")
    return "\n".join(svg + ["</svg>", ""])


def update(source, archive, today):
    days = merge(archive / "daily.csv", json.loads(source.read_text(encoding="utf-8")), today)
    months = defaultdict(list)
    for day, (count, _) in days.items():
        months[day.replace(day=1)].append((day, count))
    # A visitor can return on multiple days. Only page views are additive.
    summary = [(month.strftime("%Y-%m"), sum(v for _, v in rows), len(rows),
                calendar.monthrange(month.year, month.month)[1]) for month, rows in months.items()]
    archive.mkdir(parents=True, exist_ok=True)
    write_csv(archive / "daily.csv", ["date", "views", "daily_uniques"],
              ((day, *counts) for day, counts in days.items()))
    write_csv(archive / "monthly.csv", ["month", "views", "days_recorded", "days_in_month"], summary)
    (archive / "views.svg").write_text(chart(months), encoding="utf-8")
    print(f"Archived {len(days)} days through {max(days)} UTC")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="JSON from the GitHub traffic/views endpoint")
    parser.add_argument("archive", type=Path, help="Checkout of the traffic branch")
    args = parser.parse_args()
    update(args.source, args.archive, datetime.now(timezone.utc).date())
